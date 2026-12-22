"""Integration tests wiring MIRA Phase 2.1 RiskEngine into UFO2 execution paths."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from aip.messages import Command, Result, ResultStatus
from mira.core.schemas import RiskLevel
from mira.integrations.ufo_adapter import (
    build_action_request,
    reset_risk_engine_runtime,
    set_risk_engine_runtime,
)
from mira.intelligence.approval_manager import ApprovalManager
from mira.intelligence.risk_engine import RiskEngine
from mira.safety.audit_logger import AuditLogger
from ufo.agents.agent.app_agent import AppAgent
from ufo.agents.processors.context.processing_context import ProcessingContext
from ufo.agents.processors.schemas.actions import ActionCommandInfo
from ufo.agents.processors.schemas.target import TargetInfo, TargetKind
from ufo.agents.processors.strategies.app_agent_processing_strategy import (
    AppActionExecutionStrategy,
)
from ufo.agents.processors.strategies.host_agent_processing_strategy import (
    HostActionExecutionStrategy,
)
from ufo.module.context import Context, ContextNames
from ufo.module.dispatcher import LocalCommandDispatcher


def _make_dispatcher(session_context: Context) -> LocalCommandDispatcher:
    """Create a LocalCommandDispatcher with a mocked CommandRouter (never executes OS actions)."""
    disp = LocalCommandDispatcher.__new__(LocalCommandDispatcher)
    disp.session = SimpleNamespace(context=session_context, current_agent_class="AppAgent")
    disp.pending = {}
    disp.logger = MagicMock()
    disp.command_router = MagicMock()
    disp.command_router.execute = AsyncMock(
        return_value=[Result(status=ResultStatus.SUCCESS, result="mocked_ok")]
    )
    return disp


class TestRiskEngineUFO2Integration(unittest.TestCase):
    """Tests scenarios 12 (HostAgent), 13 (AppAgent), 14 (Dispatcher bypass), and flag ON/OFF."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.audit_path = Path(self.tmpdir.name) / "integration_audit.jsonl"
        self.audit = AuditLogger(self.audit_path)
        self.config = {
            "risk_engine": {
                "approval_ttl_seconds": 60,
                "audit_log_path": str(self.audit_path),
                "block_critical": True,
                "require_approval_for_ambiguous_medium": True,
                "allow_listed_launch_apps": ["notepad.exe", "notepad"],
            }
        }
        self.engine = RiskEngine(config=self.config, audit_logger=self.audit)
        self.approval_decisions: list[bool] = []
        self.approval_mgr = ApprovalManager(
            self.engine,
            prompt_fn=lambda req, assess: self.approval_decisions.pop(0) if self.approval_decisions else False,
        )
        set_risk_engine_runtime(
            enabled=True,
            risk_engine=self.engine,
            approval_manager=self.approval_mgr,
        )

    def tearDown(self) -> None:
        reset_risk_engine_runtime()
        self.tmpdir.cleanup()

    def _make_app_context(self, window_title: str, process_name: str = "Notepad.exe") -> tuple[Context, ProcessingContext, LocalCommandDispatcher]:
        gctx = Context()
        gctx.set(ContextNames.APPLICATION_PROCESS_NAME, process_name)
        gctx.set(
            ContextNames.APPLICATION_WINDOW_INFO,
            TargetInfo(id="win0", name=window_title, kind=TargetKind.WINDOW, type="Window"),
        )
        dispatcher = _make_dispatcher(gctx)
        gctx.attach_command_dispatcher(dispatcher)

        local = SimpleNamespace(data={})
        pctx = MagicMock(spec=ProcessingContext)
        pctx.global_context = gctx
        store = {
            "log_path": str(Path(self.tmpdir.name)) + "/",
            "session_step": 1,
            "annotation_dict": {
                "1": TargetInfo(id="1", name="Text editor", kind=TargetKind.CONTROL, type="Document")
            },
            "application_process_name": process_name,
            "application_window_info": gctx.get(ContextNames.APPLICATION_WINDOW_INFO),
            "clean_screenshot_path": "",
            "pending_actions": None,
            "confirmation_decision": None,
            "action_execution_started": False,
        }
        pctx.get_local.side_effect = lambda k, default=None: store.get(k, default)
        pctx.set_local.side_effect = lambda k, v: store.__setitem__(k, v)
        pctx.update_local.side_effect = lambda d: store.update(d)
        pctx._store = store
        return gctx, pctx, dispatcher

    # 12. HostAgent execution path
    def test_12_host_agent_path_low_high_and_critical(self) -> None:
        strategy = HostActionExecutionStrategy()
        gctx = Context()
        dispatcher = _make_dispatcher(gctx)

        # 12a. LOW: allow-listed notepad.exe launches automatically
        resp_low = SimpleNamespace(function="run_shell", arguments={"bash_command": "notepad.exe"}, status="CONTINUE")
        res_low = asyncio.run(strategy._execute_generic_command(resp_low, dispatcher))
        self.assertEqual(res_low[0].status, ResultStatus.SUCCESS)
        self.assertEqual(dispatcher.command_router.execute.await_count, 1)

        # 12b. CRITICAL: destructive shell command blocked without calling router
        resp_crit = SimpleNamespace(function="run_shell", arguments={"bash_command": "Remove-Item -Recurse C:/temp/x"}, status="CONTINUE")
        res_crit = asyncio.run(strategy._execute_generic_command(resp_crit, dispatcher))
        self.assertEqual(res_crit[0].status, ResultStatus.FAILURE)
        self.assertIn("blocked", (res_crit[0].error or "").lower())
        self.assertEqual(dispatcher.command_router.execute.await_count, 1)

        # 12c. HIGH rejected: non-allowlisted command skipped, router not called
        self.approval_decisions.append(False)
        resp_high = SimpleNamespace(function="run_shell", arguments={"bash_command": "python test.py"}, status="CONTINUE")
        res_high_rej = asyncio.run(strategy._execute_generic_command(resp_high, dispatcher))
        self.assertEqual(res_high_rej[0].status, ResultStatus.SKIPPED)
        self.assertEqual(dispatcher.command_router.execute.await_count, 1)

        # 12d. HIGH approved: executes exactly once with valid token
        self.approval_decisions.append(True)
        res_high_ok = asyncio.run(strategy._execute_generic_command(resp_high, dispatcher))
        self.assertEqual(res_high_ok[0].status, ResultStatus.SUCCESS)
        self.assertEqual(dispatcher.command_router.execute.await_count, 2)

    # 13. AppAgent execution path (even when LLM says CONTINUE!)
    def test_13_app_agent_existing_doc_forces_confirmation_then_executes_once(self) -> None:
        strategy = AppActionExecutionStrategy()
        _, pctx, dispatcher = self._make_app_context("pmlr-v306-he26am.bib - Notepad")
        pctx._store["parsed_response"] = SimpleNamespace(
            action=ActionCommandInfo(
                function="keyboard_input",
                status="CONTINUE",  # LLM did NOT request confirmation!
                arguments={"id": "1", "name": "Text editor", "keys": "{VK_CONTROL}aOverwrite"},
            )
        )
        fake_agent = SimpleNamespace(name="AppAgent/Notepad")
        first = asyncio.run(strategy.execute(fake_agent, pctx))
        self.assertTrue(first.success)
        self.assertEqual(first.data["status"], "CONFIRM")
        self.assertEqual(dispatcher.command_router.execute.await_count, 0)
        self.assertEqual(pctx._store["mira_risk_assessments"][0].risk_level, RiskLevel.HIGH)

        # Now run AppAgent.process_confirmation() rejecting the action -> zero dispatch
        app_agent = AppAgent.__new__(AppAgent)
        app_agent._processor = SimpleNamespace(processing_context=pctx)
        self.approval_decisions.append(False)
        approved = app_agent.process_confirmation()
        self.assertFalse(approved)
        res_rej = asyncio.run(strategy.execute(fake_agent, pctx))
        self.assertEqual(res_rej.data["execution_result"][0].status, ResultStatus.SKIPPED)
        self.assertEqual(dispatcher.command_router.execute.await_count, 0)

        # Repeat and approve -> dispatches once with consumed token
        pctx._store["action_execution_started"] = False
        first2 = asyncio.run(strategy.execute(fake_agent, pctx))
        self.assertEqual(first2.data["status"], "CONFIRM")
        self.approval_decisions.append(True)
        approved2 = app_agent.process_confirmation()
        self.assertTrue(approved2)
        res_ok = asyncio.run(strategy.execute(fake_agent, pctx))
        self.assertEqual(res_ok.data["execution_result"][0].status, ResultStatus.SUCCESS)
        self.assertEqual(dispatcher.command_router.execute.await_count, 1)

    # 14. Dispatcher bypass attempt
    def test_14_dispatcher_blocks_direct_bypass_without_token(self) -> None:
        gctx = Context()
        gctx.set(ContextNames.APPLICATION_PROCESS_NAME, "Notepad.exe")
        gctx.set(
            ContextNames.APPLICATION_WINDOW_INFO,
            TargetInfo(id="win0", name="report.docx - Word", kind=TargetKind.WINDOW, type="Window"),
        )
        dispatcher = _make_dispatcher(gctx)

        # Direct HIGH command with no token -> blocked
        high_cmd = Command(tool_name="send_email", parameters={"to": "x@example.com"}, tool_type="action")
        res = asyncio.run(dispatcher.execute_commands([high_cmd]))
        self.assertEqual(res[0].status, ResultStatus.FAILURE)
        self.assertIn("blocked", (res[0].error or "").lower())
        self.assertEqual(dispatcher.command_router.execute.await_count, 0)

        # Direct CRITICAL command with no token -> blocked
        crit_cmd = Command(tool_name="delete_file", parameters={"path": "C:/important.txt"}, tool_type="action")
        res_c = asyncio.run(dispatcher.execute_commands([crit_cmd]))
        self.assertEqual(res_c[0].status, ResultStatus.FAILURE)
        self.assertEqual(dispatcher.command_router.execute.await_count, 0)

        # Valid token works once, replay blocked at dispatcher
        req = build_action_request(tool_name="send_email", arguments={"to": "x@example.com"})
        assess = self.engine.assess(req)
        token = self.engine.authorize(req, assess, approved=True)
        res_ok = asyncio.run(dispatcher.execute_commands([high_cmd], authorization_tokens=[token], target_contexts=[req.target]))
        self.assertEqual(res_ok[0].status, ResultStatus.SUCCESS)
        self.assertEqual(dispatcher.command_router.execute.await_count, 1)

        res_replay = asyncio.run(dispatcher.execute_commands([high_cmd], authorization_tokens=[token], target_contexts=[req.target]))
        self.assertEqual(res_replay[0].status, ResultStatus.FAILURE)
        self.assertIn("consumed", (res_replay[0].error or "").lower())
        self.assertEqual(dispatcher.command_router.execute.await_count, 1)

    # Feature-flag ON vs OFF comparison
    def test_feature_flag_off_preserves_original_ufo2_baseline(self) -> None:
        set_risk_engine_runtime(enabled=False, risk_engine=self.engine, approval_manager=self.approval_mgr)
        strategy = AppActionExecutionStrategy()
        _, pctx, dispatcher = self._make_app_context("pmlr-v306-he26am.bib - Notepad")
        pctx._store["parsed_response"] = SimpleNamespace(
            action=ActionCommandInfo(
                function="keyboard_input",
                status="CONTINUE",
                arguments={"id": "1", "name": "Text editor", "keys": "{VK_CONTROL}aOverwrite"},
            )
        )
        fake_agent = SimpleNamespace(name="AppAgent/Notepad")
        res_off = asyncio.run(strategy.execute(fake_agent, pctx))
        # When OFF, original UFO2 dispatches immediately without MIRA confirmation.
        self.assertEqual(res_off.data["execution_result"][0].status, ResultStatus.SUCCESS)
        self.assertEqual(dispatcher.command_router.execute.await_count, 1)

        # Turn ON with the exact same action -> MIRA intercepts and demands CONFIRM.
        set_risk_engine_runtime(enabled=True, risk_engine=self.engine, approval_manager=self.approval_mgr)
        pctx._store["action_execution_started"] = False
        res_on = asyncio.run(strategy.execute(fake_agent, pctx))
        self.assertEqual(res_on.data["status"], "CONFIRM")
        self.assertEqual(dispatcher.command_router.execute.await_count, 1)


if __name__ == "__main__":
    unittest.main()

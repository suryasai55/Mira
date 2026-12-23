"""Integration tests for MIRA Phase 2.4 / 2.4.1 recovery executor wired into UFO2 pipeline."""

from __future__ import annotations

import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

from aip.messages import Result, ResultStatus
from mira.core.schemas import ActionRequest, RiskLevel, TargetContext
from mira.integrations.ufo_adapter import (
    attempt_recovery_async,
    reset_memory_runtime,
    reset_recovery_runtime,
    reset_risk_engine_runtime,
    reset_verification_runtime,
    set_memory_runtime,
    set_recovery_runtime,
    set_risk_engine_runtime,
    set_verification_runtime,
)
from mira.intelligence.risk_engine import RiskEngine
from mira.memory import MemoryManager
from mira.recovery import (
    RecoveryDecision,
    RecoveryExecutionError,
    RecoveryManager,
    UFORecoveryExecutor,
)
from mira.safety.audit_logger import AuditLogger
from mira.verification.schemas import (
    Evidence,
    EvidenceType,
    VerificationResult,
    VerificationStatus,
)
from mira.verification.verifier import Verifier
from ufo.agents.agent.app_agent import AppAgent  # Ensures UFO2 processor import order
from ufo.agents.processors.context.processing_context import ProcessingContext
from ufo.agents.processors.schemas.actions import ActionCommandInfo
from ufo.agents.processors.schemas.target import TargetInfo, TargetKind
from ufo.agents.processors.strategies.app_agent_processing_strategy import (
    AppActionExecutionStrategy,
    AppMemoryUpdateStrategy,
)
from ufo.module.context import Context, ContextNames


def _embed(text: str) -> np.ndarray:
    return np.array([1.0, 0.5, 0.1, 0.1], dtype=np.float32)


def _fresh_ev(proc: str = "notepad.exe", title: str = "Untitled - Notepad") -> Evidence:
    return Evidence(
        evidence_type=EvidenceType.UIA_CONTROL_STATE,
        source="mock_uia",
        collected_epoch=time.time(),
        target_identity={"process_name": proc, "window_title": title},
        observed_value={"control_found": True},
        reliability=0.95,
    )


class _FailThenVerify(Verifier):
    def __init__(self, fail_vr: VerificationResult, ok_vr: VerificationResult | None = None) -> None:
        super().__init__()
        self.fail_vr = fail_vr
        self.ok_vr = ok_vr
        self.calls = 0

    def verify(self, **kwargs) -> VerificationResult:
        self.calls += 1
        if self.calls == 1:
            return self.fail_vr
        if self.ok_vr is not None:
            fresh_evidence = [
                ev.model_copy(update={"collected_epoch": time.time()})
                for ev in self.ok_vr.evidence
            ]
            return self.ok_vr.model_copy(
                update={"action_id": kwargs["request"].action_id, "evidence": fresh_evidence}
            )
        return self.fail_vr


class TestRecoveryExecutorPipelineIntegration(unittest.TestCase):
    """End-to-end integration tests through AppActionExecutionStrategy & UFORecoveryExecutor."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.audit = AuditLogger(Path(self.tmpdir.name) / "audit.jsonl")
        self.risk = RiskEngine(config={"risk_engine": {"approval_ttl_seconds": 60}}, audit_logger=self.audit)
        self.mem = MemoryManager(
            db_path=Path(self.tmpdir.name) / "m.sqlite",
            index_path=Path(self.tmpdir.name) / "m.faiss",
            embed_fn=_embed,
        )
        reset_risk_engine_runtime()
        reset_verification_runtime()
        reset_recovery_runtime()
        reset_memory_runtime()

    def tearDown(self) -> None:
        reset_risk_engine_runtime()
        reset_verification_runtime()
        reset_recovery_runtime()
        reset_memory_runtime()
        self.mem.close()
        self.tmpdir.cleanup()

    def _make_exec_context(
        self,
        *,
        dispatcher: MagicMock | None = None,
        proc_name: str = "Notepad.exe",
        title: str = "Untitled - Notepad",
    ) -> tuple[ProcessingContext, dict, MagicMock]:
        action = ActionCommandInfo(function="keyboard_input", arguments={"id": "1", "keys": "Hi"})
        gctx = Context()
        gctx.set(ContextNames.APPLICATION_PROCESS_NAME, proc_name)
        store = {
            "log_path": str(Path(self.tmpdir.name)) + "/",
            "session_step": 1,
            "annotation_dict": {"1": TargetInfo(kind=TargetKind.CONTROL, name="Text editor", id="1", type="Document")},
            "application_process_name": proc_name,
            "application_window_info": TargetInfo(kind=TargetKind.WINDOW, name=title, id="w1", type="Window"),
            "clean_screenshot_path": "",
            "pending_actions": None,
            "confirmation_decision": None,
            "parsed_response": SimpleNamespace(action=action, status="CONTINUE", model_dump=lambda: {}),
        }
        pctx = MagicMock(spec=ProcessingContext)
        pctx.global_context = gctx
        pctx.global_context.command_dispatcher = dispatcher
        pctx.get.side_effect = lambda k, default=None: store.get(k, default)
        pctx.get_local.side_effect = lambda k, default=None: store.get(k, default)
        pctx.set_local.side_effect = lambda k, v: store.__setitem__(k, v)
        pctx.update_local.side_effect = lambda d: store.update(d)
        agent = MagicMock(spec=AppAgent)
        agent.name = "AppAgent/Notepad"
        return pctx, store, agent

    def _fail_vr(self, aid: str = "a1", explanation: str = "stale control") -> VerificationResult:
        return VerificationResult(
            action_id=aid,
            verification_status=VerificationStatus.VERIFIED_FAILURE,
            verification_method="uia_control_state",
            explanation=explanation,
            confidence=0.9,
        )

    def test_1_flag_off_preserves_original_behavior(self) -> None:
        verifier = _FailThenVerify(self._fail_vr())
        set_verification_runtime(enabled=True, verifier=verifier)
        set_recovery_runtime(enabled=False)

        dispatcher = MagicMock()
        dispatcher.execute_commands = AsyncMock(return_value=[Result(status=ResultStatus.SUCCESS, result="ok")])
        pctx, store, agent = self._make_exec_context(dispatcher=dispatcher)
        strat = AppActionExecutionStrategy()
        strat._execute_app_action = AsyncMock(return_value=[Result(status=ResultStatus.SUCCESS, result="ok")])

        res = asyncio.run(strat.execute(agent, pctx))
        self.assertTrue(res.success)
        self.assertNotIn("mira_recovery_results", store)
        self.assertEqual(verifier.calls, 1)
        dispatcher.execute_commands.assert_not_called()

    def test_2_3_8_flag_on_dispatches_via_ufo_executor_and_verifies_freshly(self) -> None:
        ok_vr = VerificationResult(
            action_id="placeholder",
            verification_status=VerificationStatus.VERIFIED_SUCCESS,
            verification_method="uia_control_state",
            evidence=[_fresh_ev()],
            expected_outcome="Control refreshed",
            observed_outcome="Control located",
            confidence=0.95,
        )
        verifier = _FailThenVerify(self._fail_vr("a-ok"), ok_vr=ok_vr)
        rec_mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        set_risk_engine_runtime(enabled=False, risk_engine=self.risk)
        set_verification_runtime(enabled=True, verifier=verifier)
        set_recovery_runtime(enabled=True, recovery_manager=rec_mgr)
        set_memory_runtime(enabled=True, memory_manager=self.mem)

        dispatcher = MagicMock()
        dispatcher.execute_commands = AsyncMock(return_value=[Result(status=ResultStatus.SUCCESS, result="controls_refreshed")])
        pctx, store, agent = self._make_exec_context(dispatcher=dispatcher)
        strat = AppActionExecutionStrategy()
        strat._execute_app_action = AsyncMock(return_value=[Result(status=ResultStatus.SUCCESS, result="ok")])

        fake_win = [{"handle": 12345, "title": "Untitled - Notepad", "process_id": 4242}]
        fake_proc = [{"pid": 4242, "name": "Notepad.exe"}]

        with (
            patch("mira.recovery.ufo_executor._default_window_provider", return_value=fake_win),
            patch("mira.recovery.ufo_executor._default_process_provider", return_value=fake_proc),
        ):
            res = asyncio.run(strat.execute(agent, pctx))

        self.assertTrue(res.success)
        self.assertEqual(dispatcher.execute_commands.await_count, 1)
        sent_cmd = dispatcher.execute_commands.call_args.args[0][0]
        self.assertEqual(sent_cmd.tool_name, "get_app_window_controls_info")
        self.assertEqual(verifier.calls, 2)  # original + fresh post-recovery verification
        rec_res = store["mira_recovery_results"][0]
        self.assertTrue(rec_res.recovered)
        self.assertTrue(rec_res.memory_eligible)

        # Feed verified recovery into AppMemoryUpdateStrategy -> MUST persist to memory.
        store["execution_result"] = [Result(status=ResultStatus.SUCCESS, result="ok")]
        store["action_info"] = SimpleNamespace(actions=[ActionCommandInfo(function="keyboard_input", arguments={"keys": "Hi"})])
        store["subtask"] = "Refresh Notepad controls"
        store["request"] = "Refresh Notepad controls"
        store["parsed_response"] = SimpleNamespace(
            save_screenshot={"save": False, "reason": ""},
            observation="ok",
            thought="ok",
            comment="ok",
            plan=[],
            status="CONTINUE",
            action=ActionCommandInfo(function="keyboard_input", arguments={"keys": "Hi"}),
            model_dump=lambda: {},
        )
        mem_strat = AppMemoryUpdateStrategy()
        mem_strat._create_additional_memory_data = lambda a, c: {}
        mem_strat._create_and_populate_memory_item = lambda p, d: MagicMock()
        mem_strat._update_blackboard = lambda **kw: None
        mem_strat._update_structural_logs = lambda c, m: None
        asyncio.run(mem_strat.execute(agent, pctx))
        self.assertEqual(self.mem.store.count(), 1)

    def test_4_unregistered_tool_and_ambiguous_target_rejected(self) -> None:
        dispatcher = MagicMock()
        dispatcher.execute_commands = AsyncMock(return_value=[Result(status=ResultStatus.SUCCESS, result="ok")])
        dup_windows = [
            {"handle": 1, "title": "Untitled - Notepad", "process_id": 100},
            {"handle": 2, "title": "Untitled - Notepad", "process_id": 100},
        ]
        procs = [{"pid": 100, "name": "Notepad.exe"}]
        adapter = UFORecoveryExecutor(
            dispatcher,
            window_provider=lambda: dup_windows,
            process_provider=lambda: procs,
        )
        req_bad = ActionRequest(
            action_id="bad-tool",
            tool_name="delete_file",
            target=TargetContext(process_name="Notepad.exe", window_title="Untitled - Notepad"),
        )
        req_amb = ActionRequest(
            action_id="amb-win",
            tool_name="get_app_window_controls_info",
            target=TargetContext(process_name="Notepad.exe", window_title="Untitled - Notepad"),
        )
        tok = self.risk.authorize(req_amb, self.risk.assess(req_amb), approved=True, approved_by="test")
        with self.assertRaises(RecoveryExecutionError):
            asyncio.run(adapter.execute_async(req_bad, tok))
        with self.assertRaises(RecoveryExecutionError):
            asyncio.run(adapter.execute_async(req_amb, tok))
        dispatcher.execute_commands.assert_not_called()

    def test_5_missing_executor_fails_safely(self) -> None:
        verifier = _FailThenVerify(self._fail_vr("no-exec"))
        rec_mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        set_recovery_runtime(enabled=True, recovery_manager=rec_mgr)

        rec_res = asyncio.run(
            attempt_recovery_async(
                original_request=ActionRequest(
                    action_id="no-exec",
                    tool_name="keyboard_input",
                    target=TargetContext(process_name="Notepad.exe"),
                ),
                original_verification=self._fail_vr("no-exec"),
                command_dispatcher=None,
            )
        )
        self.assertIsNotNone(rec_res)
        self.assertFalse(rec_res.recovered)
        self.assertEqual(rec_res.decision, RecoveryDecision.STOP_NO_STRATEGY)

    def test_6_7_risk_block_and_expired_token_rejected(self) -> None:
        now = [100.0]
        risk = RiskEngine(
            config={"risk_engine": {"approval_ttl_seconds": 1.0}},
            audit_logger=self.audit,
            clock=lambda: now[0],
        )
        orig_auth = risk.authorize

        def expire_immediately(*args, **kwargs):
            tok = orig_auth(*args, **kwargs)
            now[0] += 10.0
            return tok

        verifier = _FailThenVerify(self._fail_vr("exp-1"))
        rec_mgr = RecoveryManager(risk_engine=risk, verifier=verifier, audit_logger=self.audit)
        dispatcher = MagicMock()
        dispatcher.execute_commands = AsyncMock()
        adapter = UFORecoveryExecutor(dispatcher, require_target_validation=False)

        with patch.object(risk, "authorize", side_effect=expire_immediately):
            res_exp = asyncio.run(
                rec_mgr.recover_async(
                    original_request=ActionRequest(
                        action_id="exp-1",
                        tool_name="keyboard_input",
                        target=TargetContext(process_name="Notepad.exe"),
                    ),
                    original_verification=self._fail_vr("exp-1"),
                    executor_fn=adapter.execute_async,
                )
            )
        self.assertFalse(res_exp.recovered)
        self.assertEqual(res_exp.decision, RecoveryDecision.STOP_POLICY_DENIED)
        dispatcher.execute_commands.assert_not_called()

        # Unauthorized HIGH-risk recovery blocked with no approval callback.
        orig_assess = risk.assess

        def force_high(req):
            a = orig_assess(req)
            return a.model_copy(
                update={
                    "risk_level": RiskLevel.HIGH,
                    "decision": a.decision.REQUIRE_APPROVAL,
                    "requires_approval": True,
                }
            )

        with patch.object(risk, "assess", side_effect=force_high):
            res_blk = asyncio.run(
                rec_mgr.recover_async(
                    original_request=ActionRequest(
                        action_id="blk-1",
                        tool_name="keyboard_input",
                        target=TargetContext(process_name="Notepad.exe"),
                    ),
                    original_verification=self._fail_vr("blk-1"),
                    executor_fn=adapter.execute_async,
                )
            )
        self.assertFalse(res_blk.recovered)
        self.assertEqual(res_blk.decision, RecoveryDecision.STOP_POLICY_DENIED)
        dispatcher.execute_commands.assert_not_called()

    def test_9_10_failed_recovery_stops_safely_and_never_enters_memory(self) -> None:
        verifier = _FailThenVerify(self._fail_vr("fail-end"))
        rec_mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        set_verification_runtime(enabled=True, verifier=verifier)
        set_recovery_runtime(enabled=True, recovery_manager=rec_mgr)
        set_memory_runtime(enabled=True, memory_manager=self.mem)

        dispatcher = MagicMock()
        dispatcher.execute_commands = AsyncMock(return_value=[Result(status=ResultStatus.FAILURE, error="lookup failed")])
        pctx, store, agent = self._make_exec_context(dispatcher=dispatcher)
        strat = AppActionExecutionStrategy()
        strat._execute_app_action = AsyncMock(return_value=[Result(status=ResultStatus.SUCCESS, result="ok")])

        fake_win = [{"handle": 55, "title": "Untitled - Notepad", "process_id": 77}]
        fake_proc = [{"pid": 77, "name": "Notepad.exe"}]
        with (
            patch("mira.recovery.ufo_executor._default_window_provider", return_value=fake_win),
            patch("mira.recovery.ufo_executor._default_process_provider", return_value=fake_proc),
        ):
            res = asyncio.run(strat.execute(agent, pctx))

        self.assertTrue(res.success)
        rec_res = store["mira_recovery_results"][0]
        self.assertFalse(rec_res.recovered)
        self.assertFalse(rec_res.memory_eligible)

        store["execution_result"] = [Result(status=ResultStatus.SUCCESS, result="ok")]
        store["action_info"] = SimpleNamespace(actions=[ActionCommandInfo(function="keyboard_input", arguments={"keys": "Hi"})])
        store["subtask"] = "Type greeting"
        store["request"] = "Type greeting"
        store["parsed_response"] = SimpleNamespace(
            save_screenshot={"save": False, "reason": ""},
            observation="ok",
            thought="ok",
            comment="ok",
            plan=[],
            status="CONTINUE",
            action=ActionCommandInfo(function="keyboard_input", arguments={"keys": "Hi"}),
            model_dump=lambda: {},
        )
        mem_strat = AppMemoryUpdateStrategy()
        mem_strat._create_additional_memory_data = lambda a, c: {}
        mem_strat._create_and_populate_memory_item = lambda p, d: MagicMock()
        mem_strat._update_blackboard = lambda **kw: None
        mem_strat._update_structural_logs = lambda c, m: None
        asyncio.run(mem_strat.execute(agent, pctx))
        self.assertEqual(self.mem.store.count(), 0)


if __name__ == "__main__":
    unittest.main()

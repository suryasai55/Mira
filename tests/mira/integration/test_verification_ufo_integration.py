"""Integration tests wiring MIRA Phase 2.2 Verification Engine into UFO2 strategies."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from aip.messages import Result, ResultStatus
from mira.integrations.ufo_adapter import (
    reset_risk_engine_runtime,
    reset_verification_runtime,
    set_risk_engine_runtime,
    set_verification_runtime,
)
from mira.verification import EvidenceCollector, VerificationStatus, Verifier
from ufo.agents.agent.app_agent import AppAgent  # Ensures UFO2 processor import order
from ufo.agents.processors.context.processing_context import ProcessingContext
from ufo.agents.processors.schemas.actions import ActionCommandInfo
from ufo.agents.processors.schemas.target import TargetInfo, TargetKind, TargetRegistry
from ufo.agents.processors.strategies.app_agent_processing_strategy import (
    AppActionExecutionStrategy,
)
from ufo.agents.processors.strategies.host_agent_processing_strategy import (
    HostActionExecutionStrategy,
)
from ufo.module.context import Context, ContextNames
from ufo.module.dispatcher import LocalCommandDispatcher


def _mock_dispatcher(gctx: Context) -> LocalCommandDispatcher:
    disp = LocalCommandDispatcher.__new__(LocalCommandDispatcher)
    disp.session = SimpleNamespace(context=gctx, current_agent_class="AppAgent")
    disp.pending = {}
    disp.logger = MagicMock()
    disp.command_router = MagicMock()
    disp.command_router.execute = AsyncMock(
        return_value=[Result(status=ResultStatus.SUCCESS, result="mocked_ok")]
    )
    return disp


class TestVerificationUFO2Integration(unittest.TestCase):
    """Covers feature flag OFF/ON in AppAgent and HostAgent paths."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        reset_risk_engine_runtime()
        reset_verification_runtime()

    def tearDown(self) -> None:
        reset_risk_engine_runtime()
        reset_verification_runtime()
        self.tmpdir.cleanup()

    def _make_app_ctx(self, typed_text: str) -> tuple[ProcessingContext, dict]:
        gctx = Context()
        win = TargetInfo(id="w1", name="Untitled - Notepad", kind=TargetKind.WINDOW, type="Window")
        gctx.set(ContextNames.APPLICATION_PROCESS_NAME, "Notepad.exe")
        gctx.set(ContextNames.APPLICATION_WINDOW_INFO, win)
        gctx.attach_command_dispatcher(_mock_dispatcher(gctx))

        store = {
            "log_path": str(Path(self.tmpdir.name)) + "/",
            "session_step": 1,
            "annotation_dict": {
                "1": TargetInfo(id="1", name="Text editor", kind=TargetKind.CONTROL, type="Document")
            },
            "application_process_name": "Notepad.exe",
            "application_window_info": win,
            "clean_screenshot_path": "",
            "pending_actions": None,
            "confirmation_decision": None,
            "action_execution_started": False,
            "parsed_response": SimpleNamespace(
                action=ActionCommandInfo(
                    function="keyboard_input",
                    status="CONTINUE",
                    arguments={"id": "1", "name": "Text editor", "keys": typed_text},
                )
            ),
        }
        pctx = MagicMock(spec=ProcessingContext)
        pctx.global_context = gctx
        pctx.get_local.side_effect = lambda k, default=None: store.get(k, default)
        pctx.set_local.side_effect = lambda k, v: store.__setitem__(k, v)
        pctx.update_local.side_effect = lambda d: store.update(d)
        return pctx, store

    # 15. Feature flag OFF preserves baseline behaviour
    def test_15_flag_off_does_not_run_verification(self) -> None:
        calls = []
        fake_verifier = MagicMock()
        fake_verifier.verify.side_effect = lambda **kw: calls.append(kw)
        set_verification_runtime(enabled=False, verifier=fake_verifier)

        pctx, store = self._make_app_ctx("Hello world")
        strategy = AppActionExecutionStrategy()
        res = asyncio.run(strategy.execute(SimpleNamespace(name="AppAgent"), pctx))

        self.assertTrue(res.success)
        self.assertNotIn("mira_verification_results", store)
        self.assertEqual(len(calls), 0)

    # 16a. Feature flag ON verifies AppAgent action (detects mismatch even when tool succeeded)
    def test_16_flag_on_app_agent_records_verified_failure_on_mismatch(self) -> None:
        collector = EvidenceCollector(
            process_provider=lambda: [{"pid": 100, "name": "Notepad.exe"}],
            window_provider=lambda: [
                {"handle": 500, "title": "Untitled - Notepad", "class_name": "Notepad", "process_id": 100, "is_visible": True, "is_enabled": True}
            ],
            control_reader=lambda win, exp: {
                "window_handle": 500,
                "window_title": "Untitled - Notepad",
                "control_found": True,
                "control_name": "Text editor",
                "control_type": "Document",
                "is_enabled": True,
                "is_visible": True,
                "text": "Helloworld",  # Spaces dropped!
            },
        )
        set_verification_runtime(enabled=True, verifier=Verifier(collector))

        pctx, store = self._make_app_ctx("Hello world")
        strategy = AppActionExecutionStrategy()
        res = asyncio.run(strategy.execute(SimpleNamespace(name="AppAgent"), pctx))

        self.assertTrue(res.success)
        vrs = store["mira_verification_results"]
        self.assertEqual(len(vrs), 1)
        self.assertEqual(vrs[0].verification_status, VerificationStatus.VERIFIED_FAILURE)
        self.assertTrue(vrs[0].contradictions)

    # 16b. Feature flag ON verifies HostAgent app launch
    def test_16_flag_on_host_agent_verifies_app_launch(self) -> None:
        collector = EvidenceCollector(
            process_provider=lambda: [{"pid": 200, "name": "Notepad.exe"}],
            window_provider=lambda: [
                {"handle": 700, "title": "Untitled - Notepad", "class_name": "Notepad", "process_id": 200, "is_visible": True, "is_enabled": True}
            ],
        )
        set_verification_runtime(enabled=True, verifier=Verifier(collector))

        gctx = Context()
        gctx.attach_command_dispatcher(_mock_dispatcher(gctx))
        store = {
            "parsed_response": SimpleNamespace(
                function="run_shell",
                arguments={"bash_command": "notepad.exe"},
                status="CONTINUE",
            ),
            "function_name": "run_shell",
            "target_registry": TargetRegistry(),
            "selected_target_id": "",
            "selected_application_root": "",
            "assigned_third_party_agent": "",
        }
        pctx = MagicMock(spec=ProcessingContext)
        pctx.global_context = gctx
        pctx.get_local.side_effect = lambda k, default=None: store.get(k, default)
        pctx.set_local.side_effect = lambda k, v: store.__setitem__(k, v)
        pctx.update_local.side_effect = lambda d: store.update(d)

        strategy = HostActionExecutionStrategy()
        res = asyncio.run(strategy.execute(SimpleNamespace(name="HostAgent"), pctx))
        self.assertTrue(res.success)
        vrs = store["mira_verification_results"]
        self.assertEqual(len(vrs), 1)
        self.assertEqual(vrs[0].verification_status, VerificationStatus.VERIFIED_SUCCESS)


if __name__ == "__main__":
    unittest.main()

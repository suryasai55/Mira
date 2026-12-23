"""Integration tests for MIRA Phase 2.4 recovery hooks inside UFO2 AppAgent strategies."""

from __future__ import annotations

import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from aip.messages import Result, ResultStatus
from mira.integrations.ufo_adapter import (
    reset_memory_runtime,
    reset_recovery_runtime,
    reset_verification_runtime,
    set_memory_runtime,
    set_recovery_runtime,
    set_verification_runtime,
)
from mira.intelligence.risk_engine import RiskEngine
from mira.memory import MemoryManager
from mira.recovery import RecoveryManager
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
        return self.ok_vr or self.fail_vr


class TestRecoveryUFO2Integration(unittest.TestCase):
    """Verifies enable_recovery OFF vs ON and memory gating for unverified recovery."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.audit = AuditLogger(Path(self.tmpdir.name) / "audit.jsonl")
        self.risk = RiskEngine(config={"risk_engine": {}}, audit_logger=self.audit)
        self.mem = MemoryManager(
            db_path=Path(self.tmpdir.name) / "m.sqlite",
            index_path=Path(self.tmpdir.name) / "m.faiss",
            embed_fn=_embed,
        )
        reset_verification_runtime()
        reset_recovery_runtime()
        reset_memory_runtime()

    def tearDown(self) -> None:
        reset_verification_runtime()
        reset_recovery_runtime()
        reset_memory_runtime()
        self.mem.close()
        self.tmpdir.cleanup()

    def _make_exec_context(self) -> tuple[ProcessingContext, dict, MagicMock]:
        action = ActionCommandInfo(function="keyboard_input", arguments={"id": "1", "keys": "Hi"})
        gctx = Context()
        gctx.set(ContextNames.APPLICATION_PROCESS_NAME, "Notepad.exe")
        store = {
            "log_path": str(Path(self.tmpdir.name)) + "/",
            "session_step": 1,
            "annotation_dict": {"1": TargetInfo(kind=TargetKind.CONTROL, name="Text editor", id="1", type="Document")},
            "application_process_name": "Notepad.exe",
            "application_window_info": TargetInfo(kind=TargetKind.WINDOW, name="Untitled - Notepad", id="w1", type="Window"),
            "clean_screenshot_path": "",
            "pending_actions": None,
            "confirmation_decision": None,
            "parsed_response": SimpleNamespace(action=action, status="CONTINUE", model_dump=lambda: {}),
        }
        pctx = MagicMock(spec=ProcessingContext)
        pctx.global_context = gctx
        pctx.global_context.command_dispatcher = MagicMock()
        pctx.get.side_effect = lambda k, default=None: store.get(k, default)
        pctx.get_local.side_effect = lambda k, default=None: store.get(k, default)
        pctx.set_local.side_effect = lambda k, v: store.__setitem__(k, v)
        pctx.update_local.side_effect = lambda d: store.update(d)
        agent = MagicMock(spec=AppAgent)
        agent.name = "AppAgent/Notepad"
        return pctx, store, agent

    def test_flag_off_preserves_baseline_behavior(self) -> None:
        fail_vr = VerificationResult(
            action_id="a1",
            verification_status=VerificationStatus.VERIFIED_FAILURE,
            verification_method="uia_control_state",
            explanation="stale control",
            confidence=0.9,
        )
        verifier = _FailThenVerify(fail_vr)
        set_verification_runtime(enabled=True, verifier=verifier)
        set_recovery_runtime(enabled=False)

        pctx, store, agent = self._make_exec_context()
        strat = AppActionExecutionStrategy()

        async def fake_exec(*args, **kwargs):
            return [Result(status=ResultStatus.SUCCESS, result="ok")]

        strat._execute_app_action = fake_exec
        res = asyncio.run(strat.execute(agent, pctx))
        self.assertTrue(res.success)
        self.assertNotIn("mira_recovery_results", store)
        self.assertEqual(verifier.calls, 1)

    def test_flag_on_runs_recovery_and_only_verified_outcomes_enter_memory(self) -> None:
        fail_vr = VerificationResult(
            action_id="a2",
            verification_status=VerificationStatus.VERIFIED_FAILURE,
            verification_method="uia_control_state",
            explanation="stale control",
            confidence=0.9,
        )
        verifier = _FailThenVerify(fail_vr)
        rec_mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        set_verification_runtime(enabled=True, verifier=verifier)
        set_recovery_runtime(enabled=True, recovery_manager=rec_mgr)
        set_memory_runtime(enabled=True, memory_manager=self.mem)

        pctx, store, agent = self._make_exec_context()
        strat = AppActionExecutionStrategy()

        async def fake_exec(*args, **kwargs):
            return [Result(status=ResultStatus.SUCCESS, result="ok")]

        strat._execute_app_action = fake_exec
        res = asyncio.run(strat.execute(agent, pctx))
        self.assertTrue(res.success)
        self.assertIn("mira_recovery_results", store)
        self.assertEqual(len(store["mira_recovery_results"]), 1)
        self.assertFalse(store["mira_recovery_results"][0].recovered)
        self.assertFalse(store["mira_recovery_results"][0].memory_eligible)

        # Feed result into AppMemoryUpdateStrategy -> unverified recovery MUST NOT enter memory.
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

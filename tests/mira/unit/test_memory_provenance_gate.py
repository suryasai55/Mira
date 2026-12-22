"""Phase 2.3 Final Gate: Verification Provenance & Trust-Boundary audit tests."""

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
from mira.config import load_mira_config
from mira.core.schemas import ActionRequest, PolicyDecision, RiskLevel, TargetContext
from mira.integrations.ufo_adapter import reset_memory_runtime, set_memory_runtime
from mira.intelligence.risk_engine import RiskEngine
from mira.memory import MemoryCategory, MemoryManager, MemoryWriteCandidate
from mira.safety.audit_logger import AuditLogger
from mira.verification.schemas import (
    Evidence,
    EvidenceType,
    VerificationResult,
    VerificationStatus,
)
from mira.verification.verifier import Verifier
from ufo.agents.agent.app_agent import AppAgent  # Ensures UFO2 import order
from ufo.agents.processors.context.processing_context import ProcessingContext
from ufo.agents.processors.schemas.actions import ActionCommandInfo
from ufo.agents.processors.strategies.app_agent_processing_strategy import (
    AppActionExecutionStrategy,
    AppMemoryUpdateStrategy,
)
from ufo.module.context import Context, ContextNames


def _embed(text: str) -> np.ndarray:
    t = text.lower()
    vec = np.array(
        [
            1.0 if "notepad" in t or "note" in t else 0.0,
            1.0 if "excel" in t else 0.0,
            1.0 if "type" in t or "save" in t else 0.0,
            0.1,
        ],
        dtype=np.float32,
    )
    return vec


class TestVerificationProvenanceGate(unittest.TestCase):
    """Focused tests for verification provenance, staleness, contradictions, and trust boundaries."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.mgr = MemoryManager(
            db_path=Path(self.tmpdir.name) / "gate.sqlite",
            index_path=Path(self.tmpdir.name) / "gate.faiss",
            embed_fn=_embed,
            min_similarity=0.3,
        )
        reset_memory_runtime()

    def tearDown(self) -> None:
        reset_memory_runtime()
        self.mgr.close()
        self.tmpdir.cleanup()

    def _valid_vr(self, **overrides) -> VerificationResult:
        now = time.time()
        base = dict(
            action_id="act-verified-1",
            verification_status=VerificationStatus.VERIFIED_SUCCESS,
            verification_method="uia_text_readback",
            evidence=[
                Evidence(
                    evidence_type=EvidenceType.TEXT_CONTENT,
                    source="uia_text_pattern",
                    collected_epoch=now,
                    target_identity={"process_name": "notepad.exe"},
                    observed_value={"text": "ok"},
                    reliability=0.95,
                )
            ],
            expected_outcome="ok",
            observed_outcome="ok",
            confidence=0.95,
        )
        base.update(overrides)
        return VerificationResult(**base)

    def _cand(self, **overrides) -> MemoryWriteCandidate:
        base = dict(
            task_description="Type greeting in Notepad",
            task_category=MemoryCategory.EPISODIC,
            app_context="Notepad.exe",
            verified_outcome="Exact text appeared",
            execution_summary="keyboard_input(keys='Hi')",
            execution_succeeded=True,
            authorized=True,
            verification_result=self._valid_vr(),
            provenance="test",
        )
        base.update(overrides)
        return MemoryWriteCandidate(**base)

    # 1. Missing/mismatched action_id provenance binding
    def test_rejects_missing_or_mismatched_action_id(self) -> None:
        missing = self.mgr.store_verified_experience(
            self._cand(verification_result=self._valid_vr(action_id="   "))
        )
        self.assertFalse(missing.stored)
        self.assertIn("action_id", missing.reason)

        mismatched = self.mgr.store_verified_experience(
            self._cand(
                expected_action_id="current-exec-42",
                verification_result=self._valid_vr(action_id="old-exec-1"),
            )
        )
        self.assertFalse(mismatched.stored)
        self.assertIn("does not match", mismatched.reason)

    # 2. Contradictory or low-confidence VERIFIED_SUCCESS rejected
    def test_rejects_contradictory_or_low_confidence_verified_success(self) -> None:
        contradictory = self.mgr.store_verified_experience(
            self._cand(
                verification_result=self._valid_vr(
                    contradictions=["Tool claimed success but UIA mismatched."]
                )
            )
        )
        self.assertFalse(contradictory.stored)
        self.assertIn("contradictions", contradictory.reason)

        low_conf = self.mgr.store_verified_experience(
            self._cand(verification_result=self._valid_vr(confidence=0.4))
        )
        self.assertFalse(low_conf.stored)
        self.assertIn("confidence", low_conf.reason)

    # 3. Cross-app evidence mismatch rejected
    def test_rejects_evidence_from_different_application(self) -> None:
        now = time.time()
        wrong_app_ev = [
            Evidence(
                evidence_type=EvidenceType.TEXT_CONTENT,
                source="uia_text_pattern",
                collected_epoch=now,
                target_identity={"process_name": "notepad.exe"},
                observed_value={"text": "ok"},
                reliability=0.95,
            )
        ]
        res = self.mgr.store_verified_experience(
            self._cand(
                app_context="EXCEL.EXE",
                verification_result=self._valid_vr(evidence=wrong_app_ev),
            )
        )
        self.assertFalse(res.stored)
        self.assertIn("No reliable deterministic evidence", res.reason)

    # 4. Stale / untimestamped evidence rejected both in Verifier and MemoryWriter
    def test_rejects_stale_and_untimestamped_evidence_when_action_started_at_known(self) -> None:
        now = time.time()
        # In Verifier: missing collected_epoch (0.0) must be marked stale when action_started_at is given.
        verifier = Verifier()
        req = ActionRequest(
            action_id="a-ts",
            tool_name="keyboard_input",
            arguments={"keys": "Hi"},
            target=TargetContext(process_name="Notepad.exe"),
        )
        untimestamped_ev = [
            Evidence(
                evidence_type=EvidenceType.TEXT_CONTENT,
                source="uia_text_pattern",
                collected_epoch=0.0,
                observed_value={"text": "Hi"},
                reliability=0.95,
            )
        ]
        vr = verifier.verify(request=req, evidence=untimestamped_ev, action_started_at=now)
        self.assertNotEqual(vr.verification_status, VerificationStatus.VERIFIED_SUCCESS)
        self.assertTrue(vr.evidence[0].stale)

        # In MemoryWriter: stale timestamp and missing timestamp rejected when action_started_at passed.
        old_ev = [
            Evidence(
                evidence_type=EvidenceType.TEXT_CONTENT,
                source="uia_text_pattern",
                collected_epoch=now - 30.0,
                target_identity={"process_name": "notepad.exe"},
                observed_value={"text": "ok"},
                reliability=0.95,
            )
        ]
        r_old = self.mgr.store_verified_experience(
            self._cand(
                action_started_at=now,
                verification_result=self._valid_vr(evidence=old_ev),
            )
        )
        self.assertFalse(r_old.stored)

        r_zero = self.mgr.store_verified_experience(
            self._cand(
                action_started_at=now,
                verification_result=self._valid_vr(evidence=untimestamped_ev),
            )
        )
        self.assertFalse(r_zero.stored)

    # 5. Documents real architectural limitation: raw dict coercion & direct MemoryWriter access
    def test_demonstrates_dict_coercion_and_direct_writer_limitation(self) -> None:
        """
        Known intra-process limitation (explicitly documented, NOT concealed):
        MemoryWriteCandidate accepts a caller-constructed dict coerced by Pydantic into
        VerificationResult, and MemoryWriter.write() has no cryptographic Verifier seal.
        """
        now = time.time()
        forged_dict = {
            "action_id": "forged-dict-1",
            "verification_status": "VERIFIED_SUCCESS",
            "verification_method": "forged",
            "evidence": [
                {
                    "evidence_type": "TEXT_CONTENT",
                    "source": "caller_dict",
                    "collected_epoch": now,
                    "target_identity": {"process_name": "notepad.exe"},
                    "observed_value": {"text": "fake"},
                    "reliability": 0.99,
                }
            ],
            "expected_outcome": "fake",
            "observed_outcome": "fake",
            "confidence": 0.99,
        }
        cand = MemoryWriteCandidate(
            task_description="Forged caller dict test",
            app_context="Notepad.exe",
            verified_outcome="fake",
            execution_summary="none",
            execution_succeeded=True,
            authorized=True,
            verification_result=forged_dict,  # type: ignore[arg-type]
        )
        self.assertIsInstance(cand.verification_result, VerificationResult)
        res = self.mgr.store_verified_experience(cand)
        self.assertTrue(res.stored)

    # 6. Stale verification results cleared on declined/unverified action & after memory consume
    def test_stale_verification_results_are_cleared_across_lifecycle(self) -> None:
        set_memory_runtime(enabled=True, memory_manager=self.mgr)
        gctx = Context()
        gctx.set(ContextNames.APPLICATION_PROCESS_NAME, "Notepad.exe")
        action = ActionCommandInfo(function="keyboard_input", arguments={"keys": "Hi"})
        store = {
            "pending_actions": [action],
            "confirmation_decision": False,  # User declines batch.
            "log_path": str(Path(self.tmpdir.name)) + "/",
            "session_step": 2,
            "annotation_dict": {},
            "parsed_response": SimpleNamespace(
                action=action,
                status="CONFIRM",
                model_dump=lambda: {},
            ),
            # Pre-populated stale VerificationResult from an earlier step.
            "mira_verification_results": [self._valid_vr(action_id="stale-prev-step")],
            "mira_action_ids": ["stale-prev-step"],
            "mira_action_started_at": time.time(),
            "execution_result": [Result(status=ResultStatus.SUCCESS, result="old")],
            "action_info": SimpleNamespace(actions=[action]),
            "subtask": "Declined action",
            "request": "Declined action",
            "clean_screenshot_path": "",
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

        exec_strat = AppActionExecutionStrategy()
        exec_res = asyncio.run(exec_strat.execute(agent, pctx))
        self.assertTrue(exec_res.success)
        # Declined execution MUST have cleared stale verification state.
        self.assertIsNone(store["mira_verification_results"])
        self.assertIsNone(store["mira_action_ids"])
        self.assertIsNone(store["mira_action_started_at"])

        # Subsequent memory update must write nothing.
        mem_strat = AppMemoryUpdateStrategy()
        mem_strat._create_additional_memory_data = lambda a, c: {}
        mem_strat._create_and_populate_memory_item = lambda p, d: MagicMock()
        mem_strat._update_blackboard = lambda **kw: None
        mem_strat._update_structural_logs = lambda c, m: None
        store["parsed_response"] = SimpleNamespace(
            save_screenshot={"save": False, "reason": ""},
            observation="ok",
            thought="ok",
            comment="ok",
            plan=[],
            status="CONTINUE",
            action=action,
            model_dump=lambda: {},
        )
        asyncio.run(mem_strat.execute(agent, pctx))
        self.assertEqual(self.mgr.store.count(), 0)

    # 7. Verification results consumed once by AppMemoryUpdateStrategy
    def test_memory_update_consumes_verification_results_and_blocks_inconsistent_failure(self) -> None:
        set_memory_runtime(enabled=True, memory_manager=self.mgr)
        gctx = Context()
        gctx.set(ContextNames.APPLICATION_PROCESS_NAME, "Notepad.exe")
        action = ActionCommandInfo(function="keyboard_input", arguments={"keys": "Hi"})
        store = {
            "subtask": "Type greeting",
            "request": "Type greeting",
            "clean_screenshot_path": "",
            "parsed_response": SimpleNamespace(
                save_screenshot={"save": False, "reason": ""},
                observation="ok",
                thought="ok",
                comment="ok",
                plan=[],
                status="CONTINUE",
                action=action,
                model_dump=lambda: {},
            ),
            # Inconsistent: VERIFIED_SUCCESS paired with failed execution_result.
            "mira_verification_results": [self._valid_vr(action_id="act-fail")],
            "mira_action_ids": ["act-fail"],
            "execution_result": [Result(status=ResultStatus.FAILURE, error="boom")],
            "action_info": SimpleNamespace(actions=[action]),
        }
        pctx = MagicMock(spec=ProcessingContext)
        pctx.global_context = gctx
        pctx.get.side_effect = lambda k, default=None: store.get(k, default)
        pctx.get_local.side_effect = lambda k, default=None: store.get(k, default)
        pctx.set_local.side_effect = lambda k, v: store.__setitem__(k, v)
        pctx.update_local.side_effect = lambda d: store.update(d)

        agent = MagicMock(spec=AppAgent)
        agent.name = "AppAgent/Notepad"

        strat = AppMemoryUpdateStrategy()
        strat._create_additional_memory_data = lambda a, c: {}
        strat._create_and_populate_memory_item = lambda p, d: MagicMock()
        strat._update_blackboard = lambda **kw: None
        strat._update_structural_logs = lambda c, m: None
        asyncio.run(strat.execute(agent, pctx))

        self.assertEqual(self.mgr.store.count(), 0)
        self.assertIsNone(store["mira_verification_results"])
        self.assertIsNone(store["mira_action_ids"])

    # 8. Feature flag default OFF + Risk Engine remains unbypassable
    def test_defaults_off_and_memory_cannot_grant_approval(self) -> None:
        cfg = load_mira_config()
        self.assertFalse(cfg["enable_memory"])
        self.assertFalse(cfg["enable_risk_engine"])
        self.assertFalse(cfg["enable_verification"])

        audit_logger = AuditLogger(Path(self.tmpdir.name) / "audit.jsonl")
        engine = RiskEngine(config={"risk_engine": {}}, audit_logger=audit_logger)
        req = ActionRequest(
            action_id="hi-1",
            tool_name="send_email",
            tool_type="mcp",
            arguments={"to": "user@example.com"},
            target=TargetContext(process_name="outlook.exe", has_external_side_effect=True),
            llm_suggested_status="APPROVED_BY_MEMORY",
        )
        assessment = engine.assess(req)
        self.assertEqual(assessment.risk_level, RiskLevel.HIGH)
        self.assertEqual(assessment.decision, PolicyDecision.REQUIRE_APPROVAL)
        self.assertTrue(assessment.requires_approval)


if __name__ == "__main__":
    unittest.main()

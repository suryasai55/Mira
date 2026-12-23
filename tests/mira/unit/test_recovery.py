"""Unit tests for MIRA Phase 2.4 Bounded Recovery Engine."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from mira.config import load_mira_config
from mira.core.schemas import ActionRequest, RiskLevel, TargetContext
from mira.intelligence.risk_engine import RiskEngine
from mira.recovery import (
    FailureCategory,
    FailureClassifier,
    RecoveryConfig,
    RecoveryDecision,
    RecoveryManager,
    RecoveryPolicy,
    RecoveryStrategyRegistry,
)
from mira.safety.audit_logger import AuditLogger
from mira.verification.schemas import (
    Evidence,
    EvidenceType,
    VerificationResult,
    VerificationStatus,
)
from mira.verification.verifier import Verifier


def _vr(
    status: VerificationStatus,
    *,
    action_id: str = "act-1",
    method: str = "uia_control_state",
    observed: str = "failed",
    explanation: str = "",
    evidence: list[Evidence] | None = None,
    confidence: float = 0.9,
    contradictions: list[str] | None = None,
) -> VerificationResult:
    return VerificationResult(
        action_id=action_id,
        verification_status=status,
        verification_method=method,
        evidence=evidence or [],
        expected_outcome="expected",
        observed_outcome=observed,
        explanation=explanation,
        contradictions=contradictions or [],
        confidence=confidence,
    )


def _fresh_ev(
    etype: EvidenceType = EvidenceType.UIA_CONTROL_STATE,
    proc: str = "notepad.exe",
    obs: dict | None = None,
    reliability: float = 0.95,
) -> Evidence:
    return Evidence(
        evidence_type=etype,
        source="mock_uia",
        collected_epoch=time.time(),
        target_identity={"process_name": proc},
        observed_value=obs or {"control_found": True},
        reliability=reliability,
    )


class _StubVerifier(Verifier):
    """Deterministic stub returning queued VerificationResults."""

    def __init__(self, responses: list[VerificationResult]) -> None:
        super().__init__()
        self._responses = list(responses)
        self.calls: int = 0

    def verify(self, **kwargs) -> VerificationResult:
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return _vr(
            VerificationStatus.VERIFIED_FAILURE,
            action_id=kwargs["request"].action_id,
            explanation="stale control not found",
        )


class TestRecoveryPhase24(unittest.TestCase):
    """Validates boundedness, failure classification, risk gating, verification, and auditing."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.audit = AuditLogger(Path(self.tmpdir.name) / "audit.jsonl")
        self.risk = RiskEngine(config={"risk_engine": {"approval_ttl_seconds": 60}}, audit_logger=self.audit)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _req(self, tool: str = "keyboard_input", args: dict | None = None, **target_kw) -> ActionRequest:
        target = TargetContext(
            process_name=target_kw.pop("process_name", "Notepad.exe"),
            window_title=target_kw.pop("window_title", "Untitled - Notepad"),
            **target_kw,
        )
        return ActionRequest(
            action_id="orig-1",
            agent_name="AppAgent/Notepad",
            tool_name=tool,
            tool_type="action",
            arguments=args or {"keys": "Hello"},
            target=target,
        )

    def test_default_config_recovery_flag_is_false_and_unsafe_config_rejected(self) -> None:
        cfg = load_mira_config()
        self.assertFalse(cfg["enable_recovery"])
        with self.assertRaises(ValidationError):
            RecoveryConfig(max_attempts=3)
        with self.assertRaises(ValidationError):
            RecoveryConfig(allowed_categories=[FailureCategory.POLICY_BLOCKED])
        with self.assertRaises(ValidationError):
            RecoveryConfig(timeout_seconds=-1.0)
        with self.assertRaises(ValidationError):
            RecoveryConfig(strategy_retry_limits={"refresh_uia_controls": 5})

    def test_1_successful_original_action_does_not_trigger_recovery(self) -> None:
        verifier = _StubVerifier([])
        mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        ok_vr = _vr(VerificationStatus.VERIFIED_SUCCESS, evidence=[_fresh_ev()])
        res = mgr.recover(original_request=self._req(), original_verification=ok_vr)
        self.assertTrue(res.recovered)
        self.assertEqual(res.decision, RecoveryDecision.STOP_NOT_NEEDED)
        self.assertEqual(res.attempts_used, 0)
        self.assertEqual(verifier.calls, 0)
        self.assertTrue(res.memory_eligible)

    def test_2_stale_control_triggers_refresh_strategy_and_verifies(self) -> None:
        verifier = _StubVerifier(
            [_vr(VerificationStatus.VERIFIED_SUCCESS, action_id="rec-1", evidence=[_fresh_ev()])]
        )
        mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        stale_vr = _vr(
            VerificationStatus.VERIFIED_FAILURE,
            explanation="Unable to access target UIA control (stale handle).",
        )
        executed = []
        res = mgr.recover(
            original_request=self._req(),
            original_verification=stale_vr,
            executor_fn=lambda req, tok: executed.append(req.tool_name) or "refreshed",
        )
        self.assertTrue(res.recovered)
        self.assertEqual(res.failure_category, FailureCategory.STALE_CONTROL)
        self.assertEqual(executed, ["get_app_window_controls_info"])
        self.assertEqual(verifier.calls, 1)
        self.assertTrue(res.memory_eligible)
        self.assertTrue(any(e.policy_outcome == "RECOVERY:RECOVER" for e in self.audit.entries))

    def test_3_focus_lost_triggers_safe_window_focus_recovery(self) -> None:
        verifier = _StubVerifier(
            [_vr(VerificationStatus.VERIFIED_SUCCESS, action_id="rec-focus", evidence=[_fresh_ev()])]
        )
        mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        focus_vr = _vr(
            VerificationStatus.VERIFIED_FAILURE,
            explanation="Target window lost focus and is not in foreground.",
        )
        executed = []
        res = mgr.recover(
            original_request=self._req(),
            original_verification=focus_vr,
            executor_fn=lambda req, tok: executed.append(req.tool_name) or "focused",
        )
        self.assertTrue(res.recovered)
        self.assertEqual(res.failure_category, FailureCategory.FOCUS_LOST)
        self.assertEqual(executed, ["select_application_window"])
        self.assertEqual(verifier.calls, 1)

    def test_4_input_mismatch_does_not_blindly_repeat_typing(self) -> None:
        verifier = _StubVerifier(
            [_vr(VerificationStatus.VERIFIED_SUCCESS, action_id="rec-inspect", evidence=[_fresh_ev()])]
        )
        mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        mismatch_vr = _vr(
            VerificationStatus.VERIFIED_FAILURE,
            method="uia_text_readback",
            observed="UIA readback mismatch (actual_len=4, expected_len=5).",
            explanation="Observed text in target control does not match expected text.",
        )
        executed = []
        res = mgr.recover(
            original_request=self._req(tool="keyboard_input", args={"keys": "Hello"}),
            original_verification=mismatch_vr,
            executor_fn=lambda req, tok: executed.append(req.tool_name) or "inspected",
        )
        self.assertFalse(res.recovered)
        self.assertFalse(res.memory_eligible)
        self.assertEqual(res.failure_category, FailureCategory.INPUT_MISMATCH)
        self.assertEqual(executed, ["get_app_window_controls_info"])
        self.assertNotIn("keyboard_input", executed)

    def test_5_tool_error_retries_only_safe_idempotent_operations(self) -> None:
        # Non-idempotent keyboard_input must NOT retry.
        verifier = _StubVerifier([])
        mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        err_vr = _vr(VerificationStatus.VERIFIED_FAILURE, explanation="tool execution failed")
        res_non_idem = mgr.recover(
            original_request=self._req(tool="keyboard_input"),
            original_verification=err_vr,
            error_text="runtime tool error",
            executor_fn=lambda req, tok: self.fail("Should never retry non-idempotent tool"),
        )
        self.assertFalse(res_non_idem.recovered)
        self.assertEqual(res_non_idem.failure_category, FailureCategory.TOOL_ERROR)
        self.assertEqual(res_non_idem.attempts_used, 0)

        # Safe read-only tool MAY retry once.
        verifier2 = _StubVerifier(
            [_vr(VerificationStatus.VERIFIED_SUCCESS, evidence=[_fresh_ev()])]
        )
        mgr2 = RecoveryManager(risk_engine=self.risk, verifier=verifier2, audit_logger=self.audit)
        executed = []
        res_idem = mgr2.recover(
            original_request=self._req(tool="get_desktop_app_info", args={}),
            original_verification=err_vr,
            error_text="transient timeout",
            executor_fn=lambda req, tok: executed.append(req.tool_name) or "ok",
        )
        self.assertTrue(res_idem.recovered)
        self.assertEqual(executed, ["get_desktop_app_info"])

    def test_6_policy_blocked_never_retries(self) -> None:
        verifier = _StubVerifier([])
        mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        res = mgr.recover(
            original_request=self._req(tool="run_shell", args={"bash_command": "whatsapp"}),
            original_verification=_vr(VerificationStatus.VERIFIED_FAILURE),
            error_text="Command blocked by security policy: not in allow-list",
            executor_fn=lambda req, tok: self.fail("POLICY_BLOCKED must never execute recovery"),
        )
        self.assertFalse(res.recovered)
        self.assertEqual(res.failure_category, FailureCategory.POLICY_BLOCKED)
        self.assertEqual(res.decision, RecoveryDecision.STOP_POLICY_DENIED)
        self.assertEqual(res.attempts_used, 0)

    def test_7_uncertain_state_stops_recovery(self) -> None:
        verifier = _StubVerifier([])
        mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        res = mgr.recover(
            original_request=self._req(),
            original_verification=_vr(VerificationStatus.VERIFICATION_UNAVAILABLE, confidence=0.0),
            executor_fn=lambda req, tok: self.fail("UNCERTAIN_STATE must stop immediately"),
        )
        self.assertFalse(res.recovered)
        self.assertEqual(res.failure_category, FailureCategory.UNCERTAIN_STATE)
        self.assertEqual(res.decision, RecoveryDecision.STOP_UNCERTAIN_STATE)
        self.assertEqual(res.attempts_used, 0)

    def test_8_max_two_attempts_enforced(self) -> None:
        verifier = _StubVerifier(
            [
                _vr(VerificationStatus.VERIFIED_FAILURE, explanation="stale control"),
                _vr(VerificationStatus.VERIFIED_FAILURE, explanation="stale control"),
                _vr(VerificationStatus.VERIFIED_SUCCESS, evidence=[_fresh_ev()]),
            ]
        )
        mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        calls = []
        res = mgr.recover(
            original_request=self._req(),
            original_verification=_vr(VerificationStatus.VERIFIED_FAILURE, explanation="stale control"),
            executor_fn=lambda req, tok: calls.append(req.action_id) or "attempt",
        )
        self.assertFalse(res.recovered)
        self.assertEqual(res.decision, RecoveryDecision.STOP_ATTEMPT_LIMIT)
        self.assertEqual(res.attempts_used, 2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(verifier.calls, 2)

    def test_9_expired_approval_token_is_rejected(self) -> None:
        now = [1000.0]
        risk = RiskEngine(
            config={"risk_engine": {"approval_ttl_seconds": 1.0}},
            audit_logger=self.audit,
            clock=lambda: now[0],
        )
        orig_authorize = risk.authorize

        def expire_after_issue(*args, **kwargs):
            tok = orig_authorize(*args, **kwargs)
            now[0] += 5.0  # Advance past TTL before verify_and_consume.
            return tok

        verifier = _StubVerifier([])
        mgr = RecoveryManager(risk_engine=risk, verifier=verifier, audit_logger=self.audit)
        with patch.object(risk, "authorize", side_effect=expire_after_issue):
            res = mgr.recover(
                original_request=self._req(),
                original_verification=_vr(VerificationStatus.VERIFIED_FAILURE, explanation="stale control"),
                executor_fn=lambda req, tok: self.fail("Expired token must block execution"),
            )
        self.assertFalse(res.recovered)
        self.assertEqual(res.decision, RecoveryDecision.STOP_POLICY_DENIED)
        self.assertEqual(res.attempts_used, 0)

    def test_10_recovery_cannot_bypass_risk_classification_or_approval(self) -> None:
        verifier = _StubVerifier([])
        mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        # Force a HIGH-risk assessment for recovery action with no approval callback.
        orig_assess = self.risk.assess

        def force_high(req):
            a = orig_assess(req)
            return a.model_copy(
                update={
                    "risk_level": RiskLevel.HIGH,
                    "decision": a.decision.REQUIRE_APPROVAL,
                    "requires_approval": True,
                }
            )

        with patch.object(self.risk, "assess", side_effect=force_high):
            res = mgr.recover(
                original_request=self._req(),
                original_verification=_vr(VerificationStatus.VERIFIED_FAILURE, explanation="stale control"),
                executor_fn=lambda req, tok: self.fail("Unapproved HIGH risk recovery must not run"),
                approval_callback=None,
            )
        self.assertFalse(res.recovered)
        self.assertEqual(res.decision, RecoveryDecision.STOP_POLICY_DENIED)

    def test_11_recursive_recovery_and_timeout_are_blocked(self) -> None:
        verifier = _StubVerifier([])
        mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        res_rec = mgr.recover(
            original_request=self._req(),
            original_verification=_vr(VerificationStatus.VERIFIED_FAILURE, explanation="stale control"),
            is_recovery_action=True,
        )
        self.assertFalse(res_rec.recovered)
        self.assertEqual(res_rec.decision, RecoveryDecision.STOP_NON_RECOVERABLE)

        # Timeout check via advancing clock.
        ticks = iter([0.0, 100.0])
        mgr_to = RecoveryManager(
            risk_engine=self.risk,
            verifier=verifier,
            audit_logger=self.audit,
            config=RecoveryConfig(timeout_seconds=10.0),
            clock=lambda: next(ticks, 100.0),
        )
        res_to = mgr_to.recover(
            original_request=self._req(),
            original_verification=_vr(VerificationStatus.VERIFIED_FAILURE, explanation="stale control"),
            executor_fn=lambda req, tok: self.fail("Timed-out recovery must not execute"),
        )
        self.assertFalse(res_to.recovered)
        self.assertEqual(res_to.decision, RecoveryDecision.STOP_TIMEOUT)

    def test_12_audit_events_recorded_for_every_decision(self) -> None:
        verifier = _StubVerifier([])
        mgr = RecoveryManager(risk_engine=self.risk, verifier=verifier, audit_logger=self.audit)
        mgr.recover(
            original_request=self._req(),
            original_verification=_vr(VerificationStatus.VERIFICATION_UNAVAILABLE),
        )
        self.assertTrue(len(self.audit.entries) >= 1)
        self.assertTrue(
            any(e.policy_outcome.startswith("RECOVERY:") for e in self.audit.entries)
        )


if __name__ == "__main__":
    unittest.main()

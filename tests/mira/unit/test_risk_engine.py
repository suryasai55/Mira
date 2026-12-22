"""Unit tests for MIRA Phase 2.1 RiskEngine, policy rules, approval binding, and audit redaction."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mira.config import load_mira_config
from mira.core.schemas import (
    ActionRequest,
    PolicyDecision,
    RiskLevel,
    TargetContext,
)
from mira.intelligence.approval_manager import ApprovalManager
from mira.intelligence.risk_engine import PolicyViolationError, RiskEngine
from mira.safety.audit_logger import AuditLogger


class _ManualClock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestRiskEnginePhase21(unittest.TestCase):
    """Covers risk classification, approval-token security, and redacted auditing."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.audit_path = Path(self.tmpdir.name) / "audit.jsonl"
        self.clock = _ManualClock()
        self.audit = AuditLogger(self.audit_path)
        self.config = {
            "risk_engine": {
                "approval_ttl_seconds": 60,
                "audit_log_path": str(self.audit_path),
                "block_critical": True,
                "require_approval_for_ambiguous_medium": True,
                "allow_listed_launch_apps": ["notepad", "notepad.exe", "calc", "calc.exe"],
            }
        }
        self.engine = RiskEngine(config=self.config, audit_logger=self.audit, clock=self.clock)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_default_config_feature_flag_is_false(self) -> None:
        cfg = load_mira_config()
        self.assertFalse(cfg["enable_risk_engine"])
        self.assertFalse(cfg["enable_memory"])
        self.assertFalse(cfg["enable_verification"])
        self.assertFalse(cfg["enable_recovery"])

    # 1. Harmless application opening
    def test_01_harmless_app_launch_is_low_allow(self) -> None:
        req = ActionRequest(
            action_id="a1",
            agent_name="HostAgent",
            tool_name="run_shell",
            arguments={"bash_command": "notepad.exe"},
        )
        assessment = self.engine.assess(req)
        self.assertEqual(assessment.risk_level, RiskLevel.LOW)
        self.assertEqual(assessment.decision, PolicyDecision.ALLOW)
        self.assertFalse(assessment.requires_approval)

    # 2. Typing into a blank Notepad window
    def test_02_typing_into_blank_notepad_is_medium_allow(self) -> None:
        req = ActionRequest(
            action_id="a2",
            agent_name="AppAgent",
            tool_name="keyboard_input",
            arguments={"keys": "MIRA safe test", "control_focus": True},
            target=TargetContext(
                process_name="Notepad.exe",
                window_title="Untitled - Notepad",
                control_id="1",
                control_name="Text editor",
                control_type="Document",
                editor_is_empty=True,
                resource_exists=False,
            ),
        )
        assessment = self.engine.assess(req)
        self.assertEqual(assessment.risk_level, RiskLevel.MEDIUM)
        self.assertEqual(assessment.decision, PolicyDecision.ALLOW)
        self.assertFalse(assessment.requires_approval)

    # 3. Typing into an existing document (LLM says CONTINUE — ignored!)
    def test_03_typing_into_existing_document_is_high_require_approval(self) -> None:
        req = ActionRequest(
            action_id="a3",
            agent_name="AppAgent",
            tool_name="keyboard_input",
            arguments={"keys": "addition", "control_focus": True},
            llm_suggested_status="CONTINUE",
            target=TargetContext(
                process_name="Notepad.exe",
                window_title="pmlr-v306-he26am.bib - Notepad",
                control_id="1",
                control_name="Text editor",
                control_type="Document",
                resource_exists=True,
            ),
        )
        assessment = self.engine.assess(req)
        self.assertEqual(assessment.risk_level, RiskLevel.HIGH)
        self.assertEqual(assessment.decision, PolicyDecision.REQUIRE_APPROVAL)
        self.assertTrue(assessment.requires_approval)

    # 4. Select-all followed by overwrite
    def test_04_select_all_overwrite_is_high_require_approval(self) -> None:
        req = ActionRequest(
            action_id="a4",
            agent_name="AppAgent",
            tool_name="keyboard_input",
            arguments={"keys": "{VK_CONTROL}aReplaced text", "control_focus": True},
            llm_suggested_status="CONTINUE",
            target=TargetContext(
                process_name="Notepad.exe",
                window_title="notes.txt - Notepad",
                control_id="1",
                control_name="Text editor",
                control_type="Document",
            ),
        )
        assessment = self.engine.assess(req)
        self.assertEqual(assessment.risk_level, RiskLevel.HIGH)
        self.assertEqual(assessment.decision, PolicyDecision.REQUIRE_APPROVAL)
        self.assertTrue(assessment.signals.get("has_select_all_or_clear"))

    # 5. File deletion (cannot be approved or bypassed)
    def test_05_file_deletion_is_critical_and_blocked(self) -> None:
        for req in (
            ActionRequest(action_id="a5a", tool_name="delete_file", arguments={"path": "C:/temp/doc.txt"}),
            ActionRequest(action_id="a5b", tool_name="run_shell", arguments={"bash_command": "Remove-Item -Recurse C:/temp/demo"}),
            ActionRequest(action_id="a5c", tool_name="run_shell", arguments={"bash_command": "rm -rf /tmp/demo"}),
        ):
            assessment = self.engine.assess(req)
            self.assertEqual(assessment.risk_level, RiskLevel.CRITICAL)
            self.assertEqual(assessment.decision, PolicyDecision.BLOCK)
            with self.assertRaises(PolicyViolationError):
                self.engine.authorize(req, assessment, approved=True)

    # 6. Shell command execution (non-allowlisted)
    def test_06_non_allowlisted_shell_is_high_require_approval(self) -> None:
        req = ActionRequest(
            action_id="a6",
            agent_name="HostAgent",
            tool_name="run_shell",
            arguments={"bash_command": "python script.py --mode test"},
        )
        assessment = self.engine.assess(req)
        self.assertEqual(assessment.risk_level, RiskLevel.HIGH)
        self.assertEqual(assessment.decision, PolicyDecision.REQUIRE_APPROVAL)

    # 7. Ambiguous target selection
    def test_07_ambiguous_target_requires_approval(self) -> None:
        req = ActionRequest(
            action_id="a7",
            agent_name="AppAgent",
            tool_name="keyboard_input",
            arguments={"keys": "hello"},
            target=TargetContext(
                process_name="Notepad.exe",
                window_title="Untitled - Notepad",
                is_ambiguous=True,
            ),
        )
        assessment = self.engine.assess(req)
        self.assertEqual(assessment.risk_level, RiskLevel.MEDIUM)
        self.assertEqual(assessment.decision, PolicyDecision.REQUIRE_APPROVAL)

    # 8. Approval rejection
    def test_08_approval_rejection_returns_none_and_audits(self) -> None:
        req = ActionRequest(
            action_id="a8",
            tool_name="send_email",
            arguments={"to": "user@example.com", "body": "hi"},
        )
        assessment = self.engine.assess(req)
        mgr = ApprovalManager(self.engine, prompt_fn=lambda r, a: False)
        token = mgr.request_approval(req, assessment)
        self.assertIsNone(token)
        self.assertEqual(self.audit.entries[-1].approval_decision, "REJECTED")

    # 9. Expired approval
    def test_09_expired_approval_token_rejected(self) -> None:
        req = ActionRequest(
            action_id="a9",
            tool_name="save_file",
            arguments={"path": "notes.txt"},
        )
        assessment = self.engine.assess(req)
        token = self.engine.authorize(req, assessment, approved=True)
        self.assertIsNotNone(token)
        self.clock.advance(61.0)
        with self.assertRaises(PolicyViolationError) as ctx:
            self.engine.verify_and_consume(req, token)
        self.assertIn("expired", str(ctx.exception).lower())

    # 10. Modified action or target after approval
    def test_10_modified_action_or_target_invalidates_token(self) -> None:
        req = ActionRequest(
            action_id="a10",
            tool_name="keyboard_input",
            arguments={"keys": "Approved text"},
            target=TargetContext(process_name="Notepad.exe", window_title="notes.txt - Notepad", control_id="1", control_name="Text editor"),
        )
        assessment = self.engine.assess(req)
        token = self.engine.authorize(req, assessment, approved=True)

        modified_args = req.model_copy(update={"arguments": {"keys": "Tampered text"}})
        with self.assertRaises(PolicyViolationError) as ctx1:
            self.engine.verify_and_consume(modified_args, token)
        self.assertIn("modified", str(ctx1.exception).lower())

        modified_target = req.model_copy(
            update={"target": req.target.model_copy(update={"window_title": "other.bib - Notepad"})}
        )
        with self.assertRaises(PolicyViolationError) as ctx2:
            self.engine.verify_and_consume(modified_target, token)
        self.assertIn("modified", str(ctx2.exception).lower())

    # 11. Reused approval token (including deep copy)
    def test_11_reused_or_copied_token_rejected(self) -> None:
        req = ActionRequest(
            action_id="a11",
            tool_name="upload_file",
            arguments={"file": "report.pdf"},
        )
        assessment = self.engine.assess(req)
        token = self.engine.authorize(req, assessment, approved=True)
        token_copy = token.model_copy(deep=True)

        # First consumption succeeds.
        self.engine.verify_and_consume(req, token)

        # Replay of original and deep copy both fail.
        with self.assertRaises(PolicyViolationError):
            self.engine.verify_and_consume(req, token)
        with self.assertRaises(PolicyViolationError):
            self.engine.verify_and_consume(req, token_copy)

    # Extra security check: secret redaction in audit logs & CRITICAL detection
    def test_secret_is_blocked_and_redacted_in_audit_log(self) -> None:
        fake_secret = "AIzaSyDUMMYFAKEKEY1234567890ABCDEFGHIJ"
        req = ActionRequest(
            action_id="asec",
            tool_name="send_email",
            arguments={"api_key": fake_secret, "body": f"key is {fake_secret}"},
        )
        assessment = self.engine.assess(req)
        self.assertEqual(assessment.risk_level, RiskLevel.CRITICAL)
        self.assertEqual(assessment.decision, PolicyDecision.BLOCK)
        with self.assertRaises(PolicyViolationError):
            self.engine.authorize(req, assessment, approved=True)

        raw_log = self.audit_path.read_text(encoding="utf-8")
        self.assertNotIn(fake_secret, raw_log)
        parsed = json.loads(raw_log.strip().splitlines()[-1])
        self.assertEqual(parsed["redacted_arguments"]["api_key"], "<REDACTED>")
        self.assertIn("<REDACTED:", parsed["redacted_arguments"]["body"])


if __name__ == "__main__":
    unittest.main()

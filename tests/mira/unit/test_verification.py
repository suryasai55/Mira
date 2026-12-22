"""Unit tests for MIRA Phase 2.2 Evidence-Based Verification Engine."""

from __future__ import annotations

import hashlib
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from mira.config import load_mira_config
from mira.core.schemas import ActionRequest, TargetContext
from mira.verification import (
    Evidence,
    EvidenceCollector,
    EvidenceType,
    ExpectedOutcome,
    VerificationStatus,
    Verifier,
    derive_expected_outcome,
)


def _ok_tool_result() -> SimpleNamespace:
    return SimpleNamespace(status="success", error=None, result="ok")


class TestVerificationPhase22(unittest.TestCase):
    """Covers all deterministic verification semantics, contradictions, and safety rules."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_default_config_verification_flag_is_false(self) -> None:
        cfg = load_mira_config()
        self.assertFalse(cfg["enable_verification"])

    # 1. Notepad process/window exists after launch
    def test_01_notepad_launch_window_and_process_verified_success(self) -> None:
        collector = EvidenceCollector(
            process_provider=lambda: [{"pid": 1234, "name": "Notepad.exe"}],
            window_provider=lambda: [
                {"handle": 1001, "title": "Untitled - Notepad", "class_name": "Notepad", "process_id": 1234, "is_visible": True, "is_enabled": True}
            ],
        )
        verifier = Verifier(collector)
        req = ActionRequest(action_id="v1", tool_name="run_shell", arguments={"bash_command": "notepad.exe"})
        res = verifier.verify(request=req, execution_result=_ok_tool_result())
        self.assertEqual(res.verification_status, VerificationStatus.VERIFIED_SUCCESS)
        self.assertEqual(res.contradictions, [])
        self.assertGreaterEqual(res.confidence, 0.85)

    # 2. Expected text appears in a UIA control
    def test_02_expected_text_matches_uia_readback(self) -> None:
        collector = EvidenceCollector(
            process_provider=lambda: [{"pid": 1234, "name": "Notepad.exe"}],
            window_provider=lambda: [
                {"handle": 1001, "title": "Untitled - Notepad", "class_name": "Notepad", "process_id": 1234, "is_visible": True, "is_enabled": True}
            ],
            control_reader=lambda win, exp: {
                "window_handle": win["handle"],
                "window_title": win["title"],
                "control_found": True,
                "control_name": "Text editor",
                "control_type": "Document",
                "is_enabled": True,
                "is_visible": True,
                "text": "MIRA Phase 2.2 verified.",
            },
        )
        verifier = Verifier(collector)
        req = ActionRequest(
            action_id="v2",
            tool_name="keyboard_input",
            arguments={"keys": "MIRA Phase 2.2 verified."},
            target=TargetContext(process_name="Notepad.exe", window_title="Untitled - Notepad", control_name="Text editor", control_type="Document"),
        )
        res = verifier.verify(request=req, execution_result=_ok_tool_result())
        self.assertEqual(res.verification_status, VerificationStatus.VERIFIED_SUCCESS)
        self.assertEqual(res.verification_method, "uia_text_readback")

    # 3 & 9. Expected text absent even though tool returned success
    def test_03_09_text_mismatch_with_tool_success_is_verified_failure(self) -> None:
        collector = EvidenceCollector(
            process_provider=lambda: [{"pid": 1234, "name": "Notepad.exe"}],
            window_provider=lambda: [
                {"handle": 1001, "title": "Untitled - Notepad", "class_name": "Notepad", "process_id": 1234, "is_visible": True, "is_enabled": True}
            ],
            control_reader=lambda win, exp: {
                "window_handle": win["handle"],
                "window_title": win["title"],
                "control_found": True,
                "control_name": "Text editor",
                "control_type": "Document",
                "is_enabled": True,
                "is_visible": True,
                "text": "MIRAPhase2.2verified.",  # Missing spaces!
            },
        )
        verifier = Verifier(collector)
        req = ActionRequest(
            action_id="v3",
            tool_name="keyboard_input",
            arguments={"keys": "MIRA Phase 2.2 verified."},
            target=TargetContext(process_name="Notepad.exe", window_title="Untitled - Notepad"),
        )
        res = verifier.verify(request=req, execution_result=_ok_tool_result())
        self.assertEqual(res.verification_status, VerificationStatus.VERIFIED_FAILURE)
        self.assertTrue(any("Tool reported success" in c for c in res.contradictions))

    # 4. Target window cannot be located
    def test_04_target_window_not_found_is_verified_failure(self) -> None:
        collector = EvidenceCollector(
            process_provider=lambda: [],
            window_provider=lambda: [],
        )
        verifier = Verifier(collector)
        req = ActionRequest(action_id="v4", tool_name="run_shell", arguments={"bash_command": "calc.exe"})
        res = verifier.verify(request=req, execution_result=_ok_tool_result())
        self.assertEqual(res.verification_status, VerificationStatus.VERIFIED_FAILURE)
        self.assertTrue(res.contradictions)

    # 5. UIA control cannot be accessed
    def test_05_inaccessible_uia_control_is_unavailable(self) -> None:
        def broken_reader(win, exp):
            raise RuntimeError("COM E_ACCESSDENIED")

        collector = EvidenceCollector(
            process_provider=lambda: [{"pid": 1234, "name": "Notepad.exe"}],
            window_provider=lambda: [
                {"handle": 1001, "title": "Untitled - Notepad", "class_name": "Notepad", "process_id": 1234, "is_visible": True, "is_enabled": True}
            ],
            control_reader=broken_reader,
        )
        verifier = Verifier(collector)
        req = ActionRequest(
            action_id="v5",
            tool_name="keyboard_input",
            arguments={"keys": "hello"},
            target=TargetContext(process_name="Notepad.exe", window_title="Untitled - Notepad"),
        )
        res = verifier.verify(request=req, execution_result=_ok_tool_result())
        self.assertEqual(res.verification_status, VerificationStatus.VERIFICATION_UNAVAILABLE)

    # 6. File creation verified
    def test_06_file_creation_verified_success(self) -> None:
        fpath = self.tmp / "created.txt"
        fpath.write_text("hello mira", encoding="utf-8")
        verifier = Verifier()
        req = ActionRequest(action_id="v6", tool_name="create_file", arguments={"path": str(fpath), "content": "hello mira"})
        res = verifier.verify(request=req, execution_result=_ok_tool_result())
        self.assertEqual(res.verification_status, VerificationStatus.VERIFIED_SUCCESS)

    # 7. File modification verified via sha256 + content + previous_sha256
    def test_07_file_modification_verified_with_hash(self) -> None:
        fpath = self.tmp / "mod.txt"
        old_bytes = b"version 1"
        new_bytes = b"version 2 updated"
        old_sha = hashlib.sha256(old_bytes).hexdigest()
        new_sha = hashlib.sha256(new_bytes).hexdigest()
        fpath.write_bytes(new_bytes)

        verifier = Verifier()
        req = ActionRequest(action_id="v7", tool_name="write_file", arguments={"path": str(fpath)})
        exp = ExpectedOutcome(
            outcome_type="file_modified",
            expected_file_path=str(fpath),
            previous_sha256=old_sha,
            expected_sha256=new_sha,
            expected_content_substring="updated",
        )
        res = verifier.verify(request=req, expected=exp, execution_result=_ok_tool_result())
        self.assertEqual(res.verification_status, VerificationStatus.VERIFIED_SUCCESS)

    # 8. File does not exist after attempted creation
    def test_08_missing_file_is_verified_failure(self) -> None:
        missing = self.tmp / "does_not_exist.txt"
        verifier = Verifier()
        req = ActionRequest(action_id="v8", tool_name="create_file", arguments={"path": str(missing)})
        res = verifier.verify(request=req, execution_result=_ok_tool_result())
        self.assertEqual(res.verification_status, VerificationStatus.VERIFIED_FAILURE)
        self.assertTrue(any("does not exist" in c for c in res.contradictions))

    # 10. Evidence sources contradict one another (window absent, process present)
    def test_10_contradictory_evidence_recorded_and_not_success(self) -> None:
        collector = EvidenceCollector(
            process_provider=lambda: [{"pid": 99, "name": "Notepad.exe"}],
            window_provider=lambda: [],
        )
        verifier = Verifier(collector)
        req = ActionRequest(action_id="v10", tool_name="run_shell", arguments={"bash_command": "notepad.exe"})
        res = verifier.verify(request=req, execution_result=_ok_tool_result())
        self.assertNotEqual(res.verification_status, VerificationStatus.VERIFIED_SUCCESS)
        self.assertEqual(res.verification_status, VerificationStatus.PARTIALLY_VERIFIED)
        self.assertGreaterEqual(len(res.contradictions), 1)

    # 11. Partial outcome (file exists, expected content absent)
    def test_11_file_exists_but_content_missing_is_partially_verified(self) -> None:
        fpath = self.tmp / "partial.txt"
        fpath.write_text("unrelated content", encoding="utf-8")
        verifier = Verifier()
        req = ActionRequest(
            action_id="v11",
            tool_name="write_file",
            arguments={"path": str(fpath), "content": "expected payload"},
        )
        res = verifier.verify(request=req, execution_result=_ok_tool_result())
        self.assertEqual(res.verification_status, VerificationStatus.PARTIALLY_VERIFIED)
        self.assertTrue(res.contradictions)

    # 12. Evidence collection raises an exception
    def test_12_collector_exception_handled_gracefully(self) -> None:
        def boom():
            raise OSError("psutil access error")

        collector = EvidenceCollector(process_provider=boom, window_provider=boom)
        verifier = Verifier(collector)
        req = ActionRequest(action_id="v12", tool_name="run_shell", arguments={"bash_command": "notepad.exe"})
        res = verifier.verify(request=req, execution_result=_ok_tool_result())
        self.assertEqual(res.verification_status, VerificationStatus.VERIFICATION_UNAVAILABLE)
        self.assertTrue(any(e.collection_error for e in res.evidence))

    # 13. Wrong window with similar title must NOT match
    def test_13_similar_window_title_is_rejected(self) -> None:
        collector = EvidenceCollector(
            process_provider=lambda: [{"pid": 55, "name": "Notepad.exe"}],
            window_provider=lambda: [
                {"handle": 2001, "title": "notes.txt.bak - Notepad", "class_name": "Notepad", "process_id": 55, "is_visible": True, "is_enabled": True}
            ],
            control_reader=lambda win, exp: {
                "window_handle": win["handle"],
                "window_title": win["title"],
                "control_found": True,
                "text": "hello",
            },
        )
        verifier = Verifier(collector)
        req = ActionRequest(
            action_id="v13",
            tool_name="keyboard_input",
            arguments={"keys": "hello"},
            target=TargetContext(process_name="Notepad.exe", window_title="notes.txt - Notepad"),
        )
        res = verifier.verify(request=req, execution_result=_ok_tool_result())
        self.assertEqual(res.verification_status, VerificationStatus.VERIFIED_FAILURE)

    # 14. Unavailable verification (unknown action / key chord) never marked success
    def test_14_unknown_outcome_and_key_chord_never_marked_success(self) -> None:
        verifier = Verifier()
        req1 = ActionRequest(action_id="v14a", tool_name="custom_unclassified_tool")
        res1 = verifier.verify(request=req1, execution_result=_ok_tool_result())
        self.assertEqual(res1.verification_status, VerificationStatus.VERIFICATION_UNAVAILABLE)

        req2 = ActionRequest(action_id="v14b", tool_name="keyboard_input", arguments={"keys": "{VK_CONTROL}s"})
        self.assertEqual(derive_expected_outcome(req2).outcome_type, "unknown")
        res2 = verifier.verify(request=req2, execution_result=_ok_tool_result())
        self.assertEqual(res2.verification_status, VerificationStatus.VERIFICATION_UNAVAILABLE)

    # Extra: stale evidence is ignored
    def test_stale_evidence_is_not_trusted(self) -> None:
        now = time.time()
        stale_ev = [
            Evidence(
                evidence_type=EvidenceType.WINDOW_STATE,
                source="cached",
                collected_epoch=now - 60.0,
                observed_value={"found": True, "matched_title": "Untitled - Notepad"},
                reliability=0.9,
            )
        ]
        verifier = Verifier()
        req = ActionRequest(action_id="vstale", tool_name="run_shell", arguments={"bash_command": "notepad.exe"})
        res = verifier.verify(request=req, evidence=stale_ev, action_started_at=now)
        self.assertEqual(res.verification_status, VerificationStatus.VERIFICATION_UNAVAILABLE)
        self.assertTrue(res.evidence[0].stale)

    # Extra: secrets are redacted from evidence records
    def test_secret_redacted_from_evidence(self) -> None:
        fake_key = "AIzaSyDUMMYFAKEKEY1234567890ABCDEFGHIJ"
        collector = EvidenceCollector(
            process_provider=lambda: [{"pid": 1, "name": "Notepad.exe"}],
            window_provider=lambda: [
                {"handle": 1, "title": "Untitled - Notepad", "class_name": "Notepad", "process_id": 1, "is_visible": True, "is_enabled": True}
            ],
            control_reader=lambda win, exp: {
                "window_handle": 1,
                "window_title": "Untitled - Notepad",
                "control_found": True,
                "text": f"token={fake_key}",
            },
        )
        verifier = Verifier(collector)
        req = ActionRequest(
            action_id="vsec",
            tool_name="keyboard_input",
            arguments={"keys": f"token={fake_key}"},
            target=TargetContext(process_name="Notepad.exe", window_title="Untitled - Notepad"),
        )
        res = verifier.verify(request=req, execution_result={"status": "success", "api_key": fake_key})
        serialized = res.model_dump_json()
        self.assertNotIn(fake_key, serialized)


if __name__ == "__main__":
    unittest.main()

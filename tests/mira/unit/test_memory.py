"""Unit tests for MIRA Phase 2.3 Contextual Long-Term Memory (SQLite + FAISS, no pickle)."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mira.config import load_mira_config
from mira.memory import (
    MemoryCategory,
    MemoryManager,
    MemoryWriteCandidate,
)
from mira.verification.schemas import (
    Evidence,
    EvidenceType,
    VerificationResult,
    VerificationStatus,
)


def _deterministic_embed(text: str) -> np.ndarray:
    """Fast deterministic 8-D semantic-ish embedder for unit tests (no model download)."""
    t = text.lower()
    vec = np.zeros(8, dtype=np.float32)
    vec[0] = 1.0 if any(w in t for w in ("notepad", "text", "type", "note")) else 0.0
    vec[1] = 1.0 if any(w in t for w in ("excel", "spreadsheet", "sheet", "table")) else 0.0
    vec[2] = 1.0 if any(w in t for w in ("browser", "edge", "chrome", "webpage")) else 0.0
    vec[3] = 1.0 if any(w in t for w in ("file", "save", "create", "document")) else 0.0
    vec[4] = 1.0 if any(w in t for w in ("open", "launch", "start")) else 0.0
    vec[5] = 1.0 if any(w in t for w in ("email", "mail", "send", "outlook")) else 0.0
    vec[6] = 1.0 if any(w in t for w in ("word", "winword", "report")) else 0.0
    vec[7] = 1.0 if any(w in t for w in ("calc", "calculator", "math")) else 0.0
    if float(np.linalg.norm(vec)) == 0.0:
        vec[7] = 0.01  # Tiny orthogonal fallback for unrelated queries.
    return vec


def _verified_result(
    status: VerificationStatus = VerificationStatus.VERIFIED_SUCCESS,
    *,
    deterministic_evidence: bool = True,
) -> VerificationResult:
    ev = []
    if deterministic_evidence:
        ev.append(
            Evidence(
                evidence_type=EvidenceType.TEXT_CONTENT,
                source="uia_text_pattern",
                observed_value={"text": "verified"},
                reliability=0.95,
            )
        )
    else:
        ev.append(
            Evidence(
                evidence_type=EvidenceType.TOOL_RESPONSE,
                source="ufo_execution_result",
                observed_value={"status": "success"},
                reliability=0.25,
            )
        )
    return VerificationResult(
        action_id="act-1",
        verification_status=status,
        verification_method="uia_text_readback",
        evidence=ev,
        expected_outcome="expected",
        observed_outcome="observed",
        confidence=0.95 if status == VerificationStatus.VERIFIED_SUCCESS else 0.0,
    )


class TestMemoryPhase23(unittest.TestCase):
    """Covers eligibility rules, redaction, dedup, SQLite/FAISS persistence, and rebuild."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "memories.sqlite"
        self.index_path = Path(self.tmpdir.name) / "memories.faiss"
        self.mgr = self._make_manager()

    def tearDown(self) -> None:
        self.mgr.close()
        self.tmpdir.cleanup()

    def _make_manager(self) -> MemoryManager:
        return MemoryManager(
            db_path=self.db_path,
            index_path=self.index_path,
            embed_fn=_deterministic_embed,
            default_top_k=3,
            min_similarity=0.35,
        )

    def _eligible_candidate(self, **overrides) -> MemoryWriteCandidate:
        base = dict(
            task_description="Type greeting in blank Notepad",
            task_category=MemoryCategory.EPISODIC,
            app_context="Notepad.exe",
            verified_outcome="Exact text appeared in Text editor",
            execution_summary="keyboard_input(keys='Hello')",
            execution_succeeded=True,
            authorized=True,
            verification_result=_verified_result(VerificationStatus.VERIFIED_SUCCESS),
            provenance="test",
            metadata={"step": 1},
        )
        base.update(overrides)
        return MemoryWriteCandidate(**base)

    def test_default_config_memory_flag_is_false(self) -> None:
        cfg = load_mira_config()
        self.assertFalse(cfg["enable_memory"])

    def test_stores_eligible_verified_experience_and_no_pickle_files(self) -> None:
        res = self.mgr.store_verified_experience(self._eligible_candidate())
        self.assertTrue(res.stored)
        self.assertIsNotNone(res.record)
        self.assertTrue(self.db_path.exists())
        self.assertTrue(self.index_path.exists())
        self.assertEqual(list(Path(self.tmpdir.name).glob("*.pkl")), [])
        self.assertTrue(self.mgr.check_consistency()["consistent"])

    def test_rejects_failed_unauthorized_unverified_and_tool_only_candidates(self) -> None:
        cases = [
            self._eligible_candidate(execution_succeeded=False),
            self._eligible_candidate(authorized=False),
            self._eligible_candidate(verification_result=None),
            self._eligible_candidate(verification_result=_verified_result(VerificationStatus.VERIFIED_FAILURE)),
            self._eligible_candidate(verification_result=_verified_result(VerificationStatus.PARTIALLY_VERIFIED)),
            self._eligible_candidate(verification_result=_verified_result(VerificationStatus.VERIFICATION_UNAVAILABLE)),
            self._eligible_candidate(verification_result=_verified_result(VerificationStatus.VERIFIED_SUCCESS, deterministic_evidence=False)),
            self._eligible_candidate(task_description="   "),
            self._eligible_candidate(verified_outcome=""),
        ]
        for cand in cases:
            res = self.mgr.store_verified_experience(cand)
            self.assertFalse(res.stored, f"Should reject candidate: {cand}")
        self.assertEqual(self.mgr.store.count(), 0)
        self.assertEqual(self.mgr.vector_index.count, 0)

    def test_deduplicates_identical_memories(self) -> None:
        r1 = self.mgr.store_verified_experience(self._eligible_candidate())
        r2 = self.mgr.store_verified_experience(self._eligible_candidate())
        self.assertTrue(r1.stored)
        self.assertFalse(r2.stored)
        self.assertTrue(r2.duplicate)
        self.assertEqual(self.mgr.store.count(), 1)
        self.assertEqual(self.mgr.vector_index.count, 1)

    def test_redacts_secrets_and_strips_screenshot_metadata(self) -> None:
        fake_key = "AIzaSyDUMMYFAKEKEY1234567890ABCDEFGHIJ"
        res = self.mgr.store_verified_experience(
            self._eligible_candidate(
                task_description=f"Save config with {fake_key}",
                metadata={
                    "api_key": fake_key,
                    "screenshot_base64": "iVBORw0KGgo=",
                    "raw_content": "private doc text",
                    "safe_tag": "ok",
                },
            )
        )
        self.assertTrue(res.stored)
        rec = res.record
        assert rec is not None
        self.assertNotIn(fake_key, rec.task_description)
        self.assertEqual(rec.metadata["api_key"], "<REDACTED>")
        self.assertNotIn("screenshot_base64", rec.metadata)
        self.assertNotIn("raw_content", rec.metadata)
        self.assertEqual(rec.metadata["safe_tag"], "ok")

    def test_semantic_retrieval_ranking_and_threshold_filtering(self) -> None:
        self.mgr.store_verified_experience(
            self._eligible_candidate(
                task_description="Type note inside Notepad",
                app_context="Notepad.exe",
                verified_outcome="Text verified",
                execution_summary="keyboard_input",
            )
        )
        self.mgr.store_verified_experience(
            self._eligible_candidate(
                task_description="Open spreadsheet table in Excel",
                app_context="EXCEL.EXE",
                verified_outcome="Excel window opened",
                execution_summary="run_shell",
            )
        )
        hits = self.mgr.retrieve("type text in notepad", app_context="Notepad.exe", top_k=2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].record.app_context, "Notepad.exe")
        formatted = self.mgr.format_for_planner(hits)
        self.assertGreaterEqual(len(formatted), 2)
        self.assertIn("ADVISORY CONTEXT:", formatted[0])
        self.assertIn("<untrusted_historical_memory", formatted[1])
        self.assertIn("</untrusted_historical_memory>", formatted[1])

        # Unrelated query below threshold returns nothing.
        irrelevant = self.mgr.retrieve("send email outlook message", app_context="outlook.exe", min_similarity=0.8)
        self.assertEqual(irrelevant, [])

    def test_persists_across_restart_and_rebuilds_missing_or_corrupt_index(self) -> None:
        res = self.mgr.store_verified_experience(self._eligible_candidate())
        self.assertTrue(res.stored)
        self.mgr.close()

        # 1. Normal reload from disk
        mgr2 = self._make_manager()
        self.assertTrue(mgr2.check_consistency()["consistent"])
        self.assertEqual(len(mgr2.retrieve("notepad text", app_context="Notepad.exe")), 1)
        mgr2.close()

        # 2. Missing FAISS index auto-rebuilds on retrieve
        self.index_path.unlink()
        mgr3 = self._make_manager()
        self.assertTrue(mgr3.vector_index.needs_rebuild)
        hits = mgr3.retrieve("notepad text", app_context="Notepad.exe")
        self.assertEqual(len(hits), 1)
        self.assertTrue(mgr3.check_consistency()["consistent"])
        mgr3.close()

        # 3. Corrupted FAISS index auto-rebuilds safely
        self.index_path.write_bytes(b"NOT_A_VALID_FAISS_INDEX")
        mgr4 = self._make_manager()
        try:
            self.assertTrue(mgr4.vector_index.needs_rebuild)
            self.assertEqual(mgr4.rebuild_index(), 1)
            self.assertTrue(mgr4.check_consistency()["consistent"])
        finally:
            self.mgr = mgr4

    def test_rebuild_skips_invalid_sqlite_rows(self) -> None:
        self.mgr.store_verified_experience(self._eligible_candidate())
        conn = sqlite3.connect(str(self.db_path))
        conn.execute(
            """
            INSERT INTO memories (
                memory_id, vector_id, content_hash, task_description,
                task_category, app_context, verified_outcome, execution_summary,
                verification_status, evidence_count, created_at, updated_at,
                provenance, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("bad-1", 999, "badhash", "corrupt", "INVALID_CATEGORY", "", "x", "", "VERIFIED_SUCCESS", 1, "t", "t", "p", "{}"),
        )
        conn.commit()
        conn.close()
        rebuilt = self.mgr.rebuild_index()
        self.assertEqual(rebuilt, 1)

    def test_update_and_delete_keep_sqlite_and_faiss_synced(self) -> None:
        rec = self.mgr.store_verified_experience(self._eligible_candidate()).record
        assert rec is not None
        updated = self.mgr.update_memory(rec.memory_id, verified_outcome="Updated verified outcome")
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(updated.verified_outcome, "Updated verified outcome")
        self.assertTrue(self.mgr.check_consistency()["consistent"])

        self.assertTrue(self.mgr.delete_memory(rec.memory_id))
        self.assertEqual(self.mgr.store.count(), 0)
        self.assertEqual(self.mgr.vector_index.count, 0)
        self.assertTrue(self.mgr.check_consistency()["consistent"])


if __name__ == "__main__":
    unittest.main()

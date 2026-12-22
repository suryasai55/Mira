"""MemoryWriter: validates eligibility, redacts secrets, deduplicates, and persists memories."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any, Dict, Tuple

from mira.memory.memory_store import MemoryStore
from mira.memory.models import MemoryRecord, MemoryWriteCandidate, MemoryWriteResult
from mira.memory.vector_index import VectorIndex
from mira.safety.policy import redact_sensitive_data
from mira.verification.schemas import EvidenceType, VerificationStatus

# Only non-stale deterministic evidence qualifies (never TOOL_RESPONSE or SCREENSHOT alone).
_SUPPORTING_ONLY_TYPES = frozenset({EvidenceType.TOOL_RESPONSE, EvidenceType.SCREENSHOT})
_FORBIDDEN_METADATA_KEYS = frozenset(
    {"screenshot", "screenshot_base64", "image", "image_url", "raw_content", "binary"}
)


def compute_content_hash(
    task_description: str,
    app_context: str,
    verified_outcome: str,
    execution_summary: str,
) -> str:
    """Compute canonical SHA-256 hash used to prevent duplicate long-term memories."""
    payload = {
        "task_description": task_description.strip().lower(),
        "app_context": app_context.strip().lower(),
        "verified_outcome": verified_outcome.strip().lower(),
        "execution_summary": execution_summary.strip().lower(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sanitize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Strip disallowed binary/screenshot keys and redact any sensitive values."""
    filtered = {
        k: v
        for k, v in (metadata or {}).items()
        if str(k).lower() not in _FORBIDDEN_METADATA_KEYS
    }
    return redact_sensitive_data(filtered)


class MemoryWriter:
    """Strictly admits only authorized, evidence-verified successful experiences."""

    def __init__(self, store: MemoryStore, vector_index: VectorIndex) -> None:
        self.store = store
        self.vector_index = vector_index

    def validate_candidate(self, candidate: MemoryWriteCandidate) -> Tuple[bool, str, int]:
        """Return (is_eligible, reason, reliable_evidence_count)."""
        if not candidate.execution_succeeded:
            return False, "Execution did not succeed.", 0
        if not candidate.authorized:
            return False, "Action was not authorized by policy/approval.", 0
        if not candidate.task_description or not candidate.task_description.strip():
            return False, "Task description is empty.", 0
        if not candidate.verified_outcome or not candidate.verified_outcome.strip():
            return False, "Verified outcome is empty.", 0

        vr = candidate.verification_result
        if vr is None:
            return False, "Missing VerificationResult.", 0
        if vr.verification_status != VerificationStatus.VERIFIED_SUCCESS:
            return (
                False,
                f"Verification status '{vr.verification_status.value}' is not VERIFIED_SUCCESS.",
                0,
            )

        reliable_evidence = [
            ev
            for ev in (vr.evidence or [])
            if (
                ev.evidence_type not in _SUPPORTING_ONLY_TYPES
                and not ev.stale
                and ev.collection_error is None
                and ev.reliability >= 0.7
            )
        ]
        if not reliable_evidence:
            return False, "No reliable deterministic evidence attached to VerificationResult.", 0

        return True, "Eligible verified experience.", len(reliable_evidence)

    def write(self, candidate: MemoryWriteCandidate) -> MemoryWriteResult:
        """Validate, redact, deduplicate, embed, persist to SQLite, and index in FAISS."""
        eligible, reason, evidence_count = self.validate_candidate(candidate)
        if not eligible:
            return MemoryWriteResult(stored=False, reason=reason)

        safe_task = str(redact_sensitive_data(candidate.task_description.strip()))
        safe_app = str(redact_sensitive_data(candidate.app_context.strip()))
        safe_outcome = str(redact_sensitive_data(candidate.verified_outcome.strip()))
        safe_summary = str(redact_sensitive_data(candidate.execution_summary.strip()))
        safe_provenance = str(redact_sensitive_data(candidate.provenance.strip())) or "mira"
        safe_metadata = _sanitize_metadata(candidate.metadata)

        content_hash = compute_content_hash(safe_task, safe_app, safe_outcome, safe_summary)
        existing = self.store.get_by_content_hash(content_hash)
        if existing is not None:
            return MemoryWriteResult(
                stored=False,
                duplicate=True,
                reason="Duplicate verified memory already exists.",
                record=existing,
            )

        vector_id = self.store.next_vector_id()
        record = MemoryRecord(
            vector_id=vector_id,
            content_hash=content_hash,
            task_description=safe_task,
            task_category=candidate.task_category,
            app_context=safe_app,
            verified_outcome=safe_outcome,
            execution_summary=safe_summary,
            verification_status=VerificationStatus.VERIFIED_SUCCESS.value,
            evidence_count=evidence_count,
            provenance=safe_provenance,
            metadata=safe_metadata,
        )

        embedding = self.vector_index.embed(record.embedding_text())
        try:
            self.store.insert(record)
        except sqlite3.IntegrityError:
            dup = self.store.get_by_content_hash(content_hash)
            return MemoryWriteResult(
                stored=False,
                duplicate=True,
                reason="Duplicate verified memory already exists.",
                record=dup,
            )

        self.vector_index.add(vector_id, embedding)
        self.vector_index.save()
        return MemoryWriteResult(
            stored=True,
            reason="Verified experience stored in long-term memory.",
            record=record,
        )

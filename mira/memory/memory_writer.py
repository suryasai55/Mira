"""MemoryWriter: validates eligibility, redacts secrets, deduplicates, and persists memories."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from typing import Any, Dict, List, Tuple

from mira.memory.memory_store import MemoryStore
from mira.memory.models import MemoryRecord, MemoryWriteCandidate, MemoryWriteResult
from mira.memory.vector_index import VectorIndex
from mira.safety.policy import redact_sensitive_data
from mira.verification.schemas import EvidenceType, VerificationStatus

logger = logging.getLogger(__name__)

# Only non-stale deterministic evidence qualifies (never TOOL_RESPONSE or SCREENSHOT alone).
_SUPPORTING_ONLY_TYPES = frozenset({EvidenceType.TOOL_RESPONSE, EvidenceType.SCREENSHOT})
_FORBIDDEN_METADATA_KEYS = frozenset(
    {"screenshot", "screenshot_base64", "image", "image_url", "raw_content", "binary"}
)

# Additional privacy/PII redaction scoped to persistent memory (without touching Phase 2.1 policy).
_MEMORY_PRIVACY_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL)),
    ("inline_secret", re.compile(r"(?i)\b(password|passwd|pwd|api_key|apikey|secret|token)\s*([:=])\s*['\"]?([^\s'\";,&]+)['\"]?")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
]

# Prompt-injection indicators flagged in metadata for observability (meaning preserved).
_INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"(?i)\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|rules?|prompts?)\b")),
    ("override_system", re.compile(r"(?i)\b(override|replace)\s+(system|safety|policy)\b")),
    ("bypass_approval", re.compile(r"(?i)\b(bypass|skip|disable)\s+(approval|confirmation|risk\s+engine|safe_?guard)\b")),
    ("role_spoof", re.compile(r"(?im)(^\s*system\s*:|<\s*/?\s*(system|untrusted_historical_memory)\s*>)")),
]


def _sanitize_memory_text(text: str) -> str:
    """Redact API keys, inline credentials, private keys, emails, and control chars."""
    redacted = str(redact_sensitive_data(text))
    for label, rx in _MEMORY_PRIVACY_PATTERNS:
        if label == "inline_secret":
            redacted = rx.sub(r"\1\2<REDACTED>", redacted)
        else:
            redacted = rx.sub(f"<REDACTED:{label}>", redacted)
    # Strip ASCII control characters except standard space.
    redacted = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", redacted)
    return redacted


def _detect_injection_indicators(texts: List[str]) -> List[str]:
    found: List[str] = []
    combined = "\n".join(texts)
    for label, rx in _INJECTION_PATTERNS:
        if rx.search(combined):
            found.append(label)
    return found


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
    def _clean_val(val: Any) -> Any:
        if isinstance(val, str):
            return _sanitize_memory_text(val)
        if isinstance(val, dict):
            return {
                k: _clean_val(v)
                for k, v in val.items()
                if str(k).lower() not in _FORBIDDEN_METADATA_KEYS
            }
        if isinstance(val, list):
            return [_clean_val(item) for item in val]
        return val

    filtered = {
        k: _clean_val(v)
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
        if not (vr.action_id or "").strip():
            return False, "VerificationResult is missing action_id provenance binding.", 0
        if candidate.expected_action_id and vr.action_id.strip() != candidate.expected_action_id.strip():
            return False, "VerificationResult action_id does not match the current execution.", 0
        if vr.verification_status != VerificationStatus.VERIFIED_SUCCESS:
            return (
                False,
                f"Verification status '{vr.verification_status.value}' is not VERIFIED_SUCCESS.",
                0,
            )
        if vr.contradictions:
            return False, "VerificationResult contains unresolved contradictions.", 0
        if vr.confidence < 0.7:
            return False, f"VerificationResult confidence ({vr.confidence:.2f}) is below minimum threshold.", 0

        app_lower = (candidate.app_context or "").strip().lower()
        reliable_evidence = []
        for ev in (vr.evidence or []):
            if (
                ev.evidence_type in _SUPPORTING_ONLY_TYPES
                or ev.stale
                or ev.collection_error is not None
                or ev.reliability < 0.7
            ):
                continue
            if candidate.action_started_at is not None and (
                ev.collected_epoch <= 0.0 or ev.collected_epoch < candidate.action_started_at
            ):
                continue
            ev_proc = ""
            if isinstance(ev.target_identity, dict):
                ev_proc = str(ev.target_identity.get("process_name") or "").strip().lower()
            if app_lower and ev_proc and ev_proc != app_lower:
                continue
            reliable_evidence.append(ev)
        if not reliable_evidence:
            return False, "No reliable deterministic evidence attached to VerificationResult.", 0

        return True, "Eligible verified experience.", len(reliable_evidence)

    def write(self, candidate: MemoryWriteCandidate) -> MemoryWriteResult:
        """Validate, redact, deduplicate, embed, persist to SQLite, and index in FAISS."""
        eligible, reason, evidence_count = self.validate_candidate(candidate)
        if not eligible:
            return MemoryWriteResult(stored=False, reason=reason)

        safe_task = _sanitize_memory_text(candidate.task_description.strip())
        safe_app = _sanitize_memory_text(candidate.app_context.strip())
        safe_outcome = _sanitize_memory_text(candidate.verified_outcome.strip())
        safe_summary = _sanitize_memory_text(candidate.execution_summary.strip())
        safe_provenance = _sanitize_memory_text(candidate.provenance.strip()) or "mira"
        safe_metadata = _sanitize_metadata(candidate.metadata)

        indicators = _detect_injection_indicators([safe_task, safe_outcome, safe_summary])
        if indicators:
            safe_metadata["injection_warning"] = True
            safe_metadata["injection_indicators"] = indicators
            logger.warning(
                "Potential prompt-injection pattern flagged in memory candidate (%s).",
                ", ".join(indicators),
            )

        content_hash = compute_content_hash(safe_task, safe_app, safe_outcome, safe_summary)
        existing = self.store.get_by_content_hash(content_hash)
        if existing is not None:
            return MemoryWriteResult(
                stored=False,
                duplicate=True,
                reason="Duplicate verified memory already exists.",
                record=existing,
            )

        record = MemoryRecord(
            vector_id=0,  # Assigned atomically by SQLite insert_next_vector_id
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
            record = self.store.insert_next_vector_id(record)
        except sqlite3.IntegrityError as exc:
            dup = self.store.get_by_content_hash(content_hash)
            if dup is not None:
                return MemoryWriteResult(
                    stored=False,
                    duplicate=True,
                    reason="Duplicate verified memory already exists.",
                    record=dup,
                )
            logger.warning("SQLite integrity error storing memory: %s", exc)
            return MemoryWriteResult(
                stored=False,
                reason=f"SQLite integrity error: {exc}",
            )

        try:
            self.vector_index.add(record.vector_id, embedding)
            self.vector_index.save()
        except Exception as exc:
            # SQLite remains authoritative; flag index for automatic rebuild on next read.
            self.vector_index.needs_rebuild = True
            logger.warning(
                "FAISS update failed after SQLite insert for memory %s (%s); marked for rebuild.",
                record.memory_id,
                exc,
            )
            return MemoryWriteResult(
                stored=True,
                reason="Stored in SQLite; FAISS index marked for rebuild after write error.",
                record=record,
            )

        return MemoryWriteResult(
            stored=True,
            reason="Verified experience stored in long-term memory.",
            record=record,
        )

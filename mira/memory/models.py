"""Structured Pydantic models for MIRA Phase 2.3 contextual long-term memory."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

from mira.verification.schemas import VerificationResult


class MemoryCategory(str, Enum):
    """Long-term memory categories."""

    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    PREFERENCE = "preference"


class MemoryRecord(BaseModel):
    """Persistent, redacted memory record stored in SQLite and indexed in FAISS."""

    memory_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    vector_id: int
    content_hash: str
    task_description: str
    task_category: MemoryCategory = MemoryCategory.EPISODIC
    app_context: str = ""
    verified_outcome: str
    execution_summary: str = ""
    verification_status: str
    evidence_count: int = 0
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    provenance: str = "mira"
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def embedding_text(self) -> str:
        """Canonical redacted text embedded into FAISS for semantic retrieval."""
        parts = [
            f"Task: {self.task_description}",
            f"Category: {self.task_category.value}",
        ]
        if self.app_context:
            parts.append(f"App: {self.app_context}")
        parts.append(f"Outcome: {self.verified_outcome}")
        if self.execution_summary:
            parts.append(f"Summary: {self.execution_summary}")
        return "\n".join(parts)


class MemoryWriteCandidate(BaseModel):
    """Candidate experience evaluated by MemoryWriter before persistence."""

    task_description: str
    task_category: MemoryCategory = MemoryCategory.EPISODIC
    app_context: str = ""
    verified_outcome: str = ""
    execution_summary: str = ""
    execution_succeeded: bool = False
    authorized: bool = False
    verification_result: Optional[VerificationResult] = None
    expected_action_id: Optional[str] = None
    action_started_at: Optional[float] = None
    provenance: str = "mira"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MemoryWriteResult(BaseModel):
    """Outcome of attempting to persist a memory candidate."""

    stored: bool
    reason: str
    duplicate: bool = False
    record: Optional[MemoryRecord] = None


class RetrievedMemory(BaseModel):
    """Ranked memory item returned to the planning layer."""

    record: MemoryRecord
    similarity_score: float
    combined_score: float
    retrieval_reason: str = ""

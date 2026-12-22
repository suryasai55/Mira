"""MemoryManager: unified facade coordinating SQLite, FAISS, writer, and retriever."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from mira.memory.memory_retriever import MemoryRetriever
from mira.memory.memory_store import MemoryStore
from mira.memory.memory_writer import MemoryWriter, compute_content_hash
from mira.memory.models import (
    MemoryCategory,
    MemoryRecord,
    MemoryWriteCandidate,
    MemoryWriteResult,
    RetrievedMemory,
)
from mira.memory.vector_index import DEFAULT_EMBEDDING_MODEL, VectorIndex
from mira.safety.policy import redact_sensitive_data

logger = logging.getLogger(__name__)


class MemoryManager:
    """
    Main API for MIRA's persistent contextual long-term memory.

    Keeps long-term verified memory completely separate from UFO2's ephemeral
    session Memory/Blackboard.
    """

    def __init__(
        self,
        *,
        db_path: str | Path = "logs/mira_memory/memories.sqlite",
        index_path: str | Path = "logs/mira_memory/memories.faiss",
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        default_top_k: int = 3,
        min_similarity: float = 0.35,
    ) -> None:
        self.store = MemoryStore(db_path)
        self.vector_index = VectorIndex(
            index_path,
            embed_fn=embed_fn,
            model_name=model_name,
        )
        self.writer = MemoryWriter(self.store, self.vector_index)
        self.retriever = MemoryRetriever(
            self.store,
            self.vector_index,
            default_top_k=default_top_k,
            min_similarity=min_similarity,
            rebuild_callback=self.rebuild_index,
        )

    def store_verified_experience(
        self, candidate: MemoryWriteCandidate
    ) -> MemoryWriteResult:
        """Validate and persist an eligible verified experience."""
        return self.writer.write(candidate)

    def retrieve(
        self,
        query: str,
        *,
        app_context: str = "",
        task_category: Optional[MemoryCategory] = None,
        top_k: Optional[int] = None,
        min_similarity: Optional[float] = None,
    ) -> List[RetrievedMemory]:
        """Retrieve relevant verified memories for a new task."""
        return self.retriever.retrieve(
            query,
            app_context=app_context,
            task_category=task_category,
            top_k=top_k,
            min_similarity=min_similarity,
        )

    def update_memory(
        self,
        memory_id: str,
        *,
        verified_outcome: Optional[str] = None,
        execution_summary: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[MemoryRecord]:
        """Update and re-index an existing verified memory record."""
        existing = self.store.get_by_id(memory_id)
        if existing is None:
            return None
        new_outcome = (
            str(redact_sensitive_data(verified_outcome.strip()))
            if verified_outcome is not None
            else existing.verified_outcome
        )
        new_summary = (
            str(redact_sensitive_data(execution_summary.strip()))
            if execution_summary is not None
            else existing.execution_summary
        )
        new_meta = (
            redact_sensitive_data(metadata)
            if metadata is not None
            else existing.metadata
        )
        new_hash = compute_content_hash(
            existing.task_description, existing.app_context, new_outcome, new_summary
        )
        updated = existing.model_copy(
            update={
                "verified_outcome": new_outcome,
                "execution_summary": new_summary,
                "metadata": new_meta,
                "content_hash": new_hash,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        if not self.store.update(updated):
            return None
        emb = self.vector_index.embed(updated.embedding_text())
        self.vector_index.add(updated.vector_id, emb)
        self.vector_index.save()
        return updated

    def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory from both SQLite and FAISS."""
        vid = self.store.delete(memory_id)
        if vid is None:
            return False
        self.vector_index.remove(vid)
        self.vector_index.save()
        return True

    def rebuild_index(self) -> int:
        """Reconstruct the FAISS index deterministically from valid SQLite records."""
        records = self.store.list_valid()
        if not records:
            self.vector_index.reset()
            return 0
        first_vec = self.vector_index.embed(records[0].embedding_text())
        self.vector_index.reset(dimension=int(first_vec.shape[0]))
        self.vector_index.add(records[0].vector_id, first_vec)
        for rec in records[1:]:
            vec = self.vector_index.embed(rec.embedding_text())
            self.vector_index.add(rec.vector_id, vec)
        self.vector_index.save()
        logger.info("Rebuilt MIRA FAISS memory index from %d SQLite records.", len(records))
        return len(records)

    def check_consistency(self) -> Dict[str, Any]:
        """Report SQLite/FAISS alignment status."""
        db_count = self.store.count()
        idx_count = self.vector_index.count
        return {
            "sqlite_count": db_count,
            "faiss_count": idx_count,
            "needs_rebuild": self.vector_index.needs_rebuild,
            "consistent": (not self.vector_index.needs_rebuild) and (db_count == idx_count),
        }

    def format_for_planner(self, memories: List[RetrievedMemory]) -> List[str]:
        """Format retrieved verified memories as concise context strings for LLM prompts."""
        formatted: List[str] = []
        for idx, item in enumerate(memories, 1):
            rec = item.record
            parts = [
                f"[Verified Memory #{idx} | score={item.similarity_score:.2f} | app={rec.app_context or 'general'}]",
                f"Task: {rec.task_description}",
                f"Outcome: {rec.verified_outcome}",
            ]
            if rec.execution_summary:
                parts.append(f"Summary: {rec.execution_summary}")
            formatted.append(" | ".join(parts))
        return formatted

    def close(self) -> None:
        self.store.close()

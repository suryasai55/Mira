"""MemoryRetriever: semantic FAISS retrieval ranked with metadata relevance."""

from __future__ import annotations

import logging
from typing import Callable, List, Optional

from mira.memory.memory_store import MemoryStore
from mira.memory.models import MemoryCategory, RetrievedMemory
from mira.memory.vector_index import VectorIndex
from mira.safety.policy import redact_sensitive_data
from mira.verification.schemas import VerificationStatus

logger = logging.getLogger(__name__)


class MemoryRetriever:
    """Retrieves only relevant, verified long-term memories for planning context."""

    def __init__(
        self,
        store: MemoryStore,
        vector_index: VectorIndex,
        *,
        default_top_k: int = 3,
        min_similarity: float = 0.35,
        app_context_boost: float = 0.10,
        category_boost: float = 0.05,
        rebuild_callback: Optional[Callable[[], int]] = None,
    ) -> None:
        self.store = store
        self.vector_index = vector_index
        self.default_top_k = default_top_k
        self.min_similarity = min_similarity
        self.app_context_boost = app_context_boost
        self.category_boost = category_boost
        self._rebuild_callback = rebuild_callback

    def retrieve(
        self,
        query: str,
        *,
        app_context: str = "",
        task_category: Optional[MemoryCategory] = None,
        top_k: Optional[int] = None,
        min_similarity: Optional[float] = None,
    ) -> List[RetrievedMemory]:
        """Search FAISS semantically and return filtered, metadata-ranked verified memories."""
        clean_query = str(redact_sensitive_data((query or "").strip()))
        if not clean_query:
            return []

        k = int(top_k if top_k is not None else self.default_top_k)
        threshold = float(min_similarity if min_similarity is not None else self.min_similarity)
        if k <= 0:
            return []

        db_ids = self.store.list_vector_ids()
        if not db_ids:
            if self.vector_index.count > 0 and self._rebuild_callback:
                self._rebuild_callback()
            return []

        # Rebuild automatically on missing/corrupt index or exact ID-set drift (not just count).
        if (
            self.vector_index.needs_rebuild
            or self.vector_index.ids() != db_ids
        ) and self._rebuild_callback:
            self._rebuild_callback()

        if self.vector_index.count == 0:
            return []

        query_text = f"Task: {clean_query}"
        if app_context.strip():
            query_text += f"\nApp: {app_context.strip()}"

        try:
            query_vec = self.vector_index.embed(query_text)
            # Fetch extra candidates so metadata filtering/boosting doesn't starve top_k.
            raw_hits = self.vector_index.search(
                query_vec, top_k=min(max(k * 3, k), self.vector_index.count)
            )
        except Exception as exc:
            logger.warning("Memory retrieval failed safely: %s", exc)
            return []

        ranked: List[RetrievedMemory] = []
        app_lower = app_context.strip().lower()
        for vector_id, sim in raw_hits:
            if sim < threshold:
                continue
            record = self.store.get_by_vector_id(vector_id)
            if record is None:
                continue
            if record.verification_status != VerificationStatus.VERIFIED_SUCCESS.value:
                continue

            boost = 0.0
            reasons = [f"semantic={sim:.3f}"]
            if app_lower and record.app_context.strip().lower() == app_lower:
                boost += self.app_context_boost
                reasons.append(f"app_match(+{self.app_context_boost:.2f})")
            if task_category is not None and record.task_category == task_category:
                boost += self.category_boost
                reasons.append(f"category_match(+{self.category_boost:.2f})")

            ranked.append(
                RetrievedMemory(
                    record=record,
                    similarity_score=sim,
                    combined_score=sim + boost,
                    retrieval_reason=", ".join(reasons),
                )
            )

        ranked.sort(key=lambda item: item.combined_score, reverse=True)
        return ranked[:k]

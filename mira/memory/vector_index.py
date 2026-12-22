"""FAISS vector index with safe binary persistence (no pickle)."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import faiss
import numpy as np

logger = logging.getLogger(__name__)

# Reuse the exact model name already configured in config/ufo/system.yaml.
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class _LazySentenceTransformerEmbedder:
    """Lazy-loads sentence-transformers only when memory retrieval/writing actually runs."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name)

    def __call__(self, text: str) -> np.ndarray:
        self._ensure_loaded()
        vec = self._model.encode(text, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32).reshape(-1)


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32).reshape(1, -1)
    norm = np.linalg.norm(arr, axis=1, keepdims=True)
    if norm[0, 0] > 0:
        arr = arr / norm
    return arr


class VectorIndex:
    """
    Thread-safe FAISS IndexIDMap2(IndexFlatIP) wrapper for cosine similarity search.

    Persists strictly via faiss.write_index / faiss.read_index (zero pickle).
    """

    def __init__(
        self,
        index_path: str | Path,
        *,
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        dimension: Optional[int] = None,
    ) -> None:
        self.index_path = Path(index_path)
        self._embed_fn = embed_fn or _LazySentenceTransformerEmbedder(model_name)
        self._dimension: Optional[int] = dimension
        self._index: Optional[faiss.IndexIDMap2] = None
        self._lock = threading.Lock()
        self.needs_rebuild: bool = False
        self._load_or_init()

    def _new_index(self, dim: int) -> faiss.IndexIDMap2:
        base = faiss.IndexFlatIP(dim)
        return faiss.IndexIDMap2(base)

    def _load_or_init(self) -> None:
        if not self.index_path.exists():
            self.needs_rebuild = True
            if self._dimension is not None:
                self._index = self._new_index(self._dimension)
            return
        try:
            # Read bytes via Python so file handles are always closed on Windows,
            # even when FAISS rejects a corrupted index.
            raw_bytes = self.index_path.read_bytes()
            raw_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            loaded = faiss.deserialize_index(raw_arr)
            if not isinstance(loaded, faiss.IndexIDMap2):
                wrapped = faiss.IndexIDMap2(loaded)
                self._index = wrapped
            else:
                self._index = loaded
            self._dimension = int(self._index.d)
            self.needs_rebuild = False
        except Exception as exc:
            logger.warning(
                "Corrupted or unreadable FAISS index at %s (%s); marking for rebuild.",
                self.index_path,
                exc,
            )
            self._index = None
            self.needs_rebuild = True

    def embed(self, text: str) -> np.ndarray:
        """Compute normalized float32 embedding vector for text."""
        raw = self._embed_fn(text)
        arr = _normalize_vector(raw)
        return arr[0]

    @property
    def count(self) -> int:
        with self._lock:
            return int(self._index.ntotal) if self._index is not None else 0

    def ids(self) -> set[int]:
        """Return the set of explicit int64 vector IDs currently stored in FAISS."""
        with self._lock:
            if self._index is None or self._index.ntotal == 0:
                return set()
            arr = faiss.vector_to_array(self._index.id_map)
            return {int(v) for v in arr.tolist()}

    @property
    def dimension(self) -> Optional[int]:
        return self._dimension

    def add(self, vector_id: int, vector: np.ndarray) -> None:
        """Add or replace a normalized vector under an explicit int64 vector_id."""
        arr = _normalize_vector(vector)
        dim = int(arr.shape[1])
        with self._lock:
            if self._index is None:
                self._dimension = dim
                self._index = self._new_index(dim)
            elif dim != self._dimension:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self._dimension}, got {dim}."
                )
            ids = np.asarray([int(vector_id)], dtype=np.int64)
            # Remove previous vector with same id if present so updates stay clean.
            try:
                self._index.remove_ids(ids)
            except Exception:
                pass
            self._index.add_with_ids(arr, ids)

    def remove(self, vector_id: int) -> bool:
        """Remove vector_id from the FAISS index if present."""
        with self._lock:
            if self._index is None:
                return False
            ids = np.asarray([int(vector_id)], dtype=np.int64)
            removed = int(self._index.remove_ids(ids))
            return removed > 0

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[int, float]]:
        """Return up to top_k (vector_id, cosine_similarity) pairs sorted descending."""
        if top_k <= 0:
            return []
        arr = _normalize_vector(query_vector)
        with self._lock:
            if self._index is None or self._index.ntotal == 0:
                return []
            if int(arr.shape[1]) != self._dimension:
                raise ValueError(
                    f"Query dimension mismatch: expected {self._dimension}, got {arr.shape[1]}."
                )
            k = min(int(top_k), int(self._index.ntotal))
            scores, ids = self._index.search(arr, k)
        results: List[Tuple[int, float]] = []
        for vid, score in zip(ids[0].tolist(), scores[0].tolist()):
            if vid == -1:
                continue
            results.append((int(vid), float(score)))
        return results

    def reset(self, dimension: Optional[int] = None) -> None:
        """Clear the in-memory index (preparing for a clean rebuild)."""
        with self._lock:
            dim = dimension if dimension is not None else self._dimension
            self._dimension = dim
            self._index = self._new_index(dim) if dim is not None else None
            self.needs_rebuild = False

    def save(self) -> None:
        """Persist FAISS index safely to disk via faiss.serialize_index (no pickle)."""
        with self._lock:
            if self._index is None:
                return
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            data = faiss.serialize_index(self._index)
            tmp_path = self.index_path.with_suffix(self.index_path.suffix + ".tmp")
            tmp_path.write_bytes(data.tobytes())
            tmp_path.replace(self.index_path)
            self.needs_rebuild = False

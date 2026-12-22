"""SQLite persistent store for MIRA Phase 2.3 memory records and metadata."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import List, Optional

from mira.memory.models import MemoryCategory, MemoryRecord

logger = logging.getLogger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memories (
    memory_id TEXT PRIMARY KEY,
    vector_id INTEGER UNIQUE NOT NULL,
    content_hash TEXT UNIQUE NOT NULL,
    task_description TEXT NOT NULL,
    task_category TEXT NOT NULL,
    app_context TEXT NOT NULL,
    verified_outcome TEXT NOT NULL,
    execution_summary TEXT NOT NULL,
    verification_status TEXT NOT NULL,
    evidence_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    provenance TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);
"""


class MemoryStore:
    """Thread-safe SQLite store maintaining authoritative memory records and vector IDs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(_SCHEMA_SQL)
            self._conn.commit()

    def next_vector_id(self) -> int:
        """Allocate the next monotonic positive int64 vector ID."""
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(vector_id), 0) + 1 FROM memories").fetchone()
            return int(row[0]) if row else 1

    def insert(self, record: MemoryRecord) -> None:
        """Insert a validated MemoryRecord. Raises sqlite3.IntegrityError on duplicates."""
        with self._lock:
            self._insert_locked(record)

    def insert_next_vector_id(self, record: MemoryRecord) -> MemoryRecord:
        """Atomically allocate a unique monotonic vector_id and insert under self._lock."""
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(vector_id), 0) + 1 FROM memories").fetchone()
            vid = int(row[0]) if row else 1
            assigned = record.model_copy(update={"vector_id": vid})
            self._insert_locked(assigned)
            return assigned

    def _insert_locked(self, record: MemoryRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO memories (
                memory_id, vector_id, content_hash, task_description,
                task_category, app_context, verified_outcome, execution_summary,
                verification_status, evidence_count, created_at, updated_at,
                provenance, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.memory_id,
                int(record.vector_id),
                record.content_hash,
                record.task_description,
                record.task_category.value,
                record.app_context,
                record.verified_outcome,
                record.execution_summary,
                record.verification_status,
                int(record.evidence_count),
                record.created_at,
                record.updated_at,
                record.provenance,
                json.dumps(record.metadata, ensure_ascii=False),
            ),
        )
        self._conn.commit()

    def update(self, record: MemoryRecord) -> bool:
        """Update an existing MemoryRecord by memory_id."""
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE memories
                SET content_hash = ?,
                    task_description = ?,
                    task_category = ?,
                    app_context = ?,
                    verified_outcome = ?,
                    execution_summary = ?,
                    verification_status = ?,
                    evidence_count = ?,
                    updated_at = ?,
                    provenance = ?,
                    metadata_json = ?
                WHERE memory_id = ?
                """,
                (
                    record.content_hash,
                    record.task_description,
                    record.task_category.value,
                    record.app_context,
                    record.verified_outcome,
                    record.execution_summary,
                    record.verification_status,
                    int(record.evidence_count),
                    record.updated_at,
                    record.provenance,
                    json.dumps(record.metadata, ensure_ascii=False),
                    record.memory_id,
                ),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def delete(self, memory_id: str) -> Optional[int]:
        """Delete a record by memory_id and return its vector_id if deleted."""
        with self._lock:
            row = self._conn.execute(
                "SELECT vector_id FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            if row is None:
                return None
            vid = int(row["vector_id"])
            self._conn.execute("DELETE FROM memories WHERE memory_id = ?", (memory_id,))
            self._conn.commit()
            return vid

    def _row_to_record(self, row: sqlite3.Row) -> Optional[MemoryRecord]:
        try:
            metadata = json.loads(row["metadata_json"])
            if not isinstance(metadata, dict):
                metadata = {}
            return MemoryRecord(
                memory_id=row["memory_id"],
                vector_id=int(row["vector_id"]),
                content_hash=row["content_hash"],
                task_description=row["task_description"],
                task_category=MemoryCategory(row["task_category"]),
                app_context=row["app_context"],
                verified_outcome=row["verified_outcome"],
                execution_summary=row["execution_summary"],
                verification_status=row["verification_status"],
                evidence_count=int(row["evidence_count"]),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                provenance=row["provenance"],
                metadata=metadata,
            )
        except Exception as exc:
            logger.warning("Skipping invalid memory row %r: %s", dict(row).get("memory_id"), exc)
            return None

    def get_by_id(self, memory_id: str) -> Optional[MemoryRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        return self._row_to_record(row) if row else None

    def get_by_vector_id(self, vector_id: int) -> Optional[MemoryRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE vector_id = ?", (int(vector_id),)
            ).fetchone()
        return self._row_to_record(row) if row else None

    def get_by_content_hash(self, content_hash: str) -> Optional[MemoryRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE content_hash = ?", (content_hash,)
            ).fetchone()
        return self._row_to_record(row) if row else None

    def list_valid(self) -> List[MemoryRecord]:
        """Return all valid deserializable memory records ordered by vector_id."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM memories ORDER BY vector_id ASC").fetchall()
        records: List[MemoryRecord] = []
        for row in rows:
            rec = self._row_to_record(row)
            if rec is not None:
                records.append(rec)
        return records

    def list_vector_ids(self) -> set[int]:
        """Return the set of all vector_ids stored in SQLite."""
        with self._lock:
            rows = self._conn.execute("SELECT vector_id FROM memories").fetchall()
        return {int(r[0]) for r in rows}

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()
            return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()

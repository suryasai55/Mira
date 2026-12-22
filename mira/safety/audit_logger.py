"""Append-only, secret-redacted JSONL audit logger for MIRA policy decisions."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from mira.core.schemas import AuditEntry
from mira.safety.policy import redact_sensitive_data

logger = logging.getLogger(__name__)


class AuditLogger:
    """Records policy evaluations, approvals, blocks, and authorizations to JSONL."""

    def __init__(self, log_path: str | Path = "logs/mira_audit.jsonl") -> None:
        self.log_path = Path(log_path)
        self._entries: List[AuditEntry] = []

    def record(
        self,
        *,
        action_id: str,
        action_digest: str = "",
        agent_name: str = "",
        tool_name: str = "",
        risk_level: str = "",
        reasons: Optional[List[str]] = None,
        target_identity: Optional[Dict[str, Any]] = None,
        approval_decision: str = "NOT_REQUIRED",
        authorization_result: str = "",
        policy_outcome: str = "",
        arguments: Optional[Dict[str, Any]] = None,
    ) -> AuditEntry:
        """Create, redact, buffer, and append a structured audit entry."""
        entry = AuditEntry(
            action_id=action_id,
            action_digest=action_digest,
            agent_name=agent_name,
            tool_name=tool_name,
            risk_level=risk_level,
            reasons=redact_sensitive_data(list(reasons or [])),
            target_identity=redact_sensitive_data(dict(target_identity or {})),
            approval_decision=approval_decision,
            authorization_result=authorization_result,
            policy_outcome=policy_outcome,
            redacted_arguments=redact_sensitive_data(dict(arguments or {})),
        )
        self._entries.append(entry)
        self._append_to_file(entry)
        return entry

    def _append_to_file(self, entry: AuditEntry) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry.model_dump(), ensure_ascii=False) + "\n")
        except Exception as exc:
            logger.warning("Failed to write MIRA audit entry to %s: %s", self.log_path, exc)

    @property
    def entries(self) -> List[AuditEntry]:
        """Return in-memory entries recorded during this logger instance's lifetime."""
        return list(self._entries)

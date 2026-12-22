"""Core enums and Pydantic models for MIRA Phase 2.1 risk-aware execution."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    """Deterministic action risk classification levels."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class PolicyDecision(str, Enum):
    """Final execution policy decision enforced by application code."""

    ALLOW = "ALLOW"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"
    BLOCK = "BLOCK"


class TargetContext(BaseModel):
    """Identity and state of the target window, control, or resource."""

    process_name: str = ""
    window_title: str = ""
    control_id: str = ""
    control_name: str = ""
    control_type: str = ""
    target_kind: str = ""
    resource_path: str = ""
    resource_exists: Optional[bool] = None
    editor_is_empty: Optional[bool] = None
    is_ambiguous: bool = False
    has_external_side_effect: Optional[bool] = None
    is_reversible: Optional[bool] = None
    potential_data_loss: Optional[bool] = None
    involves_sensitive_info: bool = False
    extra: Dict[str, Any] = Field(default_factory=dict)

    def identity_dict(self) -> Dict[str, str]:
        """Return canonical identity fields bound into action authorization hashes."""
        return {
            "process_name": self.process_name.strip().lower(),
            "window_title": self.window_title.strip(),
            "control_id": str(self.control_id).strip(),
            "control_name": self.control_name.strip(),
            "control_type": self.control_type.strip().lower(),
            "target_kind": self.target_kind.strip().lower(),
            "resource_path": self.resource_path.strip().lower(),
        }


class ActionRequest(BaseModel):
    """Normalized representation of a proposed action for policy evaluation."""

    action_id: str
    agent_name: str = ""
    tool_name: str
    tool_type: str = "action"
    arguments: Dict[str, Any] = Field(default_factory=dict)
    target: TargetContext = Field(default_factory=TargetContext)
    llm_suggested_status: str = ""  # Informational only; never authoritative.


class RiskAssessment(BaseModel):
    """Output of deterministic risk classification and policy evaluation."""

    action_id: str
    action_digest: str
    risk_level: RiskLevel
    decision: PolicyDecision
    requires_approval: bool
    reasons: List[str] = Field(default_factory=list)
    signals: Dict[str, Any] = Field(default_factory=dict)
    target_summary: str = ""
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class AuthorizationToken(BaseModel):
    """Cryptographically signed, single-use authorization bound to one exact action."""

    token_id: str
    nonce: str
    action_digest: str
    risk_level: RiskLevel
    issued_at: float
    expires_at: float
    approved_by: str = "user"
    signature: str


class AuditEntry(BaseModel):
    """Structured, redacted audit log entry."""

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    action_id: str
    action_digest: str = ""
    agent_name: str = ""
    tool_name: str = ""
    risk_level: str = ""
    reasons: List[str] = Field(default_factory=list)
    target_identity: Dict[str, Any] = Field(default_factory=dict)
    approval_decision: str = "NOT_REQUIRED"
    authorization_result: str = ""
    policy_outcome: str = ""
    redacted_arguments: Dict[str, Any] = Field(default_factory=dict)

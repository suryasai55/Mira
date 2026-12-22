"""Structured Pydantic schemas for MIRA Phase 2.2 evidence-based verification."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class VerificationStatus(str, Enum):
    """Deterministic post-action outcome verification states."""

    VERIFIED_SUCCESS = "VERIFIED_SUCCESS"
    VERIFIED_FAILURE = "VERIFIED_FAILURE"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    VERIFICATION_UNAVAILABLE = "VERIFICATION_UNAVAILABLE"


class EvidenceType(str, Enum):
    """Categories of observable post-execution evidence."""

    WINDOW_STATE = "WINDOW_STATE"
    UIA_CONTROL_STATE = "UIA_CONTROL_STATE"
    TEXT_CONTENT = "TEXT_CONTENT"
    FILE_STATE = "FILE_STATE"
    PROCESS_STATE = "PROCESS_STATE"
    SCREENSHOT = "SCREENSHOT"
    TOOL_RESPONSE = "TOOL_RESPONSE"


class Evidence(BaseModel):
    """Single redacted evidence observation bound to a specific target and time."""

    evidence_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    evidence_type: EvidenceType
    source: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    collected_epoch: float = 0.0
    target_identity: Dict[str, Any] = Field(default_factory=dict)
    observed_value: Any = None
    reliability: float = Field(default=0.0, ge=0.0, le=1.0)
    collection_error: Optional[str] = None
    stale: bool = False


class ExpectedOutcome(BaseModel):
    """Explicit, non-invented expected post-action state to verify."""

    outcome_type: Literal[
        "window_present",
        "window_absent",
        "text_match",
        "file_exists",
        "file_modified",
        "control_state",
        "unknown",
    ] = "unknown"
    expected_process: str = ""
    expected_window_title: str = ""
    expected_window_handle: Optional[int] = None
    expected_control_name: str = ""
    expected_control_type: str = ""
    expected_text: Optional[str] = None
    expected_file_path: str = ""
    expected_content_substring: Optional[str] = None
    expected_sha256: Optional[str] = None
    previous_mtime_ns: Optional[int] = None
    previous_sha256: Optional[str] = None
    match_mode: Literal["exact", "contains"] = "exact"
    description: str = ""


class VerificationResult(BaseModel):
    """Structured result emitted by MIRA's deterministic Verifier."""

    action_id: str
    verification_status: VerificationStatus
    verification_method: str
    evidence: List[Evidence] = Field(default_factory=list)
    expected_outcome: str = ""
    observed_outcome: str = ""
    explanation: str = ""
    contradictions: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

"""Structured Pydantic models for MIRA Phase 2.4 Bounded Recovery Engine."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

from mira.core.schemas import TargetContext
from mira.verification.schemas import VerificationResult

HARD_MAX_RECOVERY_ATTEMPTS = 2


class FailureCategory(str, Enum):
    """Deterministic failure categories supported by MIRA's FailureClassifier."""

    STALE_CONTROL = "STALE_CONTROL"
    FOCUS_LOST = "FOCUS_LOST"
    INPUT_MISMATCH = "INPUT_MISMATCH"
    TOOL_ERROR = "TOOL_ERROR"
    PROCESS_NOT_FOUND = "PROCESS_NOT_FOUND"
    WINDOW_NOT_FOUND = "WINDOW_NOT_FOUND"
    VERIFICATION_FAILURE = "VERIFICATION_FAILURE"
    POLICY_BLOCKED = "POLICY_BLOCKED"
    UNCERTAIN_STATE = "UNCERTAIN_STATE"


NON_RECOVERABLE_CATEGORIES = frozenset(
    {
        FailureCategory.POLICY_BLOCKED,
        FailureCategory.UNCERTAIN_STATE,
    }
)


class RecoveryDecision(str, Enum):
    """Outcome decision recorded by RecoveryManager."""

    RECOVER = "RECOVER"
    STOP_NOT_NEEDED = "STOP_NOT_NEEDED"
    STOP_DISABLED = "STOP_DISABLED"
    STOP_ATTEMPT_LIMIT = "STOP_ATTEMPT_LIMIT"
    STOP_NON_RECOVERABLE = "STOP_NON_RECOVERABLE"
    STOP_UNCERTAIN_STATE = "STOP_UNCERTAIN_STATE"
    STOP_NO_STRATEGY = "STOP_NO_STRATEGY"
    STOP_POLICY_DENIED = "STOP_POLICY_DENIED"
    STOP_TIMEOUT = "STOP_TIMEOUT"


class RecoveryConfig(BaseModel):
    """Validated bounded-recovery configuration rejecting unsafe settings."""

    max_attempts: int = Field(default=2, ge=0, le=HARD_MAX_RECOVERY_ATTEMPTS)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    allowed_categories: List[FailureCategory] = Field(
        default_factory=lambda: [
            FailureCategory.STALE_CONTROL,
            FailureCategory.FOCUS_LOST,
            FailureCategory.INPUT_MISMATCH,
            FailureCategory.TOOL_ERROR,
            FailureCategory.PROCESS_NOT_FOUND,
            FailureCategory.WINDOW_NOT_FOUND,
        ]
    )
    strategy_retry_limits: Dict[str, int] = Field(
        default_factory=lambda: {
            "refresh_uia_controls": 2,
            "revalidate_and_focus_window": 1,
            "inspect_ui_state_no_retype": 1,
            "retry_safe_idempotent_action": 1,
            "verify_process_exit_state": 1,
            "refresh_desktop_windows": 1,
        }
    )

    @field_validator("allowed_categories")
    @classmethod
    def _forbid_non_recoverable(cls, cats: List[FailureCategory]) -> List[FailureCategory]:
        forbidden = [c.value for c in cats if c in NON_RECOVERABLE_CATEGORIES]
        if forbidden:
            raise ValueError(
                f"Unsafe recovery config: cannot allow non-recoverable categories {forbidden}."
            )
        return cats

    @field_validator("strategy_retry_limits")
    @classmethod
    def _cap_strategy_limits(cls, limits: Dict[str, int]) -> Dict[str, int]:
        for name, val in limits.items():
            if val < 0 or val > HARD_MAX_RECOVERY_ATTEMPTS:
                raise ValueError(
                    f"Unsafe recovery limit for strategy '{name}': {val} "
                    f"(must be between 0 and {HARD_MAX_RECOVERY_ATTEMPTS})."
                )
        return limits


class RecoveryStrategySpec(BaseModel):
    """Declarative specification for a narrowly scoped recovery strategy."""

    category: FailureCategory
    strategy_name: str
    description: str
    idempotent_only: bool = True
    max_attempts: int = Field(default=1, ge=1, le=HARD_MAX_RECOVERY_ATTEMPTS)
    proposed_tool_name: str
    requires_fresh_verification: bool = True


class RecoveryPlan(BaseModel):
    """Concrete, deterministic recovery action proposed by the registry."""

    original_action_id: str
    attempt_number: int
    failure_category: FailureCategory
    strategy_name: str
    proposed_tool_name: str
    proposed_arguments: Dict[str, Any] = Field(default_factory=dict)
    target: TargetContext = Field(default_factory=TargetContext)
    rationale: str = ""
    is_idempotent: bool = True
    requires_fresh_verification: bool = True


class RecoveryAttemptRecord(BaseModel):
    """Observable audit record for a single recovery attempt."""

    attempt_number: int
    original_action_id: str
    failure_category: FailureCategory
    strategy_name: str = ""
    recovery_action_id: str = ""
    proposed_tool_name: str = ""
    risk_level: str = ""
    policy_decision: str = ""
    authorized: bool = False
    executed: bool = False
    verification_status: str = ""
    decision: RecoveryDecision
    reason: str = ""
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class RecoveryResult(BaseModel):
    """Final structured result returned by RecoveryManager."""

    recovered: bool
    decision: RecoveryDecision
    failure_category: Optional[FailureCategory] = None
    attempts_used: int = 0
    max_attempts: int = HARD_MAX_RECOVERY_ATTEMPTS
    reason: str = ""
    original_verification: Optional[VerificationResult] = None
    final_verification: Optional[VerificationResult] = None
    attempts: List[RecoveryAttemptRecord] = Field(default_factory=list)
    memory_eligible: bool = False

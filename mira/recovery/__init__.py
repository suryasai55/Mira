"""MIRA Phase 2.4 Bounded Recovery Engine."""

from mira.recovery.failure_classifier import FailureClassifier
from mira.recovery.models import (
    HARD_MAX_RECOVERY_ATTEMPTS,
    NON_RECOVERABLE_CATEGORIES,
    FailureCategory,
    RecoveryAttemptRecord,
    RecoveryConfig,
    RecoveryDecision,
    RecoveryPlan,
    RecoveryResult,
    RecoveryStrategySpec,
)
from mira.recovery.recovery_manager import RecoveryManager
from mira.recovery.recovery_policy import RecoveryPolicy
from mira.recovery.strategy_registry import (
    SAFE_IDEMPOTENT_TOOLS,
    RecoveryStrategyRegistry,
)
from mira.recovery.ufo_executor import (
    REGISTERED_RECOVERY_TOOLS,
    RecoveryExecutionError,
    UFORecoveryExecutor,
)

__all__ = [
    "HARD_MAX_RECOVERY_ATTEMPTS",
    "NON_RECOVERABLE_CATEGORIES",
    "REGISTERED_RECOVERY_TOOLS",
    "SAFE_IDEMPOTENT_TOOLS",
    "FailureCategory",
    "FailureClassifier",
    "RecoveryAttemptRecord",
    "RecoveryConfig",
    "RecoveryDecision",
    "RecoveryExecutionError",
    "RecoveryManager",
    "RecoveryPlan",
    "RecoveryPolicy",
    "RecoveryResult",
    "RecoveryStrategyRegistry",
    "RecoveryStrategySpec",
    "UFORecoveryExecutor",
]

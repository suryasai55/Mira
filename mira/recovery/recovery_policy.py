"""Deterministic RecoveryPolicy enforcing strict safety bounds for Phase 2.4."""

from __future__ import annotations

from typing import Tuple

from mira.core.schemas import ActionRequest
from mira.recovery.models import (
    HARD_MAX_RECOVERY_ATTEMPTS,
    NON_RECOVERABLE_CATEGORIES,
    FailureCategory,
    RecoveryConfig,
    RecoveryDecision,
)
from mira.recovery.strategy_registry import SAFE_IDEMPOTENT_TOOLS


class RecoveryPolicy:
    """Enforces attempt caps, non-recursion, timeouts, and category/idempotency rules."""

    def __init__(self, config: RecoveryConfig | None = None) -> None:
        self.config = config or RecoveryConfig()

    @property
    def max_attempts(self) -> int:
        return min(int(self.config.max_attempts), HARD_MAX_RECOVERY_ATTEMPTS)

    def evaluate(
        self,
        *,
        request: ActionRequest,
        category: FailureCategory,
        attempts_used: int,
        elapsed_seconds: float,
        is_recovery_action: bool = False,
        strategy_name: str = "",
        strategy_attempts_used: int = 0,
    ) -> Tuple[bool, RecoveryDecision, str]:
        """Return (permitted, decision, reason)."""
        if is_recovery_action:
            return (
                False,
                RecoveryDecision.STOP_NON_RECOVERABLE,
                "Recursive recovery is forbidden.",
            )

        if category == FailureCategory.POLICY_BLOCKED:
            return (
                False,
                RecoveryDecision.STOP_POLICY_DENIED,
                "POLICY_BLOCKED actions may never be retried or recovered automatically.",
            )

        if category == FailureCategory.UNCERTAIN_STATE:
            return (
                False,
                RecoveryDecision.STOP_UNCERTAIN_STATE,
                "Application state is uncertain; stopping recovery safely.",
            )

        if category in NON_RECOVERABLE_CATEGORIES:
            return (
                False,
                RecoveryDecision.STOP_NON_RECOVERABLE,
                f"Category '{category.value}' is non-recoverable.",
            )

        if category not in self.config.allowed_categories:
            return (
                False,
                RecoveryDecision.STOP_NON_RECOVERABLE,
                f"Category '{category.value}' is disabled in recovery config.",
            )

        if elapsed_seconds >= self.config.timeout_seconds:
            return (
                False,
                RecoveryDecision.STOP_TIMEOUT,
                f"Recovery timeout exceeded ({elapsed_seconds:.2f}s >= {self.config.timeout_seconds:.2f}s).",
            )

        if attempts_used >= self.max_attempts:
            return (
                False,
                RecoveryDecision.STOP_ATTEMPT_LIMIT,
                f"Maximum recovery attempts reached ({attempts_used}/{self.max_attempts}).",
            )

        if strategy_name:
            strat_limit = min(
                int(self.config.strategy_retry_limits.get(strategy_name, 1)),
                self.max_attempts,
            )
            if strategy_attempts_used >= strat_limit:
                return (
                    False,
                    RecoveryDecision.STOP_ATTEMPT_LIMIT,
                    f"Strategy '{strategy_name}' reached its retry limit ({strategy_attempts_used}/{strat_limit}).",
                )

        if category == FailureCategory.TOOL_ERROR:
            orig_tool = (request.tool_name or "").strip().lower()
            if orig_tool not in SAFE_IDEMPOTENT_TOOLS:
                return (
                    False,
                    RecoveryDecision.STOP_NON_RECOVERABLE,
                    f"Tool '{orig_tool}' is not in the safe idempotent retry allow-list.",
                )

        return True, RecoveryDecision.RECOVER, "Recovery attempt permitted by policy."

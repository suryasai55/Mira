"""Narrowly scoped deterministic RecoveryStrategyRegistry for MIRA Phase 2.4."""

from __future__ import annotations

from typing import Dict, Optional

from mira.core.schemas import ActionRequest
from mira.recovery.models import (
    FailureCategory,
    RecoveryPlan,
    RecoveryStrategySpec,
)

# Only explicitly safe, idempotent tools may be retried on TOOL_ERROR.
SAFE_IDEMPOTENT_TOOLS = frozenset(
    {
        "get_desktop_app_info",
        "get_app_window_controls_info",
        "get_app_window_controls_target_info",
        "capture_desktop_screenshot",
        "capture_window_screenshot",
        "get_ui_tree",
        "texts",
        "summary",
        "list_tools",
        "select_application_window",
    }
)


class RecoveryStrategyRegistry:
    """Maps supported FailureCategories to fixed, auditable recovery strategies."""

    def __init__(self) -> None:
        self._strategies: Dict[FailureCategory, RecoveryStrategySpec] = {
            FailureCategory.STALE_CONTROL: RecoveryStrategySpec(
                category=FailureCategory.STALE_CONTROL,
                strategy_name="refresh_uia_controls",
                description="Refresh UIA controls to re-identify the target safely.",
                idempotent_only=True,
                max_attempts=2,
                proposed_tool_name="get_app_window_controls_info",
            ),
            FailureCategory.FOCUS_LOST: RecoveryStrategySpec(
                category=FailureCategory.FOCUS_LOST,
                strategy_name="revalidate_and_focus_window",
                description="Revalidate target window identity and restore focus.",
                idempotent_only=True,
                max_attempts=1,
                proposed_tool_name="select_application_window",
            ),
            FailureCategory.INPUT_MISMATCH: RecoveryStrategySpec(
                category=FailureCategory.INPUT_MISMATCH,
                strategy_name="inspect_ui_state_no_retype",
                description="Inspect resulting UI state without repeating text entry.",
                idempotent_only=True,
                max_attempts=1,
                proposed_tool_name="get_app_window_controls_info",
            ),
            FailureCategory.TOOL_ERROR: RecoveryStrategySpec(
                category=FailureCategory.TOOL_ERROR,
                strategy_name="retry_safe_idempotent_action",
                description="Retry only if the failed tool is safe and idempotent.",
                idempotent_only=True,
                max_attempts=1,
                proposed_tool_name="<same_if_idempotent>",
            ),
            FailureCategory.PROCESS_NOT_FOUND: RecoveryStrategySpec(
                category=FailureCategory.PROCESS_NOT_FOUND,
                strategy_name="verify_process_exit_state",
                description="Verify running application state before considering any relaunch.",
                idempotent_only=True,
                max_attempts=1,
                proposed_tool_name="get_desktop_app_info",
            ),
            FailureCategory.WINDOW_NOT_FOUND: RecoveryStrategySpec(
                category=FailureCategory.WINDOW_NOT_FOUND,
                strategy_name="refresh_desktop_windows",
                description="Refresh desktop window list to confirm current window identity.",
                idempotent_only=True,
                max_attempts=1,
                proposed_tool_name="get_desktop_app_info",
            ),
        }

    def get_strategy(self, category: FailureCategory) -> Optional[RecoveryStrategySpec]:
        return self._strategies.get(category)

    def build_plan(
        self,
        *,
        original_request: ActionRequest,
        category: FailureCategory,
        attempt_number: int,
    ) -> Optional[RecoveryPlan]:
        spec = self.get_strategy(category)
        if spec is None:
            return None

        tool_name = spec.proposed_tool_name
        args: Dict[str, object] = {}

        if category == FailureCategory.TOOL_ERROR:
            orig_tool = (original_request.tool_name or "").strip().lower()
            if orig_tool not in SAFE_IDEMPOTENT_TOOLS:
                return None
            tool_name = original_request.tool_name
            args = dict(original_request.arguments or {})
        elif category == FailureCategory.FOCUS_LOST:
            if not (original_request.target.window_title or original_request.target.process_name):
                return None
            if original_request.target.control_id:
                args["id"] = original_request.target.control_id
            if original_request.target.window_title:
                args["name"] = original_request.target.window_title
        elif category == FailureCategory.STALE_CONTROL:
            args = {"refresh": True}
        elif category == FailureCategory.INPUT_MISMATCH:
            args = {"inspect_only": True, "reason": "input_mismatch_no_retype"}
        elif category in (FailureCategory.PROCESS_NOT_FOUND, FailureCategory.WINDOW_NOT_FOUND):
            args = {"inspect_only": True}

        return RecoveryPlan(
            original_action_id=original_request.action_id,
            attempt_number=attempt_number,
            failure_category=category,
            strategy_name=spec.strategy_name,
            proposed_tool_name=tool_name,
            proposed_arguments=args,
            target=original_request.target.model_copy(deep=True),
            rationale=spec.description,
            is_idempotent=True,
            requires_fresh_verification=spec.requires_fresh_verification,
        )

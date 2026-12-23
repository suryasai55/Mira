"""Narrowly scoped UFO2 recovery executor adapter for MIRA Phase 2.4.1."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional

from aip.messages import Command, Result, ResultStatus
from mira.core.schemas import ActionRequest, AuthorizationToken, TargetContext
from mira.recovery.strategy_registry import SAFE_IDEMPOTENT_TOOLS
from mira.verification.evidence_collector import (
    _default_process_provider,
    _default_window_provider,
    matches_window_identity,
)

logger = logging.getLogger(__name__)

# Only explicitly registered, safe, idempotent recovery tools may be executed.
# No shell, PowerShell, Python eval, file mutation, or arbitrary UI typing tools.
REGISTERED_RECOVERY_TOOLS = frozenset(
    {
        "get_app_window_controls_info",
        "get_desktop_app_info",
        "select_application_window",
    }
) | SAFE_IDEMPOTENT_TOOLS


class RecoveryExecutionError(RuntimeError):
    """Raised when a recovery action fails target or registration validation."""


class UFORecoveryExecutor:
    """
    Connects approved MIRA recovery strategies to UFO2's existing CommandDispatcher.

    Reuses:
    - UFO2 BasicCommandDispatcher / LocalCommandDispatcher (never duplicates ActionExecutor)
    - Phase 2.2 matches_window_identity() and window/process providers
    """

    def __init__(
        self,
        command_dispatcher: Any,
        *,
        window_provider: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        process_provider: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        require_target_validation: bool = True,
        expected_handle: Optional[int] = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.command_dispatcher = command_dispatcher
        self._window_provider = window_provider or _default_window_provider
        self._process_provider = process_provider or _default_process_provider
        self.require_target_validation = require_target_validation
        self.expected_handle = expected_handle
        self.timeout_seconds = float(timeout_seconds)

    def _validate_registered_tool(self, tool_name: str) -> None:
        normalized = (tool_name or "").strip().lower()
        if normalized not in REGISTERED_RECOVERY_TOOLS:
            raise RecoveryExecutionError(
                f"Recovery tool '{tool_name}' is not an explicitly registered safe recovery strategy."
            )

    def _validate_target_identity(self, target: TargetContext) -> Dict[str, Any]:
        """Validate HWND/process/title uniqueness before dispatching window-scoped recovery."""
        if target.is_ambiguous:
            raise RecoveryExecutionError("Recovery target is marked ambiguous; refusing execution.")

        expected_proc = (target.process_name or "").strip()
        expected_title = (target.window_title or "").strip()
        if not self.require_target_validation or (
            not expected_proc and not expected_title and self.expected_handle is None
        ):
            return {"validated": False, "matches": 0}

        windows = self._window_provider()
        procs = self._process_provider()
        proc_name_by_pid = {
            int(p["pid"]): str(p.get("name") or "")
            for p in procs
            if p.get("pid") is not None
        }

        matched = [
            w
            for w in windows
            if matches_window_identity(
                w,
                expected_handle=self.expected_handle,
                expected_title=expected_title,
                expected_process=expected_proc,
                proc_name_by_pid=proc_name_by_pid,
            )
        ]
        if len(matched) == 0:
            raise RecoveryExecutionError(
                f"Recovery target window not found (process={expected_proc!r}, "
                f"title={expected_title!r}, hwnd={self.expected_handle!r})."
            )
        if len(matched) > 1:
            raise RecoveryExecutionError(
                f"Recovery target window is ambiguous ({len(matched)} matches for "
                f"process={expected_proc!r}, title={expected_title!r})."
            )
        win = matched[0]
        return {
            "validated": True,
            "matches": 1,
            "handle": win.get("handle"),
            "process_id": win.get("process_id"),
            "title": win.get("title", ""),
        }

    async def execute_async(
        self,
        request: ActionRequest,
        token: AuthorizationToken,
    ) -> Result:
        """Validate tool registration & target identity, then dispatch via UFO2 CommandDispatcher."""
        if token is None:
            raise RecoveryExecutionError("Missing AuthorizationToken for recovery execution.")
        self._validate_registered_tool(request.tool_name)

        tool_lower = request.tool_name.strip().lower()
        target_info: Dict[str, Any] = {"validated": False}
        # Only require pre-existing window match for window-scoped tools (not desktop listing).
        if tool_lower != "get_desktop_app_info":
            target_info = self._validate_target_identity(request.target)

        if self.command_dispatcher is None:
            raise RecoveryExecutionError("No UFO2 command_dispatcher available for recovery.")

        command = Command(
            tool_name=request.tool_name,
            parameters=dict(request.arguments or {}),
            tool_type="action",
            call_id=request.action_id,
        )
        started = time.time()
        results = await self.command_dispatcher.execute_commands(
            [command],
            timeout=self.timeout_seconds,
        )
        elapsed = time.time() - started

        if not results:
            return Result(
                status=ResultStatus.FAILURE,
                error="CommandDispatcher returned no result for recovery action.",
                result={"target_validation": target_info, "elapsed_seconds": elapsed},
                call_id=request.action_id,
            )

        res = results[0]
        # Attach safe target validation metadata without overwriting underlying payload.
        if res.status == ResultStatus.SUCCESS:
            logger.info(
                "UFORecoveryExecutor completed '%s' (hwnd=%s, %.3fs).",
                request.tool_name,
                target_info.get("handle"),
                elapsed,
            )
        return res

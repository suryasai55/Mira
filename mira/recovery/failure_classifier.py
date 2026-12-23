"""Deterministic FailureClassifier for MIRA Phase 2.4."""

from __future__ import annotations

from typing import Any, Optional, Tuple

from mira.core.schemas import ActionRequest
from mira.recovery.models import FailureCategory
from mira.verification.schemas import EvidenceType, VerificationResult, VerificationStatus

_POLICY_KEYWORDS = (
    "policy blocked",
    "policyviolation",
    "blocked by security policy",
    "not in allow-list",
    "permissionerror",
    "unauthorized",
)
_STALE_CONTROL_KEYWORDS = (
    "stale",
    "element not available",
    "invalid handle",
    "control not found",
    "com_error",
    "-2147220991",
    "lookup",
    "unable to access target uia control",
)
_FOCUS_LOST_KEYWORDS = (
    "focus lost",
    "not focused",
    "not in foreground",
    "window inactive",
    "lost focus",
)
_PROCESS_ABSENT_KEYWORDS = (
    "process not found",
    "nosuchprocess",
    "process exited",
    "process absent",
)


def _extract_error_text(execution_result: Any, error_text: str) -> str:
    parts = [error_text or ""]
    if execution_result is not None:
        err = getattr(execution_result, "error", None)
        if err:
            parts.append(str(err))
        res = getattr(execution_result, "result", None)
        if isinstance(res, str):
            parts.append(res)
    return " ".join(p for p in parts if p).strip().lower()


class FailureClassifier:
    """
    Classify failed or partially verified actions using only observed evidence.

    Never invents a specific cause when evidence is unavailable or ambiguous.
    """

    def classify(
        self,
        *,
        request: ActionRequest,
        verification_result: Optional[VerificationResult],
        execution_result: Any = None,
        error_text: str = "",
    ) -> Tuple[FailureCategory, str]:
        combined_err = _extract_error_text(execution_result, error_text)
        exec_status = str(getattr(execution_result, "status", "")).lower() if execution_result is not None else ""

        # 1. Policy blocks unconditionally dominate classification.
        if any(kw in combined_err for kw in _POLICY_KEYWORDS):
            return FailureCategory.POLICY_BLOCKED, "Execution was blocked by policy or security allow-list."
        if "skipped" in exec_status and "declined" in combined_err:
            return FailureCategory.POLICY_BLOCKED, "User declined confirmation for the action."

        # 2. Missing or unavailable verification -> UNCERTAIN_STATE (never guess).
        if verification_result is None:
            if any(kw in combined_err for kw in _STALE_CONTROL_KEYWORDS):
                return FailureCategory.STALE_CONTROL, "Error indicates stale/unavailable UIA control without verification."
            if any(kw in combined_err for kw in _FOCUS_LOST_KEYWORDS):
                return FailureCategory.FOCUS_LOST, "Error indicates window focus loss without verification."
            return (
                FailureCategory.UNCERTAIN_STATE,
                "No VerificationResult available; state cannot be safely assumed.",
            )

        status = verification_result.verification_status
        expl_text = " ".join(
            [
                verification_result.explanation or "",
                verification_result.observed_outcome or "",
                " ".join(verification_result.contradictions or []),
                combined_err,
            ]
        ).lower()

        if status == VerificationStatus.VERIFICATION_UNAVAILABLE:
            if any(kw in expl_text for kw in _STALE_CONTROL_KEYWORDS):
                return FailureCategory.STALE_CONTROL, "UIA control could not be accessed (likely stale control)."
            return (
                FailureCategory.UNCERTAIN_STATE,
                "Verification evidence unavailable; refusing to guess failure cause.",
            )

        # 3. Inspect collected evidence deterministically.
        evidence_errors = " ".join(
            (ev.collection_error or "").lower() for ev in (verification_result.evidence or [])
        )
        all_text = f"{expl_text} {evidence_errors}"

        if any(kw in all_text for kw in _STALE_CONTROL_KEYWORDS):
            return FailureCategory.STALE_CONTROL, "Evidence/error reports stale or inaccessible UIA control."

        if any(kw in all_text for kw in _FOCUS_LOST_KEYWORDS):
            return FailureCategory.FOCUS_LOST, "Evidence/error indicates target window lost focus."

        if verification_result.verification_method == "uia_text_readback" and (
            "mismatch" in expl_text or "does not match" in expl_text
        ):
            return FailureCategory.INPUT_MISMATCH, "UIA readback text did not match expected input."

        # Check process/window deterministic state evidence.
        win_found: Optional[bool] = None
        proc_found: Optional[bool] = None
        for ev in verification_result.evidence or []:
            if ev.stale or ev.collection_error is not None or not isinstance(ev.observed_value, dict):
                continue
            if ev.evidence_type == EvidenceType.WINDOW_STATE and "found" in ev.observed_value:
                win_found = bool(ev.observed_value["found"])
            elif ev.evidence_type == EvidenceType.PROCESS_STATE and "present" in ev.observed_value:
                proc_found = bool(ev.observed_value["present"])

        if proc_found is False or any(kw in all_text for kw in _PROCESS_ABSENT_KEYWORDS):
            return FailureCategory.PROCESS_NOT_FOUND, "Target process is not present."

        if win_found is False:
            return FailureCategory.WINDOW_NOT_FOUND, "Target window was not found."

        # 4. Partial outcome is uncertain unless narrowed above.
        if status == VerificationStatus.PARTIALLY_VERIFIED:
            return (
                FailureCategory.UNCERTAIN_STATE,
                "Action outcome is only partially verified; state is uncertain for blind retry.",
            )

        # 5. Tool execution error.
        if "failure" in exec_status or "error" in exec_status or combined_err:
            return FailureCategory.TOOL_ERROR, "Tool execution returned an error status."

        # 6. Generic deterministic verification failure.
        if status == VerificationStatus.VERIFIED_FAILURE:
            return FailureCategory.VERIFICATION_FAILURE, "Verification failed without a narrower known cause."

        return FailureCategory.UNCERTAIN_STATE, "Insufficient evidence to classify failure safely."

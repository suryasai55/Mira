"""Deterministic Evidence-Based Outcome Verifier for MIRA Phase 2.2."""

from __future__ import annotations

import re
import shlex
from typing import Any, List, Optional

from mira.core.schemas import ActionRequest, TargetContext
from mira.safety.policy import redact_sensitive_data
from mira.verification.evidence_collector import EvidenceCollector
from mira.verification.schemas import (
    Evidence,
    EvidenceType,
    ExpectedOutcome,
    VerificationResult,
    VerificationStatus,
)

_ALLOW_LISTED_LAUNCH = frozenset(
    {
        "notepad",
        "notepad.exe",
        "calc",
        "calc.exe",
        "mspaint",
        "mspaint.exe",
        "wordpad",
        "wordpad.exe",
    }
)
_KEY_CHORD_PATTERN = re.compile(r"(\{[^}]+\}|\^.)")


def derive_expected_outcome(
    request: ActionRequest,
    target: Optional[TargetContext] = None,
) -> ExpectedOutcome:
    """
    Derive an ExpectedOutcome only when unambiguously implied by the action.

    Never invents speculative expectations for arbitrary actions or key chords.
    """
    tgt = target or request.target
    tool = request.tool_name.strip().lower()
    args = request.arguments or {}

    if tool == "run_shell":
        cmd = str(args.get("bash_command") or args.get("command") or "").strip()
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = []
        if len(tokens) == 1:
            exe = tokens[0].strip().lower()
            if exe in _ALLOW_LISTED_LAUNCH:
                proc = exe if exe.endswith(".exe") else f"{exe}.exe"
                return ExpectedOutcome(
                    outcome_type="window_present",
                    expected_process=proc,
                    description=f"Application window/process '{proc}' exists after launch.",
                )

    if tool == "select_application_window":
        if tgt.window_title or tgt.process_name:
            return ExpectedOutcome(
                outcome_type="window_present",
                expected_process=tgt.process_name,
                expected_window_title=tgt.window_title,
                description=f"Selected application window '{tgt.window_title or tgt.process_name}' is present.",
            )

    if tool in ("keyboard_input", "set_edit_text", "type_keys"):
        raw = args.get("text") if tool == "set_edit_text" else args.get("keys")
        if isinstance(raw, str) and raw != "":
            # Do not invent exact text expectations for shortcut chords like {VK_CONTROL}c or {TAB 2}.
            if tool == "keyboard_input" and _KEY_CHORD_PATTERN.search(raw):
                return ExpectedOutcome(
                    outcome_type="unknown",
                    description="Key chord/special sequence has no deterministic plain-text expectation.",
                )
            return ExpectedOutcome(
                outcome_type="text_match",
                expected_process=tgt.process_name,
                expected_window_title=tgt.window_title,
                expected_control_name=tgt.control_name,
                expected_control_type=tgt.control_type,
                expected_text=raw,
                match_mode="contains" if args.get("clear_current_text") is False else "exact",
                description="Target UIA control contains the expected typed text.",
            )

    if tool in ("create_file", "write_file", "save_file"):
        path = str(args.get("path") or args.get("file_path") or tgt.resource_path or "").strip()
        if path:
            content = args.get("content")
            return ExpectedOutcome(
                outcome_type="file_modified" if tool == "write_file" else "file_exists",
                expected_file_path=path,
                expected_content_substring=str(content) if isinstance(content, str) and content else None,
                description=f"File '{path}' exists with expected state.",
            )

    if tool == "close_application":
        if tgt.window_title or tgt.process_name:
            return ExpectedOutcome(
                outcome_type="window_absent",
                expected_process=tgt.process_name,
                expected_window_title=tgt.window_title,
                description=f"Application window/process '{tgt.window_title or tgt.process_name}' is closed.",
            )

    return ExpectedOutcome(
        outcome_type="unknown",
        description=f"No deterministic expected outcome derived for tool '{tool}'.",
    )


def _tool_claimed_success(evidence: List[Evidence]) -> Optional[bool]:
    for ev in evidence:
        if ev.evidence_type != EvidenceType.TOOL_RESPONSE or not isinstance(ev.observed_value, dict):
            continue
        status = str(ev.observed_value.get("status", "")).lower()
        if "success" in status:
            return True
        if "failure" in status or "error" in status:
            return False
    return None


def _latest_by_type(evidence: List[Evidence], etype: EvidenceType) -> Optional[Evidence]:
    candidates = [e for e in evidence if e.evidence_type == etype and not e.stale]
    return candidates[-1] if candidates else None


class Verifier:
    """
    Deterministic evidence-based verifier.

    Tool responses and screenshot metadata never independently establish VERIFIED_SUCCESS,
    and contradictory deterministic evidence prevents claiming VERIFIED_SUCCESS.
    """

    def __init__(self, evidence_collector: Optional[EvidenceCollector] = None) -> None:
        self.collector = evidence_collector or EvidenceCollector()

    def verify(
        self,
        *,
        request: ActionRequest,
        target: Optional[TargetContext] = None,
        expected: Optional[ExpectedOutcome] = None,
        execution_result: Any = None,
        evidence: Optional[List[Evidence]] = None,
        action_started_at: Optional[float] = None,
        screenshot_path: str = "",
    ) -> VerificationResult:
        tgt = target or request.target
        exp = expected or derive_expected_outcome(request, tgt)

        if evidence is None:
            collected = self.collector.collect(
                target=tgt,
                expected=exp,
                execution_result=execution_result,
                screenshot_path=screenshot_path,
            )
        else:
            collected = list(evidence)

        # Prevent stale evidence from being attributed to a newer action.
        if action_started_at is not None:
            for item in collected:
                if (
                    item.evidence_type != EvidenceType.TOOL_RESPONSE
                    and item.collected_epoch > 0.0
                    and item.collected_epoch < action_started_at
                ):
                    item.stale = True

        tool_ok = _tool_claimed_success(collected)
        otype = exp.outcome_type
        safe_expected_desc = redact_sensitive_data(exp.description or otype)

        if otype == "unknown":
            return VerificationResult(
                action_id=request.action_id,
                verification_status=VerificationStatus.VERIFICATION_UNAVAILABLE,
                verification_method="none",
                evidence=collected,
                expected_outcome=safe_expected_desc,
                observed_outcome="No deterministic verifier rule for this action.",
                explanation="Cannot verify outcome deterministically; tool response alone is insufficient.",
                confidence=0.0,
            )

        if otype == "window_present":
            return self._verify_window_present(request, exp, collected, tool_ok, safe_expected_desc)
        if otype == "window_absent":
            return self._verify_window_absent(request, exp, collected, tool_ok, safe_expected_desc)
        if otype == "text_match":
            return self._verify_text_match(request, exp, collected, tool_ok, safe_expected_desc)
        if otype == "control_state":
            return self._verify_control_state(request, exp, collected, tool_ok, safe_expected_desc)
        if otype in ("file_exists", "file_modified"):
            return self._verify_file_state(request, exp, collected, tool_ok, safe_expected_desc)

        return VerificationResult(
            action_id=request.action_id,
            verification_status=VerificationStatus.VERIFICATION_UNAVAILABLE,
            verification_method="unknown",
            evidence=collected,
            expected_outcome=safe_expected_desc,
            observed_outcome="Unsupported outcome_type.",
            explanation="Verification method is not implemented for this outcome type.",
            confidence=0.0,
        )

    def _verify_window_present(
        self,
        request: ActionRequest,
        exp: ExpectedOutcome,
        evidence: List[Evidence],
        tool_ok: Optional[bool],
        expected_desc: str,
    ) -> VerificationResult:
        win_ev = _latest_by_type(evidence, EvidenceType.WINDOW_STATE)
        proc_ev = _latest_by_type(evidence, EvidenceType.PROCESS_STATE)
        contradictions: List[str] = []

        win_ok = (
            win_ev is not None
            and win_ev.collection_error is None
            and isinstance(win_ev.observed_value, dict)
        )
        proc_ok = (
            proc_ev is not None
            and proc_ev.collection_error is None
            and isinstance(proc_ev.observed_value, dict)
        )

        win_found = bool(win_ev.observed_value.get("found")) if win_ok else None
        proc_found = bool(proc_ev.observed_value.get("present")) if proc_ok else None

        if win_found is False and tool_ok is True:
            contradictions.append("Tool reported success, but target window was not found.")
        if win_found is True and proc_found is False and exp.expected_process:
            contradictions.append("Window matched, but expected process was not reported running.")
        if win_found is False and proc_found is True:
            contradictions.append("Process is running, but target window was not found.")

        if win_found is True and (proc_found is not False or not exp.expected_process):
            status = VerificationStatus.VERIFIED_SUCCESS
            conf = 0.9 if not contradictions else 0.7
            obs = f"Window '{win_ev.observed_value.get('matched_title')}' (hwnd={win_ev.observed_value.get('matched_handle')}) present."
            expl = "Deterministic window state confirms intended target exists."
        elif win_found is False and proc_found is True:
            status = VerificationStatus.PARTIALLY_VERIFIED
            conf = 0.5
            obs = f"Process '{exp.expected_process}' present, but target window absent."
            expl = "Process launched, but expected matching window could not be confirmed."
        elif win_found is False:
            status = VerificationStatus.VERIFIED_FAILURE
            conf = 0.9
            obs = "Target window not found."
            expl = "Deterministic window inspection did not locate the intended target window."
        else:
            status = VerificationStatus.VERIFICATION_UNAVAILABLE
            conf = 0.0
            obs = "Window state could not be collected."
            expl = "Unable to gather reliable window evidence."

        return VerificationResult(
            action_id=request.action_id,
            verification_status=status,
            verification_method="window_and_process_state",
            evidence=evidence,
            expected_outcome=expected_desc,
            observed_outcome=obs,
            explanation=expl,
            contradictions=contradictions,
            confidence=conf,
        )

    def _verify_window_absent(
        self,
        request: ActionRequest,
        exp: ExpectedOutcome,
        evidence: List[Evidence],
        tool_ok: Optional[bool],
        expected_desc: str,
    ) -> VerificationResult:
        win_ev = _latest_by_type(evidence, EvidenceType.WINDOW_STATE)
        proc_ev = _latest_by_type(evidence, EvidenceType.PROCESS_STATE)
        contradictions: List[str] = []

        win_found = (
            bool(win_ev.observed_value.get("found"))
            if win_ev and win_ev.collection_error is None and isinstance(win_ev.observed_value, dict)
            else None
        )
        proc_found = (
            bool(proc_ev.observed_value.get("present"))
            if proc_ev and proc_ev.collection_error is None and isinstance(proc_ev.observed_value, dict)
            else None
        )

        if win_found is True and tool_ok is True:
            contradictions.append("Tool reported success, but target window is still present.")
        if win_found is False and proc_found is True:
            contradictions.append("Window closed, but expected process is still running.")

        if win_found is False and (proc_found is False or not exp.expected_process):
            status, conf = VerificationStatus.VERIFIED_SUCCESS, 0.9
            obs, expl = "Target window and process are absent.", "Confirmed closed."
        elif win_found is False and proc_found is True:
            status, conf = VerificationStatus.PARTIALLY_VERIFIED, 0.55
            obs, expl = "Target window closed; process still running.", "Window closed but process remains."
        elif win_found is True:
            status, conf = VerificationStatus.VERIFIED_FAILURE, 0.9
            obs, expl = "Target window still present.", "Application did not close as expected."
        else:
            status, conf = VerificationStatus.VERIFICATION_UNAVAILABLE, 0.0
            obs, expl = "Window state unavailable.", "Cannot confirm whether target closed."

        return VerificationResult(
            action_id=request.action_id,
            verification_status=status,
            verification_method="window_and_process_absence",
            evidence=evidence,
            expected_outcome=expected_desc,
            observed_outcome=obs,
            explanation=expl,
            contradictions=contradictions,
            confidence=conf,
        )

    def _verify_text_match(
        self,
        request: ActionRequest,
        exp: ExpectedOutcome,
        evidence: List[Evidence],
        tool_ok: Optional[bool],
        expected_desc: str,
    ) -> VerificationResult:
        win_ev = _latest_by_type(evidence, EvidenceType.WINDOW_STATE)
        text_ev = _latest_by_type(evidence, EvidenceType.TEXT_CONTENT)
        ctrl_ev = _latest_by_type(evidence, EvidenceType.UIA_CONTROL_STATE)
        contradictions: List[str] = []

        if win_ev and win_ev.collection_error is None and isinstance(win_ev.observed_value, dict):
            if not win_ev.observed_value.get("found"):
                if tool_ok is True:
                    contradictions.append("Tool reported success, but target window was not found.")
                return VerificationResult(
                    action_id=request.action_id,
                    verification_status=VerificationStatus.VERIFIED_FAILURE,
                    verification_method="uia_text_readback",
                    evidence=evidence,
                    expected_outcome=expected_desc,
                    observed_outcome="Target window not found.",
                    explanation="Intended target window could not be located after action.",
                    contradictions=contradictions,
                    confidence=0.9,
                )

        if text_ev is None or text_ev.collection_error is not None or not isinstance(text_ev.observed_value, dict):
            # Fallback if control itself failed collection
            err_detail = (
                text_ev.collection_error
                if text_ev and text_ev.collection_error
                else (ctrl_ev.collection_error if ctrl_ev and ctrl_ev.collection_error else "UIA text unavailable")
            )
            return VerificationResult(
                action_id=request.action_id,
                verification_status=VerificationStatus.VERIFICATION_UNAVAILABLE,
                verification_method="uia_text_readback",
                evidence=evidence,
                expected_outcome=expected_desc,
                observed_outcome=f"Text readback unavailable ({err_detail}).",
                explanation="Cannot verify typed text without deterministic UIA readback.",
                contradictions=contradictions,
                confidence=0.0,
            )

        actual = str(text_ev.observed_value.get("text", ""))
        expected_text = redact_sensitive_data(str(exp.expected_text or "").replace("\r", "").strip("\n"))
        if exp.match_mode == "contains":
            matched = expected_text in actual
        else:
            matched = actual == expected_text

        if matched:
            return VerificationResult(
                action_id=request.action_id,
                verification_status=VerificationStatus.VERIFIED_SUCCESS,
                verification_method="uia_text_readback",
                evidence=evidence,
                expected_outcome=expected_desc,
                observed_outcome=f"UIA readback matched (len={len(actual)}).",
                explanation="Readback from verified target control matches expected text.",
                contradictions=contradictions,
                confidence=0.95,
            )

        if tool_ok is True:
            contradictions.append(
                "Tool reported success, but UIA text readback did not match expected text."
            )
        # If non-empty partial overlap exists when exact was expected (e.g. stripped spaces), report clearly.
        status = VerificationStatus.VERIFIED_FAILURE
        return VerificationResult(
            action_id=request.action_id,
            verification_status=status,
            verification_method="uia_text_readback",
            evidence=evidence,
            expected_outcome=expected_desc,
            observed_outcome=f"UIA readback mismatch (actual_len={len(actual)}, expected_len={len(expected_text)}).",
            explanation="Observed text in target control does not match expected text.",
            contradictions=contradictions,
            confidence=0.95,
        )

    def _verify_control_state(
        self,
        request: ActionRequest,
        exp: ExpectedOutcome,
        evidence: List[Evidence],
        tool_ok: Optional[bool],
        expected_desc: str,
    ) -> VerificationResult:
        ctrl_ev = _latest_by_type(evidence, EvidenceType.UIA_CONTROL_STATE)
        if ctrl_ev is None or ctrl_ev.collection_error is not None or not isinstance(ctrl_ev.observed_value, dict):
            return VerificationResult(
                action_id=request.action_id,
                verification_status=VerificationStatus.VERIFICATION_UNAVAILABLE,
                verification_method="uia_control_state",
                evidence=evidence,
                expected_outcome=expected_desc,
                observed_outcome="UIA control state unavailable.",
                explanation="Unable to access target UIA control.",
                confidence=0.0,
            )
        found = bool(ctrl_ev.observed_value.get("control_found"))
        if found:
            return VerificationResult(
                action_id=request.action_id,
                verification_status=VerificationStatus.VERIFIED_SUCCESS,
                verification_method="uia_control_state",
                evidence=evidence,
                expected_outcome=expected_desc,
                observed_outcome=f"Control '{ctrl_ev.observed_value.get('control_name')}' located.",
                explanation="Deterministic UIA state confirmed control presence.",
                confidence=0.9,
            )
        contradictions = ["Tool reported success, but control was not located."] if tool_ok is True else []
        return VerificationResult(
            action_id=request.action_id,
            verification_status=VerificationStatus.VERIFIED_FAILURE,
            verification_method="uia_control_state",
            evidence=evidence,
            expected_outcome=expected_desc,
            observed_outcome="Target control not found.",
            explanation="Target UIA control could not be located in the verified window.",
            contradictions=contradictions,
            confidence=0.85,
        )

    def _verify_file_state(
        self,
        request: ActionRequest,
        exp: ExpectedOutcome,
        evidence: List[Evidence],
        tool_ok: Optional[bool],
        expected_desc: str,
    ) -> VerificationResult:
        file_ev = _latest_by_type(evidence, EvidenceType.FILE_STATE)
        contradictions: List[str] = []

        if file_ev is None or file_ev.collection_error is not None or not isinstance(file_ev.observed_value, dict):
            return VerificationResult(
                action_id=request.action_id,
                verification_status=VerificationStatus.VERIFICATION_UNAVAILABLE,
                verification_method="filesystem_inspection",
                evidence=evidence,
                expected_outcome=expected_desc,
                observed_outcome="File state could not be inspected.",
                explanation=file_ev.collection_error if file_ev and file_ev.collection_error else "No file evidence collected.",
                confidence=0.0,
            )

        obs = file_ev.observed_value
        exists = bool(obs.get("exists"))
        if not exists:
            if tool_ok is True:
                contradictions.append("Tool reported success, but target file does not exist.")
            return VerificationResult(
                action_id=request.action_id,
                verification_status=VerificationStatus.VERIFIED_FAILURE,
                verification_method="filesystem_inspection",
                evidence=evidence,
                expected_outcome=expected_desc,
                observed_outcome=f"File absent: {obs.get('path', '')}",
                explanation="Expected file does not exist on disk.",
                contradictions=contradictions,
                confidence=0.95,
            )

        # Check optional content hash / substring / modification metadata.
        checks_passed: List[str] = ["exists"]
        checks_failed: List[str] = []
        checks_unavailable: List[str] = []

        if exp.expected_sha256:
            actual_sha = obs.get("sha256")
            if actual_sha is None:
                checks_unavailable.append("sha256")
            elif actual_sha == exp.expected_sha256:
                checks_passed.append("sha256")
            else:
                checks_failed.append("sha256")

        if exp.expected_content_substring is not None:
            preview = obs.get("content_preview")
            if preview is None:
                checks_unavailable.append("content")
            elif redact_sensitive_data(exp.expected_content_substring) in preview:
                checks_passed.append("content")
            else:
                checks_failed.append("content")

        if exp.outcome_type == "file_modified" and (exp.previous_sha256 or exp.previous_mtime_ns is not None):
            changed = False
            if exp.previous_sha256 and obs.get("sha256") is not None:
                changed = obs["sha256"] != exp.previous_sha256
            elif exp.previous_mtime_ns is not None and obs.get("mtime_ns") is not None:
                changed = obs["mtime_ns"] != exp.previous_mtime_ns
            if changed:
                checks_passed.append("modified")
            else:
                checks_failed.append("modified")

        if checks_failed:
            if tool_ok is True:
                contradictions.append(
                    f"Tool reported success, but file checks failed: {', '.join(checks_failed)}."
                )
            # File exists but requested content/modification did not happen -> PARTIALLY_VERIFIED.
            return VerificationResult(
                action_id=request.action_id,
                verification_status=VerificationStatus.PARTIALLY_VERIFIED,
                verification_method="filesystem_inspection",
                evidence=evidence,
                expected_outcome=expected_desc,
                observed_outcome=f"File exists (passed={checks_passed}, failed={checks_failed}).",
                explanation="File is present, but expected content or modification could not be confirmed.",
                contradictions=contradictions,
                confidence=0.85,
            )

        if checks_unavailable:
            return VerificationResult(
                action_id=request.action_id,
                verification_status=VerificationStatus.PARTIALLY_VERIFIED,
                verification_method="filesystem_inspection",
                evidence=evidence,
                expected_outcome=expected_desc,
                observed_outcome=f"File exists (passed={checks_passed}, unavailable={checks_unavailable}).",
                explanation="File exists, but some expected content checks were unavailable.",
                contradictions=contradictions,
                confidence=0.6,
            )

        return VerificationResult(
            action_id=request.action_id,
            verification_status=VerificationStatus.VERIFIED_SUCCESS,
            verification_method="filesystem_inspection",
            evidence=evidence,
            expected_outcome=expected_desc,
            observed_outcome=f"File verified (size={obs.get('size_bytes')} bytes, checks={checks_passed}).",
            explanation="Filesystem evidence confirms all expected file outcomes.",
            contradictions=contradictions,
            confidence=0.95,
        )

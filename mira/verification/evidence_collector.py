"""Deterministic post-action evidence collector reusing UFO2 Windows/UIA utilities."""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from mira.core.schemas import TargetContext
from mira.safety.policy import redact_sensitive_data
from mira.verification.schemas import Evidence, EvidenceType, ExpectedOutcome

logger = logging.getLogger(__name__)


def _safe_target_identity(target: Optional[TargetContext]) -> Dict[str, Any]:
    if target is None:
        return {}
    return redact_sensitive_data(target.identity_dict())


def _default_process_provider() -> List[Dict[str, Any]]:
    """Collect running processes using psutil."""
    import psutil

    procs: List[Dict[str, Any]] = []
    for proc in psutil.process_iter(attrs=["pid", "name"]):
        try:
            procs.append({"pid": proc.info["pid"], "name": proc.info["name"] or ""})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return procs


def _default_window_provider() -> List[Dict[str, Any]]:
    """Collect visible desktop windows reusing UFO2's ControlInspectorFacade."""
    if platform.system() != "Windows":
        return []
    from ufo.automator.ui_control.inspector import ControlInspectorFacade

    inspector = ControlInspectorFacade(backend="uia")
    windows = inspector.get_desktop_windows(remove_empty=True)
    out: List[Dict[str, Any]] = []
    for win in windows:
        try:
            out.append(
                {
                    "handle": int(win.handle) if win.handle else None,
                    "title": win.window_text() or "",
                    "class_name": win.class_name() or "",
                    "process_id": int(win.process_id()) if hasattr(win, "process_id") else None,
                    "is_visible": bool(win.is_visible()),
                    "is_enabled": bool(win.is_enabled()),
                    "_wrapper": win,
                }
            )
        except Exception:
            continue
    return out


def _read_uia_text_from_handle(hwnd: int) -> Optional[str]:
    """Read text from the primary Document/Edit control inside an exact window HWND."""
    if platform.system() != "Windows":
        return None
    import uiautomation as auto

    uwin = auto.ControlFromHandle(hwnd)
    for getter in (
        lambda: uwin.DocumentControl(searchDepth=10),
        lambda: uwin.EditControl(searchDepth=10),
    ):
        ctrl = getter()
        if not ctrl.Exists(0.5, 0.1):
            continue
        try:
            tp = ctrl.GetTextPattern()
            if tp:
                return tp.DocumentRange.GetText(-1)
        except Exception:
            pass
        try:
            vp = ctrl.GetValuePattern()
            if vp:
                return vp.Value
        except Exception:
            pass
    return None


def _default_control_reader(
    window_record: Dict[str, Any],
    expected: ExpectedOutcome,
) -> Dict[str, Any]:
    """Read UIA control existence, state, and text value from a verified window record."""
    hwnd = window_record.get("handle")
    wrapper = window_record.get("_wrapper")
    result: Dict[str, Any] = {
        "window_handle": hwnd,
        "window_title": window_record.get("title", ""),
        "control_found": False,
        "control_name": "",
        "control_type": "",
        "is_enabled": None,
        "is_visible": None,
        "text": None,
    }

    if wrapper is not None:
        search_types = (
            (expected.expected_control_type,)
            if expected.expected_control_type
            else ("Document", "Edit")
        )
        for ct in search_types:
            try:
                found = wrapper.descendants(control_type=ct)
            except Exception:
                found = []
            for ctrl in found:
                try:
                    name = ctrl.element_info.name or ""
                    if expected.expected_control_name and (
                        name.strip().lower() != expected.expected_control_name.strip().lower()
                    ):
                        continue
                    result["control_found"] = True
                    result["control_name"] = name
                    result["control_type"] = ct
                    result["is_enabled"] = bool(ctrl.is_enabled())
                    result["is_visible"] = bool(ctrl.is_visible())
                    break
                except Exception:
                    continue
            if result["control_found"]:
                break

    if hwnd:
        text = _read_uia_text_from_handle(int(hwnd))
        if text is not None:
            result["text"] = text
            result["control_found"] = True
    return result


def matches_window_identity(
    win: Dict[str, Any],
    expected_handle: Optional[int] = None,
    expected_title: str = "",
    expected_process: str = "",
    proc_name_by_pid: Optional[Dict[int, str]] = None,
) -> bool:
    """
    Strictly match a window record against the intended target identity.

    Never accepts a different window solely due to a loose substring title match.
    """
    if expected_handle is not None:
        return win.get("handle") == expected_handle

    win_title = str(win.get("title") or "").strip().lower()
    win_cls = str(win.get("class_name") or "").strip().lower()
    exp_title = expected_title.strip().lower()
    exp_proc = expected_process.strip().lower()
    exp_proc_stem = exp_proc[:-4] if exp_proc.endswith(".exe") else exp_proc

    if exp_proc:
        pid = win.get("process_id")
        actual_proc = (proc_name_by_pid or {}).get(pid, "").strip().lower() if pid is not None else ""
        proc_match = False
        if actual_proc:
            actual_stem = actual_proc[:-4] if actual_proc.endswith(".exe") else actual_proc
            proc_match = actual_proc == exp_proc or actual_stem == exp_proc_stem
        elif win_cls:
            proc_match = win_cls == exp_proc_stem
        if not proc_match:
            return False

    if exp_title:
        # Exact normalized match prevents confusing similar titles (e.g. "notes.txt" vs "notes.txt.bak").
        return win_title == exp_title

    return bool(exp_proc)


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class EvidenceCollector:
    """
    Collects post-execution evidence using deterministic OS/UIA sources first.

    Tool responses and screenshot metadata are recorded only as supporting evidence.
    """

    def __init__(
        self,
        *,
        window_provider: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        process_provider: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        control_reader: Optional[
            Callable[[Dict[str, Any], ExpectedOutcome], Dict[str, Any]]
        ] = None,
        clock: Callable[[], float] = time.time,
        max_file_read_bytes: int = 262_144,
    ) -> None:
        self._window_provider = window_provider or _default_window_provider
        self._process_provider = process_provider or _default_process_provider
        self._control_reader = control_reader or _default_control_reader
        self._clock = clock
        self._max_file_read_bytes = max_file_read_bytes

    def collect(
        self,
        *,
        target: Optional[TargetContext],
        expected: ExpectedOutcome,
        execution_result: Any = None,
        screenshot_path: str = "",
        read_file_content: bool = False,
    ) -> List[Evidence]:
        """Gather all relevant redacted evidence for a single action outcome."""
        evidence: List[Evidence] = []
        identity = _safe_target_identity(target)

        # Always record tool response as low-reliability supporting evidence only.
        if execution_result is not None:
            evidence.append(self._collect_tool_response(execution_result, identity))

        otype = expected.outcome_type
        if otype in ("window_present", "window_absent", "text_match", "control_state"):
            procs, proc_ev = self._collect_process_state(expected, identity)
            evidence.append(proc_ev)
            proc_map = {p["pid"]: p["name"] for p in procs if p.get("pid") is not None}

            matched_win, win_ev = self._collect_window_state(expected, identity, proc_map)
            evidence.append(win_ev)

            if otype in ("text_match", "control_state"):
                if matched_win is not None:
                    evidence.extend(self._collect_control_and_text(matched_win, expected, identity))
                else:
                    evidence.append(
                        Evidence(
                            evidence_type=EvidenceType.UIA_CONTROL_STATE,
                            source="uia_control_reader",
                            collected_epoch=self._clock(),
                            target_identity=identity,
                            observed_value={"control_found": False},
                            reliability=0.0,
                            collection_error="Target window not located; cannot inspect UIA control.",
                        )
                    )

        elif otype in ("file_exists", "file_modified"):
            evidence.append(
                self._collect_file_state(
                    expected,
                    identity,
                    read_content=read_file_content or bool(expected.expected_content_substring),
                )
            )

        # Optional screenshot metadata only (never stores raw image bytes or base64).
        if screenshot_path:
            evidence.append(self._collect_screenshot_metadata(screenshot_path, identity))

        return evidence

    def _collect_tool_response(self, execution_result: Any, identity: Dict[str, Any]) -> Evidence:
        if isinstance(execution_result, dict):
            safe_val = redact_sensitive_data(execution_result)
        elif hasattr(execution_result, "model_dump"):
            safe_val = redact_sensitive_data(execution_result.model_dump())
        else:
            safe_val = redact_sensitive_data(
                {
                    "status": str(getattr(execution_result, "status", "unknown")),
                    "error": getattr(execution_result, "error", None),
                    "result": getattr(execution_result, "result", execution_result),
                }
            )
        return Evidence(
            evidence_type=EvidenceType.TOOL_RESPONSE,
            source="ufo_execution_result",
            collected_epoch=self._clock(),
            target_identity=identity,
            observed_value=safe_val,
            reliability=0.25,
        )

    def _collect_process_state(
        self, expected: ExpectedOutcome, identity: Dict[str, Any]
    ) -> tuple[List[Dict[str, Any]], Evidence]:
        try:
            procs = self._process_provider()
            exp_proc = expected.expected_process.strip().lower()
            exp_stem = exp_proc[:-4] if exp_proc.endswith(".exe") else exp_proc
            matching = []
            if exp_proc:
                for p in procs:
                    name = str(p.get("name") or "").strip().lower()
                    stem = name[:-4] if name.endswith(".exe") else name
                    if name == exp_proc or stem == exp_stem:
                        matching.append({"pid": p.get("pid"), "name": p.get("name")})
            return procs, Evidence(
                evidence_type=EvidenceType.PROCESS_STATE,
                source="psutil.process_iter",
                collected_epoch=self._clock(),
                target_identity=identity,
                observed_value={
                    "expected_process": expected.expected_process,
                    "present": bool(matching),
                    "matching_count": len(matching),
                    "pids": [m["pid"] for m in matching],
                },
                reliability=0.85 if exp_proc else 0.4,
            )
        except Exception as exc:
            logger.warning("Process evidence collection failed: %s", exc)
            return [], Evidence(
                evidence_type=EvidenceType.PROCESS_STATE,
                source="psutil.process_iter",
                collected_epoch=self._clock(),
                target_identity=identity,
                observed_value=None,
                reliability=0.0,
                collection_error=str(exc),
            )

    def _collect_window_state(
        self,
        expected: ExpectedOutcome,
        identity: Dict[str, Any],
        proc_map: Dict[int, str],
    ) -> tuple[Optional[Dict[str, Any]], Evidence]:
        try:
            windows = self._window_provider()
            matches = [
                w
                for w in windows
                if matches_window_identity(
                    w,
                    expected_handle=expected.expected_window_handle,
                    expected_title=expected.expected_window_title,
                    expected_process=expected.expected_process,
                    proc_name_by_pid=proc_map,
                )
            ]
            matched = matches[0] if len(matches) == 1 else (matches[0] if matches else None)
            observed = {
                "found": bool(matches),
                "match_count": len(matches),
                "ambiguous": len(matches) > 1,
                "matched_handle": matched.get("handle") if matched else None,
                "matched_title": redact_sensitive_data(matched.get("title", "")) if matched else "",
                "matched_class": matched.get("class_name", "") if matched else "",
                "is_visible": matched.get("is_visible") if matched else None,
                "is_enabled": matched.get("is_enabled") if matched else None,
            }
            return matched, Evidence(
                evidence_type=EvidenceType.WINDOW_STATE,
                source="ControlInspectorFacade.get_desktop_windows",
                collected_epoch=self._clock(),
                target_identity=identity,
                observed_value=observed,
                reliability=0.9 if len(matches) <= 1 else 0.5,
            )
        except Exception as exc:
            logger.warning("Window evidence collection failed: %s", exc)
            return None, Evidence(
                evidence_type=EvidenceType.WINDOW_STATE,
                source="ControlInspectorFacade.get_desktop_windows",
                collected_epoch=self._clock(),
                target_identity=identity,
                observed_value=None,
                reliability=0.0,
                collection_error=str(exc),
            )

    def _collect_control_and_text(
        self,
        matched_win: Dict[str, Any],
        expected: ExpectedOutcome,
        identity: Dict[str, Any],
    ) -> List[Evidence]:
        items: List[Evidence] = []
        try:
            data = self._control_reader(matched_win, expected)
            found = bool(data.get("control_found"))
            items.append(
                Evidence(
                    evidence_type=EvidenceType.UIA_CONTROL_STATE,
                    source="uia_control_reader",
                    collected_epoch=self._clock(),
                    target_identity=identity,
                    observed_value={
                        "window_handle": data.get("window_handle"),
                        "window_title": redact_sensitive_data(data.get("window_title", "")),
                        "control_found": found,
                        "control_name": data.get("control_name", ""),
                        "control_type": data.get("control_type", ""),
                        "is_enabled": data.get("is_enabled"),
                        "is_visible": data.get("is_visible"),
                    },
                    reliability=0.9 if found else 0.7,
                )
            )
            if expected.outcome_type == "text_match":
                text_val = data.get("text")
                if text_val is None:
                    items.append(
                        Evidence(
                            evidence_type=EvidenceType.TEXT_CONTENT,
                            source="uia_text_pattern",
                            collected_epoch=self._clock(),
                            target_identity=identity,
                            observed_value=None,
                            reliability=0.0,
                            collection_error="UIA text/value pattern unavailable on target control.",
                        )
                    )
                else:
                    clean_text = redact_sensitive_data(str(text_val).replace("\r", "").strip("\n"))
                    items.append(
                        Evidence(
                            evidence_type=EvidenceType.TEXT_CONTENT,
                            source="uia_text_pattern",
                            collected_epoch=self._clock(),
                            target_identity=identity,
                            observed_value={
                                "text": clean_text,
                                "length": len(str(text_val)),
                                "window_handle": data.get("window_handle"),
                            },
                            reliability=0.95,
                        )
                    )
        except Exception as exc:
            logger.warning("UIA control/text evidence collection failed: %s", exc)
            items.append(
                Evidence(
                    evidence_type=EvidenceType.UIA_CONTROL_STATE,
                    source="uia_control_reader",
                    collected_epoch=self._clock(),
                    target_identity=identity,
                    observed_value=None,
                    reliability=0.0,
                    collection_error=str(exc),
                )
            )
        return items

    def _collect_file_state(
        self,
        expected: ExpectedOutcome,
        identity: Dict[str, Any],
        *,
        read_content: bool = False,
    ) -> Evidence:
        raw_path = expected.expected_file_path
        if not raw_path:
            return Evidence(
                evidence_type=EvidenceType.FILE_STATE,
                source="filesystem",
                collected_epoch=self._clock(),
                target_identity=identity,
                observed_value=None,
                reliability=0.0,
                collection_error="No expected_file_path provided.",
            )
        try:
            path = Path(raw_path)
            if not path.exists():
                return Evidence(
                    evidence_type=EvidenceType.FILE_STATE,
                    source="filesystem",
                    collected_epoch=self._clock(),
                    target_identity=identity,
                    observed_value={"path": str(path), "exists": False},
                    reliability=0.95,
                )
            stat = path.stat()
            obs: Dict[str, Any] = {
                "path": str(path),
                "exists": True,
                "is_file": path.is_file(),
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
            if path.is_file() and (expected.expected_sha256 or expected.previous_sha256):
                obs["sha256"] = _compute_file_sha256(path)
            if path.is_file() and read_content and stat.st_size <= self._max_file_read_bytes:
                raw_text = path.read_text(encoding="utf-8", errors="replace")
                obs["content_preview"] = redact_sensitive_data(raw_text)
            return Evidence(
                evidence_type=EvidenceType.FILE_STATE,
                source="filesystem",
                collected_epoch=self._clock(),
                target_identity=identity,
                observed_value=obs,
                reliability=0.95,
            )
        except Exception as exc:
            logger.warning("File evidence collection failed for %s: %s", raw_path, exc)
            return Evidence(
                evidence_type=EvidenceType.FILE_STATE,
                source="filesystem",
                collected_epoch=self._clock(),
                target_identity=identity,
                observed_value=None,
                reliability=0.0,
                collection_error=str(exc),
            )

    def _collect_screenshot_metadata(
        self, screenshot_path: str, identity: Dict[str, Any]
    ) -> Evidence:
        try:
            p = Path(screenshot_path)
            exists = p.exists()
            return Evidence(
                evidence_type=EvidenceType.SCREENSHOT,
                source="screenshot_metadata",
                collected_epoch=self._clock(),
                target_identity=identity,
                observed_value={
                    "path": str(p),
                    "exists": exists,
                    "size_bytes": p.stat().st_size if exists else 0,
                },
                reliability=0.2,
            )
        except Exception as exc:
            return Evidence(
                evidence_type=EvidenceType.SCREENSHOT,
                source="screenshot_metadata",
                collected_epoch=self._clock(),
                target_identity=identity,
                observed_value=None,
                reliability=0.0,
                collection_error=str(exc),
            )

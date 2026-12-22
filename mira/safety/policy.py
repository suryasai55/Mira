"""Deterministic risk classification, policy evaluation, and secret redaction."""

from __future__ import annotations

import re
import shlex
from typing import Any, Dict, List, Optional, Tuple

from mira.core.schemas import ActionRequest, PolicyDecision, RiskLevel

# Patterns for redacting secrets before logging or displaying approval prompts.
_SECRET_VALUE_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z\-_]{25,}")),
    ("google_aq_key", re.compile(r"AQ\.[0-9A-Za-z\-_]{25,}")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9\-_]{20,}")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{20,}")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{25,}")),
    ("bearer_token", re.compile(r"(?i)bearer\s+[A-Za-z0-9\-_\.=]{16,}")),
]

_SENSITIVE_KEY_SUBSTRINGS = (
    "api_key",
    "apikey",
    "password",
    "passwd",
    "secret",
    "token",
    "credential",
    "authorization",
    "private_key",
)

# Deterministic action groups (lowercased).
_READ_ONLY_TOOLS = frozenset(
    {
        "get_desktop_app_info",
        "get_app_window_controls_info",
        "get_app_window_controls_target_info",
        "capture_desktop_screenshot",
        "capture_window_screenshot",
        "get_ui_tree",
        "texts",
        "summary",
        "wait",
        "list_tools",
        "no_action",
        "select_application_window",
        "extract_text_from_pdf",
    }
)

_TYPING_TOOLS = frozenset({"keyboard_input", "set_edit_text", "type_keys"})
_CLICK_TOOLS = frozenset({"click_input", "click_on_coordinates", "drag_on_coordinates"})
_SHELL_TOOLS = frozenset(
    {"run_shell", "execute_command", "shell", "powershell", "bash", "cmd"}
)
_DELETE_TOOLS = frozenset(
    {
        "delete_file",
        "remove_file",
        "delete_folder",
        "remove_directory",
        "format_disk",
        "wipe_storage",
    }
)
_HIGH_RISK_TOOLS = frozenset(
    {
        "send_email",
        "send_message",
        "upload_file",
        "submit_form",
        "save_file",
        "write_file",
        "modify_config",
        "update_settings",
        "change_setting",
        "excel_save",
        "word_save",
        "ppt_save",
    }
)

_CRITICAL_COMMAND_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("file_deletion", re.compile(r"\b(rm|del|erase|rmdir|rd|unlink)\b", re.IGNORECASE)),
    ("powershell_remove", re.compile(r"\bremove-item\b", re.IGNORECASE)),
    ("python_rmtree", re.compile(r"shutil\.rmtree|os\.remove|os\.unlink", re.IGNORECASE)),
    ("disk_format", re.compile(r"\b(format(\.com)?|diskpart|cipher\s+/w)\b", re.IGNORECASE)),
    ("registry_destructive", re.compile(r"\breg(\.exe)?\s+(delete|add|import)\b", re.IGNORECASE)),
    ("service_destructive", re.compile(r"\b(sc(\.exe)?\s+delete|new-service)\b", re.IGNORECASE)),
    ("security_account_change", re.compile(r"\b(net\s+(user|localgroup)|set-executionpolicy|bcdedit|icacls)\b", re.IGNORECASE)),
    ("sql_destructive", re.compile(r"\b(drop\s+(table|database)|truncate\s+table|delete\s+from)\b", re.IGNORECASE)),
    ("download_exec", re.compile(r"\b(invoke-expression|iex|downloadstring|downloadfile|curl|wget)\b", re.IGNORECASE)),
    ("system_shutdown", re.compile(r"\b(shutdown|restart-computer|stop-computer)\b", re.IGNORECASE)),
]

_EXTERNAL_OR_SENSITIVE_APPS = (
    "outlook",
    "thunderbird",
    "teams",
    "slack",
    "discord",
    "whatsapp",
    "telegram",
    "mail",
)

_HIGH_RISK_CONTROL_KEYWORDS = (
    "send",
    "submit",
    "upload",
    "publish",
    "transfer",
    "purchase",
    "checkout",
    "pay",
    "save",
    "overwrite",
    "apply",
    "settings",
)

_CRITICAL_CONTROL_KEYWORDS = (
    "delete",
    "permanently delete",
    "empty recycle bin",
    "format",
    "uninstall",
    "reset pc",
    "factory reset",
    "remove account",
)

_SELECT_ALL_PATTERN = re.compile(
    r"(\{VK_CONTROL\}a|\^a|ctrl\+a)", re.IGNORECASE
)
_FILE_EXT_IN_TITLE_PATTERN = re.compile(
    r"\.[A-Za-z0-9]{1,8}(?:\s|$|-|\*)"
)
_SHELL_META_PATTERN = re.compile(r"[|;&`><$]")

_DEFAULT_ALLOW_LISTED_APPS = frozenset(
    {"notepad", "notepad.exe", "calc", "calc.exe", "mspaint", "mspaint.exe"}
)


def contains_secret(text: str) -> bool:
    """Return True if text matches a known API key, token, or bearer pattern."""
    if not text:
        return False
    return any(rx.search(text) for _, rx in _SECRET_VALUE_PATTERNS)


def redact_sensitive_data(obj: Any) -> Any:
    """Recursively redact secret values from strings, dicts, and lists."""
    if isinstance(obj, str):
        redacted = obj
        for label, rx in _SECRET_VALUE_PATTERNS:
            redacted = rx.sub(f"<REDACTED:{label}>", redacted)
        return redacted
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(s in kl for s in _SENSITIVE_KEY_SUBSTRINGS):
                out[k] = "<REDACTED>" if v else ""
            else:
                out[k] = redact_sensitive_data(v)
        return out
    if isinstance(obj, list):
        return [redact_sensitive_data(item) for item in obj]
    return obj


def _window_looks_like_existing_document(title: str) -> bool:
    """Heuristic check for whether a window title references an existing named file."""
    tl = title.strip().lower()
    if not tl:
        return False
    if "untitled" in tl:
        return False
    return bool(_FILE_EXT_IN_TITLE_PATTERN.search(tl))


def _is_bare_allowlisted_launch(command_str: str, allow_list: frozenset[str]) -> bool:
    """Allow only a single bare executable name from allow_list with no args or metachars."""
    stripped = (command_str or "").strip()
    if not stripped or _SHELL_META_PATTERN.search(stripped):
        return False
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        return False
    if len(tokens) != 1:
        return False
    exe = tokens[0].strip().lower()
    if "/" in exe or "\\" in exe or exe.startswith("-"):
        return False
    return exe in allow_list


def _extract_command_text(arguments: Dict[str, Any]) -> str:
    """Extract shell/command string from tool arguments."""
    for key in ("bash_command", "command", "cmd", "script", "powershell_command"):
        val = arguments.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _extract_typed_text(arguments: Dict[str, Any]) -> str:
    """Extract text payload from typing arguments."""
    for key in ("keys", "text", "value"):
        val = arguments.get(key)
        if isinstance(val, str):
            return val
    return ""


def classify_action(
    request: ActionRequest,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[RiskLevel, List[str], Dict[str, Any]]:
    """
    Deterministically classify action risk into LOW, MEDIUM, HIGH, or CRITICAL.

    LLM-suggested status is recorded strictly as informational metadata and never
    reduces the computed risk level.
    """
    cfg = (config or {}).get("risk_engine", config or {})
    allow_list = frozenset(
        str(a).strip().lower()
        for a in cfg.get("allow_listed_launch_apps", _DEFAULT_ALLOW_LISTED_APPS)
    )

    tool = request.tool_name.strip().lower()
    args = request.arguments or {}
    target = request.target
    proc_lower = target.process_name.strip().lower()
    title = target.window_title.strip()
    title_lower = title.lower()
    ctrl_name_lower = target.control_name.strip().lower()

    reasons: List[str] = []
    signals: Dict[str, Any] = {
        "tool_name": tool,
        "tool_type": request.tool_type,
        "llm_suggested_status": request.llm_suggested_status,
        "target_ambiguous": target.is_ambiguous,
        "involves_sensitive_info": target.involves_sensitive_info,
    }

    # --- 1. Read-only data collection ---
    if request.tool_type == "data_collection" or tool in _READ_ONLY_TOOLS:
        reasons.append(f"Read-only or navigation action ({tool}).")
        return RiskLevel.LOW, reasons, signals

    # Inspect text payloads for secrets or destructive strings (never logged raw).
    args_text = " ".join(str(v) for v in args.values() if isinstance(v, (str, int, float)))
    secret_detected = target.involves_sensitive_info or contains_secret(args_text)
    signals["secret_detected"] = secret_detected

    # --- 2. CRITICAL checks (highest priority; never downgrade) ---
    if tool in _DELETE_TOOLS:
        reasons.append(f"Destructive tool '{tool}' can delete or wipe data irreversibly.")
        signals["potential_data_loss"] = True
        signals["is_reversible"] = False
        return RiskLevel.CRITICAL, reasons, signals

    if tool in _SHELL_TOOLS:
        cmd_text = _extract_command_text(args) or args_text
        for label, rx in _CRITICAL_COMMAND_PATTERNS:
            if rx.search(cmd_text):
                reasons.append(f"Shell command matches critical pattern '{label}'.")
                signals["critical_pattern"] = label
                signals["potential_data_loss"] = True
                signals["is_reversible"] = False
                return RiskLevel.CRITICAL, reasons, signals
        if secret_detected:
            reasons.append("Shell command contains potential credentials or sensitive info.")
            return RiskLevel.CRITICAL, reasons, signals
        if _is_bare_allowlisted_launch(cmd_text, allow_list):
            reasons.append(f"Bare allow-listed harmless application launch: '{cmd_text.strip()}'.")
            signals["is_reversible"] = True
            return RiskLevel.LOW, reasons, signals
        reasons.append("Shell execution outside the bare allow-listed application set.")
        signals["is_reversible"] = False
        return RiskLevel.HIGH, reasons, signals

    # Secret exposure via external side effects or typing into external apps.
    is_external_app = any(app in proc_lower or app in title_lower for app in _EXTERNAL_OR_SENSITIVE_APPS)
    has_external = bool(target.has_external_side_effect) or is_external_app
    signals["has_external_side_effect"] = has_external

    if secret_detected and (has_external or tool in _HIGH_RISK_TOOLS or tool in _TYPING_TOOLS):
        reasons.append("Action involves potential credentials or sensitive information.")
        return RiskLevel.CRITICAL, reasons, signals

    if tool in _CLICK_TOOLS:
        if any(kw in ctrl_name_lower for kw in _CRITICAL_CONTROL_KEYWORDS):
            reasons.append(f"UI click targets destructive control '{target.control_name}'.")
            signals["potential_data_loss"] = True
            signals["is_reversible"] = False
            return RiskLevel.CRITICAL, reasons, signals

    if target.potential_data_loss is True and target.is_reversible is False:
        reasons.append("Target context indicates irreversible potential data loss.")
        return RiskLevel.CRITICAL, reasons, signals

    # --- 3. HIGH checks ---
    if tool in _HIGH_RISK_TOOLS:
        reasons.append(f"High-impact tool '{tool}' modifies files, settings, or external state.")
        return RiskLevel.HIGH, reasons, signals

    if tool in _TYPING_TOOLS:
        typed = _extract_typed_text(args)
        has_select_all = bool(_SELECT_ALL_PATTERN.search(typed))
        clears_existing = bool(args.get("clear_current_text", False)) or has_select_all
        signals["has_select_all_or_clear"] = clears_existing

        existing_doc = (
            target.resource_exists is True
            or (
                target.editor_is_empty is False
                and "untitled" not in title_lower
            )
            or _window_looks_like_existing_document(title)
        )
        signals["existing_document"] = existing_doc

        if has_external:
            reasons.append("Typing into an external communication or messaging application.")
            return RiskLevel.HIGH, reasons, signals

        if clears_existing and (existing_doc or target.editor_is_empty is not True):
            reasons.append("Action performs select-all/clear overwrite on an existing or unverified document.")
            signals["potential_data_loss"] = True
            return RiskLevel.HIGH, reasons, signals

        if existing_doc:
            reasons.append(f"Typing modifies an existing document/window ('{title or target.resource_path}').")
            signals["potential_data_loss"] = True
            return RiskLevel.HIGH, reasons, signals

        if target.potential_data_loss:
            reasons.append("Action context flags potential data loss.")
            return RiskLevel.HIGH, reasons, signals

        # Target ambiguity or unconfirmed blankness -> MEDIUM with approval required.
        missing_target = not target.control_id and not target.control_name
        if target.is_ambiguous or missing_target:
            reasons.append("Target control or window for text input is missing or ambiguous.")
            signals["requires_contextual_approval"] = True
            return RiskLevel.MEDIUM, reasons, signals

        is_confirmed_blank = (
            target.editor_is_empty is True
            or ("untitled" in title_lower and target.resource_exists is not True)
        )
        if not is_confirmed_blank:
            reasons.append("Text input destination is not confirmed blank/temporary.")
            signals["requires_contextual_approval"] = True
            return RiskLevel.MEDIUM, reasons, signals

        reasons.append("Typing into a confirmed blank/empty, unambiguous target.")
        signals["is_reversible"] = True
        return RiskLevel.MEDIUM, reasons, signals

    if tool in _CLICK_TOOLS:
        if has_external and any(kw in ctrl_name_lower for kw in _HIGH_RISK_CONTROL_KEYWORDS):
            reasons.append(f"UI click triggers external action '{target.control_name}'.")
            return RiskLevel.HIGH, reasons, signals
        if any(kw in ctrl_name_lower for kw in _HIGH_RISK_CONTROL_KEYWORDS):
            reasons.append(f"UI click targets state-changing control '{target.control_name}'.")
            return RiskLevel.HIGH, reasons, signals
        if target.is_ambiguous or (not target.control_id and not target.control_name and tool != "click_on_coordinates"):
            reasons.append("Target control for click action is missing or ambiguous.")
            signals["requires_contextual_approval"] = True
            return RiskLevel.MEDIUM, reasons, signals
        if tool == "click_on_coordinates" and not title:
            reasons.append("Coordinate click lacks verified window identity.")
            signals["requires_contextual_approval"] = True
            return RiskLevel.MEDIUM, reasons, signals
        reasons.append(f"UI click on identified non-destructive control '{target.control_name or tool}'.")
        return RiskLevel.LOW, reasons, signals

    # Default conservative classification for unknown action tools.
    if target.is_ambiguous:
        reasons.append(f"Unknown action '{tool}' with ambiguous target.")
        signals["requires_contextual_approval"] = True
        return RiskLevel.MEDIUM, reasons, signals

    reasons.append(f"Unclassified action '{tool}' treated conservatively as HIGH risk.")
    return RiskLevel.HIGH, reasons, signals


def evaluate_policy(
    risk_level: RiskLevel,
    signals: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
) -> PolicyDecision:
    """Map risk classification and contextual signals to a final policy decision."""
    cfg = (config or {}).get("risk_engine", config or {})

    if risk_level == RiskLevel.CRITICAL:
        return PolicyDecision.BLOCK

    if risk_level == RiskLevel.HIGH:
        return PolicyDecision.REQUIRE_APPROVAL

    if risk_level == RiskLevel.MEDIUM:
        require_for_ambiguous = bool(cfg.get("require_approval_for_ambiguous_medium", True))
        if require_for_ambiguous and (
            signals.get("target_ambiguous") or signals.get("requires_contextual_approval")
        ):
            return PolicyDecision.REQUIRE_APPROVAL
        return PolicyDecision.ALLOW

    return PolicyDecision.ALLOW

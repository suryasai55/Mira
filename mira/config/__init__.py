"""MIRA configuration loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "mira_config.yaml"

_DEFAULT_CONFIG: Dict[str, Any] = {
    "enable_risk_engine": False,
    "enable_memory": False,
    "enable_verification": False,
    "enable_recovery": False,
    "memory": {
        "db_path": "logs/mira_memory/memories.sqlite",
        "index_path": "logs/mira_memory/memories.faiss",
        "model_name": "all-MiniLM-L6-v2",
        "default_top_k": 3,
        "min_similarity": 0.35,
    },
    "verification": {
        "max_file_read_bytes": 262144,
    },
    "recovery": {
        "max_attempts": 2,
        "timeout_seconds": 30,
        "allowed_categories": [
            "STALE_CONTROL",
            "FOCUS_LOST",
            "INPUT_MISMATCH",
            "TOOL_ERROR",
            "PROCESS_NOT_FOUND",
            "WINDOW_NOT_FOUND",
        ],
        "strategy_retry_limits": {
            "refresh_uia_controls": 2,
            "revalidate_and_focus_window": 1,
            "inspect_ui_state_no_retype": 1,
            "retry_safe_idempotent_action": 1,
            "verify_process_exit_state": 1,
            "refresh_desktop_windows": 1,
        },
    },
    "risk_engine": {
        "approval_ttl_seconds": 120,
        "audit_log_path": "logs/mira_audit.jsonl",
        "block_critical": True,
        "require_approval_for_ambiguous_medium": True,
        "allow_listed_launch_apps": [
            "notepad",
            "notepad.exe",
            "calc",
            "calc.exe",
            "mspaint",
            "mspaint.exe",
        ],
    },
}


def load_mira_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load MIRA YAML config merged over safe defaults."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    config: Dict[str, Any] = {
        k: (v.copy() if isinstance(v, dict) else v) for k, v in _DEFAULT_CONFIG.items()
    }
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                if isinstance(value, dict) and isinstance(config.get(key), dict):
                    merged = config[key].copy()
                    merged.update(value)
                    config[key] = merged
                else:
                    config[key] = value
    return config

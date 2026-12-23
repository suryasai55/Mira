"""UFO2-to-MIRA Phase 2.1 Risk Engine adapter (feature-flagged, default OFF)."""

from __future__ import annotations

import logging
import threading
import uuid
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

from mira.config import load_mira_config
from mira.core.schemas import (
    ActionRequest,
    AuthorizationToken,
    RiskAssessment,
    TargetContext,
)
from mira.intelligence.approval_manager import ApprovalCallback, ApprovalManager
from mira.intelligence.risk_engine import RiskEngine

_lock = threading.Lock()
_override_enabled: Optional[bool] = None
_shared_engine: Optional[RiskEngine] = None
_shared_approval_manager: Optional[ApprovalManager] = None


def is_risk_engine_enabled() -> bool:
    """Return whether MIRA's Risk Engine is active (defaults to False from mira_config.yaml)."""
    if _override_enabled is not None:
        return _override_enabled
    return bool(load_mira_config().get("enable_risk_engine", False))


def set_risk_engine_runtime(
    *,
    enabled: Optional[bool] = None,
    risk_engine: Optional[RiskEngine] = None,
    approval_manager: Optional[ApprovalManager] = None,
) -> None:
    """Test/runtime hook to toggle risk engine without mutating mira_config.yaml on disk."""
    global _override_enabled, _shared_engine, _shared_approval_manager
    with _lock:
        _override_enabled = enabled
        _shared_engine = risk_engine
        _shared_approval_manager = approval_manager


def reset_risk_engine_runtime() -> None:
    """Reset runtime overrides back to YAML config defaults."""
    set_risk_engine_runtime(enabled=None, risk_engine=None, approval_manager=None)


def get_risk_engine() -> RiskEngine:
    """Return shared RiskEngine instance initialized from mira_config.yaml."""
    global _shared_engine
    with _lock:
        if _shared_engine is None:
            _shared_engine = RiskEngine(config=load_mira_config())
        return _shared_engine


def get_approval_manager(prompt_fn: Optional[ApprovalCallback] = None) -> ApprovalManager:
    """Return shared ApprovalManager bound to the shared RiskEngine."""
    global _shared_approval_manager
    with _lock:
        if _shared_approval_manager is None:
            _shared_approval_manager = ApprovalManager(
                risk_engine=get_risk_engine(),
                prompt_fn=prompt_fn,
            )
        return _shared_approval_manager


def _get_attr(obj: Any, name: str, default: str = "") -> str:
    if obj is None:
        return default
    if isinstance(obj, dict):
        val = obj.get(name, default)
    else:
        val = getattr(obj, name, default)
    return "" if val is None else str(val)


def build_target_context(
    *,
    process_name: str = "",
    window_info: Any = None,
    control_target: Any = None,
    is_ambiguous: bool = False,
    editor_is_empty: Optional[bool] = None,
    resource_path: str = "",
    resource_exists: Optional[bool] = None,
) -> TargetContext:
    """Build normalized TargetContext from UFO2 window/control target objects."""
    win_title = _get_attr(window_info, "name") or _get_attr(window_info, "title")
    ctrl_id = _get_attr(control_target, "id")
    ctrl_name = _get_attr(control_target, "name")
    ctrl_type = _get_attr(control_target, "type") or _get_attr(control_target, "control_type")
    target_kind = _get_attr(control_target, "kind")
    if hasattr(control_target, "kind") and hasattr(control_target.kind, "value"):
        target_kind = str(control_target.kind.value)
    return TargetContext(
        process_name=process_name or _get_attr(window_info, "process_name"),
        window_title=win_title,
        control_id=ctrl_id,
        control_name=ctrl_name,
        control_type=ctrl_type,
        target_kind=target_kind,
        resource_path=resource_path,
        resource_exists=resource_exists,
        editor_is_empty=editor_is_empty,
        is_ambiguous=is_ambiguous,
    )


def build_action_request(
    *,
    tool_name: str,
    arguments: Optional[Dict[str, Any]] = None,
    tool_type: str = "action",
    agent_name: str = "",
    action_id: Optional[str] = None,
    llm_suggested_status: str = "",
    target: Optional[TargetContext] = None,
) -> ActionRequest:
    """Build normalized ActionRequest from UFO2 action/command data."""
    return ActionRequest(
        action_id=action_id or str(uuid.uuid4()),
        agent_name=agent_name,
        tool_name=tool_name or "",
        tool_type=tool_type,
        arguments=dict(arguments or {}),
        target=target or TargetContext(),
        llm_suggested_status=llm_suggested_status,
    )


def assess_action(
    *,
    tool_name: str,
    arguments: Optional[Dict[str, Any]] = None,
    tool_type: str = "action",
    agent_name: str = "",
    action_id: Optional[str] = None,
    llm_suggested_status: str = "",
    target: Optional[TargetContext] = None,
) -> tuple[ActionRequest, RiskAssessment]:
    """Convenience helper building an ActionRequest and evaluating it via RiskEngine."""
    request = build_action_request(
        tool_name=tool_name,
        arguments=arguments,
        tool_type=tool_type,
        agent_name=agent_name,
        action_id=action_id,
        llm_suggested_status=llm_suggested_status,
        target=target,
    )
    assessment = get_risk_engine().assess(request)
    return request, assessment


def authorize_batch_item(
    request: ActionRequest,
    assessment: RiskAssessment,
    *,
    approved: bool,
    approved_by: str = "user",
) -> Optional[AuthorizationToken]:
    """Issue a single-use token via the shared RiskEngine."""
    return get_risk_engine().authorize(
        request, assessment, approved=approved, approved_by=approved_by
    )


# ---------------------------------------------------------------------------
# Phase 2.2 Evidence-Based Verification runtime hooks (default OFF)
# ---------------------------------------------------------------------------

_verification_override_enabled: Optional[bool] = None
_shared_verifier: Optional[Any] = None


def is_verification_enabled() -> bool:
    """Return whether MIRA's Verification Engine is active (defaults to False)."""
    if _verification_override_enabled is not None:
        return _verification_override_enabled
    return bool(load_mira_config().get("enable_verification", False))


def set_verification_runtime(
    *,
    enabled: Optional[bool] = None,
    verifier: Optional[Any] = None,
) -> None:
    """Test/runtime hook to toggle verification without mutating mira_config.yaml."""
    global _verification_override_enabled, _shared_verifier
    with _lock:
        _verification_override_enabled = enabled
        _shared_verifier = verifier


def reset_verification_runtime() -> None:
    """Reset verification runtime overrides back to YAML config defaults."""
    set_verification_runtime(enabled=None, verifier=None)


def get_verifier():
    """Return shared Verifier instance initialized from mira_config.yaml."""
    global _shared_verifier
    with _lock:
        if _shared_verifier is None:
            from mira.verification.evidence_collector import EvidenceCollector
            from mira.verification.verifier import Verifier

            cfg = load_mira_config().get("verification", {})
            collector = EvidenceCollector(
                max_file_read_bytes=int(cfg.get("max_file_read_bytes", 262_144))
            )
            _shared_verifier = Verifier(evidence_collector=collector)
        return _shared_verifier


def verify_action(
    *,
    tool_name: str,
    arguments: Optional[Dict[str, Any]] = None,
    tool_type: str = "action",
    agent_name: str = "",
    action_id: Optional[str] = None,
    target: Optional[TargetContext] = None,
    execution_result: Any = None,
    action_started_at: Optional[float] = None,
    screenshot_path: str = "",
):
    """Run deterministic post-action verification and return a VerificationResult."""
    request = build_action_request(
        tool_name=tool_name,
        arguments=arguments,
        tool_type=tool_type,
        agent_name=agent_name,
        action_id=action_id,
        target=target,
    )
    return get_verifier().verify(
        request=request,
        target=request.target,
        execution_result=execution_result,
        action_started_at=action_started_at,
        screenshot_path=screenshot_path,
    )


# ---------------------------------------------------------------------------
# Phase 2.3 Contextual Long-Term Memory runtime hooks (default OFF)
# ---------------------------------------------------------------------------

_memory_override_enabled: Optional[bool] = None
_shared_memory_manager: Optional[Any] = None


def is_memory_enabled() -> bool:
    """Return whether MIRA's Contextual Long-Term Memory is active (defaults to False)."""
    if _memory_override_enabled is not None:
        return _memory_override_enabled
    return bool(load_mira_config().get("enable_memory", False))


def set_memory_runtime(
    *,
    enabled: Optional[bool] = None,
    memory_manager: Optional[Any] = None,
) -> None:
    """Test/runtime hook to toggle long-term memory without mutating mira_config.yaml."""
    global _memory_override_enabled, _shared_memory_manager
    with _lock:
        _memory_override_enabled = enabled
        _shared_memory_manager = memory_manager


def reset_memory_runtime() -> None:
    """Reset memory runtime overrides back to YAML config defaults."""
    set_memory_runtime(enabled=None, memory_manager=None)


def get_memory_manager():
    """Return shared MemoryManager initialized from mira_config.yaml."""
    global _shared_memory_manager
    with _lock:
        if _shared_memory_manager is None:
            from mira.memory.memory_manager import MemoryManager

            cfg = load_mira_config().get("memory", {})
            _shared_memory_manager = MemoryManager(
                db_path=cfg.get("db_path", "logs/mira_memory/memories.sqlite"),
                index_path=cfg.get("index_path", "logs/mira_memory/memories.faiss"),
                model_name=cfg.get("model_name", "all-MiniLM-L6-v2"),
                default_top_k=int(cfg.get("default_top_k", 3)),
                min_similarity=float(cfg.get("min_similarity", 0.35)),
            )
        return _shared_memory_manager


def retrieve_memories_for_prompt(
    *,
    query: str,
    app_context: str = "",
    top_k: Optional[int] = None,
) -> list[str]:
    """Retrieve and format verified long-term memories safely (never crashes UFO2)."""
    try:
        mgr = get_memory_manager()
        items = mgr.retrieve(query, app_context=app_context, top_k=top_k)
        return mgr.format_for_planner(items)
    except Exception as exc:
        logger.warning("MIRA memory retrieval failed safely (continuing without memory): %s", exc)
        return []


def record_verified_memory(
    *,
    task_description: str,
    app_context: str,
    verified_outcome: str,
    execution_summary: str,
    execution_succeeded: bool,
    authorized: bool,
    verification_result: Any,
    expected_action_id: Optional[str] = None,
    action_started_at: Optional[float] = None,
    provenance: str = "ufo_app_agent",
    metadata: Optional[Dict[str, Any]] = None,
):
    """Evaluate and persist an experience safely (never crashes UFO2)."""
    try:
        from mira.memory.models import MemoryCategory, MemoryWriteCandidate

        candidate = MemoryWriteCandidate(
            task_description=task_description,
            task_category=MemoryCategory.EPISODIC,
            app_context=app_context,
            verified_outcome=verified_outcome,
            execution_summary=execution_summary,
            execution_succeeded=execution_succeeded,
            authorized=authorized,
            verification_result=verification_result,
            expected_action_id=expected_action_id,
            action_started_at=action_started_at,
            provenance=provenance,
            metadata=dict(metadata or {}),
        )
        return get_memory_manager().store_verified_experience(candidate)
    except Exception as exc:
        logger.warning("MIRA memory write failed safely (continuing normally): %s", exc)
        return None


# ---------------------------------------------------------------------------
# Phase 2.4 Bounded Recovery runtime hooks (default OFF)
# ---------------------------------------------------------------------------

_recovery_override_enabled: Optional[bool] = None
_shared_recovery_manager: Optional[Any] = None


def is_recovery_enabled() -> bool:
    """Return whether MIRA's Bounded Recovery Engine is active (defaults to False)."""
    if _recovery_override_enabled is not None:
        return _recovery_override_enabled
    return bool(load_mira_config().get("enable_recovery", False))


def set_recovery_runtime(
    *,
    enabled: Optional[bool] = None,
    recovery_manager: Optional[Any] = None,
) -> None:
    """Test/runtime hook to toggle bounded recovery without mutating mira_config.yaml."""
    global _recovery_override_enabled, _shared_recovery_manager
    with _lock:
        _recovery_override_enabled = enabled
        _shared_recovery_manager = recovery_manager


def reset_recovery_runtime() -> None:
    """Reset recovery runtime overrides back to YAML config defaults."""
    set_recovery_runtime(enabled=None, recovery_manager=None)


def get_recovery_manager():
    """Return shared RecoveryManager initialized from validated mira_config.yaml."""
    global _shared_recovery_manager
    with _lock:
        if _shared_recovery_manager is None:
            from mira.recovery.models import RecoveryConfig
            from mira.recovery.recovery_manager import RecoveryManager

            raw_cfg = load_mira_config().get("recovery", {}) or {}
            rec_cfg = RecoveryConfig(**raw_cfg)
            _shared_recovery_manager = RecoveryManager(
                risk_engine=get_risk_engine(),
                verifier=get_verifier(),
                config=rec_cfg,
            )
        return _shared_recovery_manager


def attempt_recovery(
    *,
    original_request: ActionRequest,
    original_verification: Any,
    execution_result: Any = None,
    error_text: str = "",
    executor_fn: Optional[Any] = None,
    approval_callback: Optional[Any] = None,
    is_recovery_action: bool = False,
):
    """Run bounded, risk-gated, verified recovery safely (never crashes UFO2)."""
    try:
        mgr = get_recovery_manager()
        return mgr.recover(
            original_request=original_request,
            original_verification=original_verification,
            execution_result=execution_result,
            error_text=error_text,
            executor_fn=executor_fn,
            approval_callback=approval_callback,
            is_recovery_action=is_recovery_action,
        )
    except Exception as exc:
        logger.warning("MIRA recovery failed safely (stopping recovery): %s", exc)
        return None


async def attempt_recovery_async(
    *,
    original_request: ActionRequest,
    original_verification: Any,
    execution_result: Any = None,
    error_text: str = "",
    command_dispatcher: Optional[Any] = None,
    expected_handle: Optional[int] = None,
    executor_fn: Optional[Any] = None,
    approval_callback: Optional[Any] = None,
    is_recovery_action: bool = False,
    window_provider: Optional[Any] = None,
    process_provider: Optional[Any] = None,
):
    """Run async bounded recovery wired to UFO2's CommandDispatcher via UFORecoveryExecutor."""
    try:
        from mira.recovery.ufo_executor import UFORecoveryExecutor

        mgr = get_recovery_manager()
        resolved_executor = executor_fn
        if resolved_executor is None and command_dispatcher is not None:
            adapter = UFORecoveryExecutor(
                command_dispatcher,
                window_provider=window_provider,
                process_provider=process_provider,
                expected_handle=expected_handle,
                timeout_seconds=min(float(mgr.policy.config.timeout_seconds), 15.0),
            )
            resolved_executor = adapter.execute_async
        return await mgr.recover_async(
            original_request=original_request,
            original_verification=original_verification,
            execution_result=execution_result,
            error_text=error_text,
            executor_fn=resolved_executor,
            approval_callback=approval_callback,
            is_recovery_action=is_recovery_action,
        )
    except Exception as exc:
        logger.warning("MIRA async recovery failed safely (stopping recovery): %s", exc)
        return None

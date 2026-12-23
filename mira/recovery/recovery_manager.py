"""Central bounded RecoveryManager coordinator for MIRA Phase 2.4."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from mira.core.schemas import (
    ActionRequest,
    AuthorizationToken,
    PolicyDecision,
    RiskAssessment,
)
from mira.intelligence.risk_engine import PolicyViolationError, RiskEngine
from mira.recovery.failure_classifier import FailureClassifier
from mira.recovery.models import (
    FailureCategory,
    RecoveryAttemptRecord,
    RecoveryConfig,
    RecoveryDecision,
    RecoveryResult,
)
from mira.recovery.recovery_policy import RecoveryPolicy
from mira.recovery.strategy_registry import RecoveryStrategyRegistry
from mira.safety.audit_logger import AuditLogger
from mira.verification.schemas import VerificationResult, VerificationStatus
from mira.verification.verifier import Verifier

logger = logging.getLogger(__name__)

ApprovalCallback = Callable[[ActionRequest, RiskAssessment], bool]
RecoveryExecutor = Callable[[ActionRequest, AuthorizationToken], Any]


class RecoveryManager:
    """
    Evidence-driven bounded recovery coordinator.

    Every recovery action is:
    - deterministically selected from RecoveryStrategyRegistry (no LLM commands),
    - reassessed through RiskEngine with a fresh action-bound single-use token,
    - freshly verified via Verifier after execution,
    - capped at <= 2 attempts per original action, and
    - recorded in AuditLogger.
    """

    def __init__(
        self,
        *,
        risk_engine: RiskEngine,
        verifier: Verifier,
        audit_logger: Optional[AuditLogger] = None,
        classifier: Optional[FailureClassifier] = None,
        registry: Optional[RecoveryStrategyRegistry] = None,
        policy: Optional[RecoveryPolicy] = None,
        config: Optional[RecoveryConfig] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.risk_engine = risk_engine
        self.verifier = verifier
        self.audit_logger = audit_logger or risk_engine.audit_logger
        self.classifier = classifier or FailureClassifier()
        self.registry = registry or RecoveryStrategyRegistry()
        self.policy = policy or RecoveryPolicy(config=config)
        self._clock = clock
        self._lock = threading.Lock()
        self._attempts_by_action: Dict[str, int] = {}

    def _get_attempts_used(self, action_id: str) -> int:
        with self._lock:
            return self._attempts_by_action.get(action_id, 0)

    def _increment_attempts(self, action_id: str) -> int:
        with self._lock:
            new_val = self._attempts_by_action.get(action_id, 0) + 1
            self._attempts_by_action[action_id] = new_val
            return new_val

    def _audit_recovery(
        self,
        *,
        action_id: str,
        tool_name: str,
        risk_level: str,
        decision: RecoveryDecision,
        reason: str,
        target_identity: Dict[str, Any],
        approval_decision: str = "NOT_REQUIRED",
        authorization_result: str = "",
        agent_name: str = "",
        arguments: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.audit_logger.record(
            action_id=action_id,
            agent_name=agent_name,
            tool_name=tool_name,
            risk_level=risk_level,
            reasons=[reason],
            target_identity=target_identity,
            approval_decision=approval_decision,
            authorization_result=authorization_result,
            policy_outcome=f"RECOVERY:{decision.value}",
            arguments=arguments,
        )

    def recover(
        self,
        *,
        original_request: ActionRequest,
        original_verification: Optional[VerificationResult],
        execution_result: Any = None,
        error_text: str = "",
        executor_fn: Optional[RecoveryExecutor] = None,
        approval_callback: Optional[ApprovalCallback] = None,
        is_recovery_action: bool = False,
    ) -> RecoveryResult:
        """Attempt bounded, risk-gated, verified recovery for a failed action."""
        started_at = self._clock()
        max_attempts = self.policy.max_attempts

        # 0. Successful verified original actions never trigger recovery.
        if (
            original_verification is not None
            and original_verification.verification_status == VerificationStatus.VERIFIED_SUCCESS
            and not original_verification.contradictions
        ):
            return RecoveryResult(
                recovered=True,
                decision=RecoveryDecision.STOP_NOT_NEEDED,
                attempts_used=0,
                max_attempts=max_attempts,
                reason="Original action already verified successfully.",
                original_verification=original_verification,
                final_verification=original_verification,
                memory_eligible=True,
            )

        # 1. Prevent recursive recovery unconditionally.
        if is_recovery_action:
            self._audit_recovery(
                action_id=original_request.action_id,
                tool_name=original_request.tool_name,
                risk_level="N/A",
                decision=RecoveryDecision.STOP_NON_RECOVERABLE,
                reason="Recursive recovery attempt blocked.",
                target_identity=original_request.target.identity_dict(),
                agent_name=original_request.agent_name,
            )
            return RecoveryResult(
                recovered=False,
                decision=RecoveryDecision.STOP_NON_RECOVERABLE,
                attempts_used=0,
                max_attempts=max_attempts,
                reason="Recursive recovery is forbidden.",
                original_verification=original_verification,
                memory_eligible=False,
            )

        current_vr = original_verification
        current_exec = execution_result
        current_err = error_text
        records: List[RecoveryAttemptRecord] = []
        strategy_counts: Dict[str, int] = {}
        final_decision = RecoveryDecision.STOP_NO_STRATEGY
        final_reason = ""
        last_category: Optional[FailureCategory] = None

        while True:
            category, diag_reason = self.classifier.classify(
                request=original_request,
                verification_result=current_vr,
                execution_result=current_exec,
                error_text=current_err,
            )
            last_category = category
            attempts_used = self._get_attempts_used(original_request.action_id)
            elapsed = self._clock() - started_at

            spec = self.registry.get_strategy(category)
            strat_name = spec.strategy_name if spec else ""
            strat_used = strategy_counts.get(strat_name, 0)

            permitted, pol_decision, pol_reason = self.policy.evaluate(
                request=original_request,
                category=category,
                attempts_used=attempts_used,
                elapsed_seconds=elapsed,
                is_recovery_action=False,
                strategy_name=strat_name,
                strategy_attempts_used=strat_used,
            )
            if not permitted:
                final_decision = pol_decision
                final_reason = f"{diag_reason} | {pol_reason}"
                self._audit_recovery(
                    action_id=original_request.action_id,
                    tool_name=original_request.tool_name,
                    risk_level="N/A",
                    decision=pol_decision,
                    reason=final_reason,
                    target_identity=original_request.target.identity_dict(),
                    agent_name=original_request.agent_name,
                )
                break

            plan = self.registry.build_plan(
                original_request=original_request,
                category=category,
                attempt_number=attempts_used + 1,
            )
            if plan is None:
                final_decision = RecoveryDecision.STOP_NO_STRATEGY
                final_reason = f"No safe recovery strategy available for {category.value}."
                self._audit_recovery(
                    action_id=original_request.action_id,
                    tool_name=original_request.tool_name,
                    risk_level="N/A",
                    decision=final_decision,
                    reason=final_reason,
                    target_identity=original_request.target.identity_dict(),
                    agent_name=original_request.agent_name,
                )
                break

            recovery_req = ActionRequest(
                action_id=f"rec-{original_request.action_id}-{plan.attempt_number}-{uuid.uuid4().hex[:8]}",
                agent_name=original_request.agent_name,
                tool_name=plan.proposed_tool_name,
                tool_type="action",
                arguments=dict(plan.proposed_arguments),
                target=plan.target.model_copy(deep=True),
            )

            # Reassess risk for the exact recovery action (never downgrade or bypass).
            assessment = self.risk_engine.assess(recovery_req)
            attempt_rec = RecoveryAttemptRecord(
                attempt_number=plan.attempt_number,
                original_action_id=original_request.action_id,
                failure_category=category,
                strategy_name=plan.strategy_name,
                recovery_action_id=recovery_req.action_id,
                proposed_tool_name=recovery_req.tool_name,
                risk_level=assessment.risk_level.value,
                policy_decision=assessment.decision.value,
                decision=RecoveryDecision.RECOVER,
                reason=plan.rationale,
            )

            if assessment.decision == PolicyDecision.BLOCK:
                attempt_rec.decision = RecoveryDecision.STOP_POLICY_DENIED
                attempt_rec.reason = "RiskEngine blocked proposed recovery action."
                records.append(attempt_rec)
                final_decision = RecoveryDecision.STOP_POLICY_DENIED
                final_reason = attempt_rec.reason
                self._audit_recovery(
                    action_id=recovery_req.action_id,
                    tool_name=recovery_req.tool_name,
                    risk_level=assessment.risk_level.value,
                    decision=final_decision,
                    reason=final_reason,
                    target_identity=recovery_req.target.identity_dict(),
                    authorization_result="BLOCKED",
                    agent_name=recovery_req.agent_name,
                    arguments=recovery_req.arguments,
                )
                break

            approved = True
            approval_label = "POLICY_AUTO"
            if assessment.requires_approval:
                if approval_callback is None:
                    approved = False
                    approval_label = "DENIED_NO_CALLBACK"
                else:
                    approved = bool(approval_callback(recovery_req, assessment))
                    approval_label = "APPROVED" if approved else "REJECTED"

            try:
                token = self.risk_engine.authorize(
                    recovery_req,
                    assessment,
                    approved=approved,
                    approved_by="user" if assessment.requires_approval else "policy_auto",
                )
            except PolicyViolationError as exc:
                attempt_rec.decision = RecoveryDecision.STOP_POLICY_DENIED
                attempt_rec.reason = str(exc)
                records.append(attempt_rec)
                final_decision = RecoveryDecision.STOP_POLICY_DENIED
                final_reason = str(exc)
                break

            if token is None:
                attempt_rec.decision = RecoveryDecision.STOP_POLICY_DENIED
                attempt_rec.reason = "Approval required and denied for recovery action."
                records.append(attempt_rec)
                final_decision = RecoveryDecision.STOP_POLICY_DENIED
                final_reason = attempt_rec.reason
                self._audit_recovery(
                    action_id=recovery_req.action_id,
                    tool_name=recovery_req.tool_name,
                    risk_level=assessment.risk_level.value,
                    decision=final_decision,
                    reason=final_reason,
                    target_identity=recovery_req.target.identity_dict(),
                    approval_decision=approval_label,
                    authorization_result="DENIED",
                    agent_name=recovery_req.agent_name,
                    arguments=recovery_req.arguments,
                )
                break

            # Consume single-use action-bound token before executing (rejects expired/modified/reused).
            try:
                self.risk_engine.verify_and_consume(recovery_req, token)
            except PolicyViolationError as exc:
                attempt_rec.decision = RecoveryDecision.STOP_POLICY_DENIED
                attempt_rec.reason = f"Recovery token validation failed: {exc}"
                records.append(attempt_rec)
                final_decision = RecoveryDecision.STOP_POLICY_DENIED
                final_reason = attempt_rec.reason
                self._audit_recovery(
                    action_id=recovery_req.action_id,
                    tool_name=recovery_req.tool_name,
                    risk_level=assessment.risk_level.value,
                    decision=final_decision,
                    reason=final_reason,
                    target_identity=recovery_req.target.identity_dict(),
                    approval_decision=approval_label,
                    authorization_result="TOKEN_INVALID",
                    agent_name=recovery_req.agent_name,
                    arguments=recovery_req.arguments,
                )
                break

            if executor_fn is None:
                final_decision = RecoveryDecision.STOP_NO_STRATEGY
                final_reason = "No recovery executor callback provided."
                attempt_rec.decision = final_decision
                attempt_rec.reason = final_reason
                records.append(attempt_rec)
                break

            attempt_rec.authorized = True
            self._increment_attempts(original_request.action_id)
            strategy_counts[plan.strategy_name] = strategy_counts.get(plan.strategy_name, 0) + 1

            attempt_started = self._clock()
            try:
                rec_exec = executor_fn(recovery_req, token)
                rec_err = ""
                attempt_rec.executed = True
            except Exception as exc:
                rec_exec = None
                rec_err = str(exc)
                attempt_rec.executed = False
                attempt_rec.reason = f"Recovery execution error: {exc}"

            # Fresh verification is mandatory after every recovery attempt.
            rec_vr = self.verifier.verify(
                request=recovery_req,
                target=recovery_req.target,
                execution_result=rec_exec,
                action_started_at=attempt_started,
            )
            attempt_rec.verification_status = rec_vr.verification_status.value
            records.append(attempt_rec)

            self._audit_recovery(
                action_id=recovery_req.action_id,
                tool_name=recovery_req.tool_name,
                risk_level=assessment.risk_level.value,
                decision=RecoveryDecision.RECOVER,
                reason=f"Executed {plan.strategy_name} -> {rec_vr.verification_status.value}",
                target_identity=recovery_req.target.identity_dict(),
                approval_decision=approval_label,
                authorization_result="CONSUMED",
                agent_name=recovery_req.agent_name,
                arguments=recovery_req.arguments,
            )

            current_vr = rec_vr
            current_exec = rec_exec
            current_err = rec_err

            if (
                rec_vr.verification_status == VerificationStatus.VERIFIED_SUCCESS
                and not rec_vr.contradictions
                and rec_vr.confidence >= 0.7
            ):
                # Read-only inspect strategies for INPUT_MISMATCH/PROCESS_NOT_FOUND do NOT mean
                # the original action itself succeeded — only that state was safely inspected.
                if category in (FailureCategory.INPUT_MISMATCH, FailureCategory.PROCESS_NOT_FOUND):
                    return RecoveryResult(
                        recovered=False,
                        decision=RecoveryDecision.STOP_NON_RECOVERABLE,
                        failure_category=category,
                        attempts_used=self._get_attempts_used(original_request.action_id),
                        max_attempts=max_attempts,
                        reason=f"Safely inspected UI/process state for {category.value}; original action not blindly retried.",
                        original_verification=original_verification,
                        final_verification=rec_vr,
                        attempts=records,
                        memory_eligible=False,
                    )
                return RecoveryResult(
                    recovered=True,
                    decision=RecoveryDecision.RECOVER,
                    failure_category=category,
                    attempts_used=self._get_attempts_used(original_request.action_id),
                    max_attempts=max_attempts,
                    reason=f"Recovery strategy '{plan.strategy_name}' verified successfully.",
                    original_verification=original_verification,
                    final_verification=rec_vr,
                    attempts=records,
                    memory_eligible=True,
                )

        return RecoveryResult(
            recovered=False,
            decision=final_decision,
            failure_category=last_category,
            attempts_used=self._get_attempts_used(original_request.action_id),
            max_attempts=max_attempts,
            reason=final_reason,
            original_verification=original_verification,
            final_verification=current_vr,
            attempts=records,
            memory_eligible=False,
        )

    async def recover_async(
        self,
        *,
        original_request: ActionRequest,
        original_verification: Optional[VerificationResult],
        execution_result: Any = None,
        error_text: str = "",
        executor_fn: Optional[RecoveryExecutor] = None,
        approval_callback: Optional[ApprovalCallback] = None,
        is_recovery_action: bool = False,
    ) -> RecoveryResult:
        """Async variant of recover() supporting awaitable UFO2 CommandDispatcher executors."""
        import inspect

        started_at = self._clock()
        max_attempts = self.policy.max_attempts

        if (
            original_verification is not None
            and original_verification.verification_status == VerificationStatus.VERIFIED_SUCCESS
            and not original_verification.contradictions
        ):
            return RecoveryResult(
                recovered=True,
                decision=RecoveryDecision.STOP_NOT_NEEDED,
                attempts_used=0,
                max_attempts=max_attempts,
                reason="Original action already verified successfully.",
                original_verification=original_verification,
                final_verification=original_verification,
                memory_eligible=True,
            )

        if is_recovery_action:
            self._audit_recovery(
                action_id=original_request.action_id,
                tool_name=original_request.tool_name,
                risk_level="N/A",
                decision=RecoveryDecision.STOP_NON_RECOVERABLE,
                reason="Recursive recovery attempt blocked.",
                target_identity=original_request.target.identity_dict(),
                agent_name=original_request.agent_name,
            )
            return RecoveryResult(
                recovered=False,
                decision=RecoveryDecision.STOP_NON_RECOVERABLE,
                attempts_used=0,
                max_attempts=max_attempts,
                reason="Recursive recovery is forbidden.",
                original_verification=original_verification,
                memory_eligible=False,
            )

        current_vr = original_verification
        current_exec = execution_result
        current_err = error_text
        records: List[RecoveryAttemptRecord] = []
        strategy_counts: Dict[str, int] = {}
        final_decision = RecoveryDecision.STOP_NO_STRATEGY
        final_reason = ""
        last_category: Optional[FailureCategory] = None

        while True:
            category, diag_reason = self.classifier.classify(
                request=original_request,
                verification_result=current_vr,
                execution_result=current_exec,
                error_text=current_err,
            )
            last_category = category
            attempts_used = self._get_attempts_used(original_request.action_id)
            elapsed = self._clock() - started_at

            spec = self.registry.get_strategy(category)
            strat_name = spec.strategy_name if spec else ""
            strat_used = strategy_counts.get(strat_name, 0)

            permitted, pol_decision, pol_reason = self.policy.evaluate(
                request=original_request,
                category=category,
                attempts_used=attempts_used,
                elapsed_seconds=elapsed,
                is_recovery_action=False,
                strategy_name=strat_name,
                strategy_attempts_used=strat_used,
            )
            if not permitted:
                final_decision = pol_decision
                final_reason = f"{diag_reason} | {pol_reason}"
                self._audit_recovery(
                    action_id=original_request.action_id,
                    tool_name=original_request.tool_name,
                    risk_level="N/A",
                    decision=pol_decision,
                    reason=final_reason,
                    target_identity=original_request.target.identity_dict(),
                    agent_name=original_request.agent_name,
                )
                break

            plan = self.registry.build_plan(
                original_request=original_request,
                category=category,
                attempt_number=attempts_used + 1,
            )
            if plan is None:
                final_decision = RecoveryDecision.STOP_NO_STRATEGY
                final_reason = f"No safe recovery strategy available for {category.value}."
                self._audit_recovery(
                    action_id=original_request.action_id,
                    tool_name=original_request.tool_name,
                    risk_level="N/A",
                    decision=final_decision,
                    reason=final_reason,
                    target_identity=original_request.target.identity_dict(),
                    agent_name=original_request.agent_name,
                )
                break

            recovery_req = ActionRequest(
                action_id=f"rec-{original_request.action_id}-{plan.attempt_number}-{uuid.uuid4().hex[:8]}",
                agent_name=original_request.agent_name,
                tool_name=plan.proposed_tool_name,
                tool_type="action",
                arguments=dict(plan.proposed_arguments),
                target=plan.target.model_copy(deep=True),
            )

            assessment = self.risk_engine.assess(recovery_req)
            attempt_rec = RecoveryAttemptRecord(
                attempt_number=plan.attempt_number,
                original_action_id=original_request.action_id,
                failure_category=category,
                strategy_name=plan.strategy_name,
                recovery_action_id=recovery_req.action_id,
                proposed_tool_name=recovery_req.tool_name,
                risk_level=assessment.risk_level.value,
                policy_decision=assessment.decision.value,
                decision=RecoveryDecision.RECOVER,
                reason=plan.rationale,
            )

            if assessment.decision == PolicyDecision.BLOCK:
                attempt_rec.decision = RecoveryDecision.STOP_POLICY_DENIED
                attempt_rec.reason = "RiskEngine blocked proposed recovery action."
                records.append(attempt_rec)
                final_decision = RecoveryDecision.STOP_POLICY_DENIED
                final_reason = attempt_rec.reason
                self._audit_recovery(
                    action_id=recovery_req.action_id,
                    tool_name=recovery_req.tool_name,
                    risk_level=assessment.risk_level.value,
                    decision=final_decision,
                    reason=final_reason,
                    target_identity=recovery_req.target.identity_dict(),
                    authorization_result="BLOCKED",
                    agent_name=recovery_req.agent_name,
                    arguments=recovery_req.arguments,
                )
                break

            approved = True
            approval_label = "POLICY_AUTO"
            if assessment.requires_approval:
                if approval_callback is None:
                    approved = False
                    approval_label = "DENIED_NO_CALLBACK"
                else:
                    approved = bool(approval_callback(recovery_req, assessment))
                    approval_label = "APPROVED" if approved else "REJECTED"

            try:
                token = self.risk_engine.authorize(
                    recovery_req,
                    assessment,
                    approved=approved,
                    approved_by="user" if assessment.requires_approval else "policy_auto",
                )
            except PolicyViolationError as exc:
                attempt_rec.decision = RecoveryDecision.STOP_POLICY_DENIED
                attempt_rec.reason = str(exc)
                records.append(attempt_rec)
                final_decision = RecoveryDecision.STOP_POLICY_DENIED
                final_reason = str(exc)
                break

            if token is None:
                attempt_rec.decision = RecoveryDecision.STOP_POLICY_DENIED
                attempt_rec.reason = "Approval required and denied for recovery action."
                records.append(attempt_rec)
                final_decision = RecoveryDecision.STOP_POLICY_DENIED
                final_reason = attempt_rec.reason
                self._audit_recovery(
                    action_id=recovery_req.action_id,
                    tool_name=recovery_req.tool_name,
                    risk_level=assessment.risk_level.value,
                    decision=final_decision,
                    reason=final_reason,
                    target_identity=recovery_req.target.identity_dict(),
                    approval_decision=approval_label,
                    authorization_result="DENIED",
                    agent_name=recovery_req.agent_name,
                    arguments=recovery_req.arguments,
                )
                break

            try:
                self.risk_engine.verify_and_consume(recovery_req, token)
            except PolicyViolationError as exc:
                attempt_rec.decision = RecoveryDecision.STOP_POLICY_DENIED
                attempt_rec.reason = f"Recovery token validation failed: {exc}"
                records.append(attempt_rec)
                final_decision = RecoveryDecision.STOP_POLICY_DENIED
                final_reason = attempt_rec.reason
                self._audit_recovery(
                    action_id=recovery_req.action_id,
                    tool_name=recovery_req.tool_name,
                    risk_level=assessment.risk_level.value,
                    decision=final_decision,
                    reason=final_reason,
                    target_identity=recovery_req.target.identity_dict(),
                    approval_decision=approval_label,
                    authorization_result="TOKEN_INVALID",
                    agent_name=recovery_req.agent_name,
                    arguments=recovery_req.arguments,
                )
                break

            if executor_fn is None:
                final_decision = RecoveryDecision.STOP_NO_STRATEGY
                final_reason = "No recovery executor callback provided."
                attempt_rec.decision = final_decision
                attempt_rec.reason = final_reason
                records.append(attempt_rec)
                break

            attempt_rec.authorized = True
            self._increment_attempts(original_request.action_id)
            strategy_counts[plan.strategy_name] = strategy_counts.get(plan.strategy_name, 0) + 1

            attempt_started = self._clock()
            try:
                maybe = executor_fn(recovery_req, token)
                rec_exec = await maybe if inspect.isawaitable(maybe) else maybe
                rec_err = ""
                attempt_rec.executed = True
            except Exception as exc:
                rec_exec = None
                rec_err = str(exc)
                attempt_rec.executed = False
                attempt_rec.reason = f"Recovery execution error: {exc}"

            rec_vr = self.verifier.verify(
                request=recovery_req,
                target=recovery_req.target,
                execution_result=rec_exec,
                action_started_at=attempt_started,
            )
            attempt_rec.verification_status = rec_vr.verification_status.value
            records.append(attempt_rec)

            self._audit_recovery(
                action_id=recovery_req.action_id,
                tool_name=recovery_req.tool_name,
                risk_level=assessment.risk_level.value,
                decision=RecoveryDecision.RECOVER,
                reason=f"Executed {plan.strategy_name} -> {rec_vr.verification_status.value}",
                target_identity=recovery_req.target.identity_dict(),
                approval_decision=approval_label,
                authorization_result="CONSUMED",
                agent_name=recovery_req.agent_name,
                arguments=recovery_req.arguments,
            )

            current_vr = rec_vr
            current_exec = rec_exec
            current_err = rec_err

            if (
                rec_vr.verification_status == VerificationStatus.VERIFIED_SUCCESS
                and not rec_vr.contradictions
                and rec_vr.confidence >= 0.7
            ):
                if category in (FailureCategory.INPUT_MISMATCH, FailureCategory.PROCESS_NOT_FOUND):
                    return RecoveryResult(
                        recovered=False,
                        decision=RecoveryDecision.STOP_NON_RECOVERABLE,
                        failure_category=category,
                        attempts_used=self._get_attempts_used(original_request.action_id),
                        max_attempts=max_attempts,
                        reason=f"Safely inspected UI/process state for {category.value}; original action not blindly retried.",
                        original_verification=original_verification,
                        final_verification=rec_vr,
                        attempts=records,
                        memory_eligible=False,
                    )
                return RecoveryResult(
                    recovered=True,
                    decision=RecoveryDecision.RECOVER,
                    failure_category=category,
                    attempts_used=self._get_attempts_used(original_request.action_id),
                    max_attempts=max_attempts,
                    reason=f"Recovery strategy '{plan.strategy_name}' verified successfully.",
                    original_verification=original_verification,
                    final_verification=rec_vr,
                    attempts=records,
                    memory_eligible=True,
                )

        return RecoveryResult(
            recovered=False,
            decision=final_decision,
            failure_category=last_category,
            attempts_used=self._get_attempts_used(original_request.action_id),
            max_attempts=max_attempts,
            reason=final_reason,
            original_verification=original_verification,
            final_verification=current_vr,
            attempts=records,
            memory_eligible=False,
        )

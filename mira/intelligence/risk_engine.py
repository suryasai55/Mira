"""Deterministic Risk Engine with action-bound, single-use authorization tokens."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
import uuid
from typing import Any, Callable, Dict, Optional

from mira.core.schemas import (
    ActionRequest,
    AuthorizationToken,
    PolicyDecision,
    RiskAssessment,
    RiskLevel,
)
from mira.safety.audit_logger import AuditLogger
from mira.safety.policy import classify_action, evaluate_policy


class PolicyViolationError(PermissionError):
    """Raised when policy blocks an action or rejects an authorization token."""


def _canonicalize(value: Any) -> Any:
    """Recursively normalize objects for deterministic JSON hashing."""
    if isinstance(value, dict):
        return {str(k): _canonicalize(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def canonical_action_digest(request: ActionRequest) -> str:
    """Compute SHA-256 digest binding tool identity, canonical args, and target identity."""
    payload = {
        "tool_name": request.tool_name.strip().lower(),
        "tool_type": request.tool_type.strip().lower(),
        "arguments": _canonicalize(request.arguments or {}),
        "target_identity": _canonicalize(request.target.identity_dict()),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class RiskEngine:
    """
    Central deterministic policy gate and single-use authorization issuer/verifier.

    CRITICAL actions are blocked unconditionally by default and cannot receive tokens.
    Tokens are HMAC-signed with an ephemeral per-instance CSPRNG key and tracked
    server-side by unique nonce so copies cannot be replayed.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        audit_logger: Optional[AuditLogger] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config or {}
        risk_cfg = self.config.get("risk_engine", self.config)
        self.approval_ttl_seconds = float(risk_cfg.get("approval_ttl_seconds", 120))
        self.audit_logger = audit_logger or AuditLogger(
            risk_cfg.get("audit_log_path", "logs/mira_audit.jsonl")
        )
        self._clock = clock
        self._signing_key = secrets.token_bytes(32)
        self._lock = threading.Lock()
        self._token_store: Dict[str, Dict[str, Any]] = {}

    def _sign(self, token_id: str, nonce: str, action_digest: str, risk_level: str, issued_at: float, expires_at: float, approved_by: str) -> str:
        msg = f"{token_id}|{nonce}|{action_digest}|{risk_level}|{issued_at:.6f}|{expires_at:.6f}|{approved_by}".encode("utf-8")
        return hmac.new(self._signing_key, msg, hashlib.sha256).hexdigest()

    def assess(self, request: ActionRequest) -> RiskAssessment:
        """Deterministically assess risk level and policy decision for an action."""
        risk_level, reasons, signals = classify_action(request, self.config)
        decision = evaluate_policy(risk_level, signals, self.config)
        digest = canonical_action_digest(request)
        target_summary = ", ".join(
            f"{k}={v}" for k, v in request.target.identity_dict().items() if v
        )
        assessment = RiskAssessment(
            action_id=request.action_id,
            action_digest=digest,
            risk_level=risk_level,
            decision=decision,
            requires_approval=(decision == PolicyDecision.REQUIRE_APPROVAL),
            reasons=reasons,
            signals=signals,
            target_summary=target_summary or "(unspecified target)",
        )
        return assessment

    def evaluate_policy(self, assessment: RiskAssessment) -> PolicyDecision:
        """Return the enforced PolicyDecision for a RiskAssessment."""
        return assessment.decision

    def authorize(
        self,
        request: ActionRequest,
        assessment: RiskAssessment,
        *,
        approved: bool,
        approved_by: str = "user",
        ttl_seconds: Optional[float] = None,
    ) -> Optional[AuthorizationToken]:
        """
        Issue a single-use token if policy allows and approval is granted.

        Raises PolicyViolationError for CRITICAL / BLOCK assessments.
        Returns None (and logs rejection) when approved is False.
        """
        expected_digest = canonical_action_digest(request)
        if not hmac.compare_digest(expected_digest, assessment.action_digest):
            self.audit_logger.record(
                action_id=request.action_id,
                action_digest=expected_digest,
                agent_name=request.agent_name,
                tool_name=request.tool_name,
                risk_level=assessment.risk_level.value,
                reasons=assessment.reasons + ["Action digest changed between assessment and authorization."],
                target_identity=request.target.identity_dict(),
                approval_decision="INVALIDATED",
                authorization_result="DENIED_DIGEST_MISMATCH",
                policy_outcome=PolicyDecision.BLOCK.value,
                arguments=request.arguments,
            )
            raise PolicyViolationError("Action changed after risk assessment; re-assessment required.")

        if assessment.risk_level == RiskLevel.CRITICAL or assessment.decision == PolicyDecision.BLOCK:
            self.audit_logger.record(
                action_id=request.action_id,
                action_digest=assessment.action_digest,
                agent_name=request.agent_name,
                tool_name=request.tool_name,
                risk_level=assessment.risk_level.value,
                reasons=assessment.reasons,
                target_identity=request.target.identity_dict(),
                approval_decision="BLOCKED_BY_POLICY",
                authorization_result="DENIED_CRITICAL",
                policy_outcome=PolicyDecision.BLOCK.value,
                arguments=request.arguments,
            )
            raise PolicyViolationError(
                f"CRITICAL action blocked by MIRA policy: {'; '.join(assessment.reasons)}"
            )

        if assessment.requires_approval and not approved:
            self.audit_logger.record(
                action_id=request.action_id,
                action_digest=assessment.action_digest,
                agent_name=request.agent_name,
                tool_name=request.tool_name,
                risk_level=assessment.risk_level.value,
                reasons=assessment.reasons,
                target_identity=request.target.identity_dict(),
                approval_decision="REJECTED",
                authorization_result="DENIED_USER_REJECTED",
                policy_outcome=PolicyDecision.REQUIRE_APPROVAL.value,
                arguments=request.arguments,
            )
            return None

        now = self._clock()
        ttl = float(ttl_seconds if ttl_seconds is not None else self.approval_ttl_seconds)
        expires_at = now + ttl
        token_id = str(uuid.uuid4())
        nonce = secrets.token_hex(16)
        signature = self._sign(
            token_id, nonce, assessment.action_digest, assessment.risk_level.value, now, expires_at, approved_by
        )
        token = AuthorizationToken(
            token_id=token_id,
            nonce=nonce,
            action_digest=assessment.action_digest,
            risk_level=assessment.risk_level,
            issued_at=now,
            expires_at=expires_at,
            approved_by=approved_by,
            signature=signature,
        )
        with self._lock:
            self._token_store[nonce] = {
                "token_id": token_id,
                "action_digest": assessment.action_digest,
                "risk_level": assessment.risk_level.value,
                "expires_at": expires_at,
                "approved_by": approved_by,
                "consumed": False,
            }

        self.audit_logger.record(
            action_id=request.action_id,
            action_digest=assessment.action_digest,
            agent_name=request.agent_name,
            tool_name=request.tool_name,
            risk_level=assessment.risk_level.value,
            reasons=assessment.reasons,
            target_identity=request.target.identity_dict(),
            approval_decision="APPROVED" if assessment.requires_approval else "AUTO_ALLOWED",
            authorization_result="TOKEN_ISSUED",
            policy_outcome=assessment.decision.value,
            arguments=request.arguments,
        )
        return token

    def verify_and_consume(
        self,
        request: ActionRequest,
        token: Optional[AuthorizationToken],
    ) -> RiskAssessment:
        """
        Independently re-assess request and validate + atomically consume token.

        Rejects missing, forged, expired, digest-mismatched, or reused tokens,
        and always rejects CRITICAL actions even if a token were presented.
        """
        assessment = self.assess(request)

        if assessment.risk_level == RiskLevel.CRITICAL or assessment.decision == PolicyDecision.BLOCK:
            self._log_verify_failure(request, assessment, "DENIED_CRITICAL", "BLOCKED_BY_POLICY")
            raise PolicyViolationError(
                f"CRITICAL action blocked at execution boundary: {'; '.join(assessment.reasons)}"
            )

        if token is None:
            self._log_verify_failure(request, assessment, "DENIED_MISSING_TOKEN", "MISSING_TOKEN")
            raise PolicyViolationError("Missing MIRA authorization token for action execution.")

        expected_sig = self._sign(
            token.token_id,
            token.nonce,
            token.action_digest,
            token.risk_level.value,
            token.issued_at,
            token.expires_at,
            token.approved_by,
        )
        if not hmac.compare_digest(expected_sig, token.signature):
            self._log_verify_failure(request, assessment, "DENIED_INVALID_SIGNATURE", "INVALID_TOKEN")
            raise PolicyViolationError("Invalid authorization token signature.")

        if not hmac.compare_digest(assessment.action_digest, token.action_digest):
            self._log_verify_failure(request, assessment, "DENIED_ACTION_MODIFIED", "INVALIDATED")
            raise PolicyViolationError("Action or target was modified after approval.")

        now = self._clock()
        with self._lock:
            record = self._token_store.get(token.nonce)
            if record is None:
                self._log_verify_failure(request, assessment, "DENIED_UNKNOWN_NONCE", "INVALID_TOKEN")
                raise PolicyViolationError("Unknown authorization token nonce.")
            if record["token_id"] != token.token_id:
                self._log_verify_failure(request, assessment, "DENIED_TOKEN_ID_MISMATCH", "INVALID_TOKEN")
                raise PolicyViolationError("Authorization token ID mismatch.")
            if record["consumed"]:
                self._log_verify_failure(request, assessment, "DENIED_TOKEN_REUSED", "REUSED_TOKEN")
                raise PolicyViolationError("Authorization token has already been consumed.")
            if now >= float(record["expires_at"]):
                record["consumed"] = True
                self._log_verify_failure(request, assessment, "DENIED_TOKEN_EXPIRED", "EXPIRED_TOKEN")
                raise PolicyViolationError("Authorization token has expired.")
            if not hmac.compare_digest(record["action_digest"], assessment.action_digest):
                self._log_verify_failure(request, assessment, "DENIED_DIGEST_MISMATCH", "INVALIDATED")
                raise PolicyViolationError("Stored authorization digest does not match action.")
            record["consumed"] = True

        self.audit_logger.record(
            action_id=request.action_id,
            action_digest=assessment.action_digest,
            agent_name=request.agent_name,
            tool_name=request.tool_name,
            risk_level=assessment.risk_level.value,
            reasons=assessment.reasons,
            target_identity=request.target.identity_dict(),
            approval_decision="CONSUMED",
            authorization_result="AUTHORIZED",
            policy_outcome="EXECUTING",
            arguments=request.arguments,
        )
        return assessment

    def _log_verify_failure(
        self,
        request: ActionRequest,
        assessment: RiskAssessment,
        auth_result: str,
        approval_decision: str,
    ) -> None:
        self.audit_logger.record(
            action_id=request.action_id,
            action_digest=assessment.action_digest,
            agent_name=request.agent_name,
            tool_name=request.tool_name,
            risk_level=assessment.risk_level.value,
            reasons=assessment.reasons,
            target_identity=request.target.identity_dict(),
            approval_decision=approval_decision,
            authorization_result=auth_result,
            policy_outcome=PolicyDecision.BLOCK.value,
            arguments=request.arguments,
        )

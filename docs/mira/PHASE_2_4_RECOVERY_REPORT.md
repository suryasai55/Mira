# MIRA Phase 2.4 — Bounded Recovery Engine Report

**Branch:** `feature/phase-2.4-bounded-recovery`  
**Base Commit:** `57542fc` (`main`)  
**Environment:** Windows 11, Python 3.13.5, `E:\Mira\.venv` (`pip check`: `No broken requirements found.`)  
**Feature Flag Default:** `enable_recovery: false`

---

## 1. Architecture & Design Decisions

MIRA Phase 2.4 introduces a standalone, evidence-driven, risk-gated bounded recovery package under `mira/recovery/`:

```text
Action Executed (UFO2)
  ↓
Phase 2.2 Verifier.verify() → VerificationResult
  ↓ (if VERIFIED_SUCCESS → continue normally; memory eligible)
  ↓ (if failed / unavailable AND enable_recovery: true)
FailureClassifier.classify() → FailureCategory
  ↓
RecoveryPolicy.evaluate()
  ├─ Rejects recursion, POLICY_BLOCKED, UNCERTAIN_STATE, disallowed categories
  ├─ Rejects non-idempotent TOOL_ERROR retries
  └─ Enforces hard cap (max_attempts <= 2), strategy limits, timeout
  ↓
RecoveryStrategyRegistry.build_plan() → deterministic RecoveryPlan (no LLM commands)
  ↓
Phase 2.1 RiskEngine.assess() → fresh RiskAssessment
  ↓ (if BLOCK or unapproved REQUIRE_APPROVAL → STOP_POLICY_DENIED)
Phase 2.1 RiskEngine.authorize() → fresh single-use action-bound AuthorizationToken
  ↓
Phase 2.1 RiskEngine.verify_and_consume() → rejects expired/modified/reused token
  ↓
Execute Recovery Action → Fresh Verifier.verify(action_started_at=attempt_started)
  ↓
AuditLogger.record()
  ├─ If VERIFIED_SUCCESS (no contradictions, confidence >= 0.7) & non-inspect strategy
  │    → recovered=True, memory_eligible=True
  └─ Otherwise → reclassify or stop (never marks unverified recovery as successful)
```

### Key Components
- **`mira/recovery/models.py`**: `FailureCategory` (all 9 required categories), `RecoveryDecision`, `RecoveryConfig` (validates `0 <= max_attempts <= 2`, positive timeout `<= 300s`, forbids enabling `POLICY_BLOCKED`/`UNCERTAIN_STATE`), `RecoveryStrategySpec`, `RecoveryPlan`, `RecoveryAttemptRecord`, `RecoveryResult`.
- **`mira/recovery/failure_classifier.py`**: Deterministic evidence-first classifier; never invents a cause when evidence is unavailable or ambiguous.
- **`mira/recovery/strategy_registry.py`**: Narrowly scoped fixed strategies:
  - `STALE_CONTROL` → `refresh_uia_controls` (`get_app_window_controls_info`)
  - `FOCUS_LOST` → `revalidate_and_focus_window` (`select_application_window`)
  - `INPUT_MISMATCH` → `inspect_ui_state_no_retype` (`get_app_window_controls_info`, **never** repeats typing)
  - `TOOL_ERROR` → `retry_safe_idempotent_action` (restricted to `SAFE_IDEMPOTENT_TOOLS`)
  - `PROCESS_NOT_FOUND` → `verify_process_exit_state` (`get_desktop_app_info`)
  - `WINDOW_NOT_FOUND` → `refresh_desktop_windows` (`get_desktop_app_info`)
- **`mira/recovery/recovery_policy.py`**: Enforces hard max 2 attempts, non-recursion, timeouts, category/strategy limits, and idempotency.
- **`mira/recovery/recovery_manager.py`**: Central coordinator integrating `RiskEngine`, `Verifier`, and `AuditLogger`.

---

## 2. Files Created & Modified

### Created
- `mira/recovery/__init__.py`
- `mira/recovery/models.py`
- `mira/recovery/failure_classifier.py`
- `mira/recovery/strategy_registry.py`
- `mira/recovery/recovery_policy.py`
- `mira/recovery/recovery_manager.py`
- `tests/mira/unit/test_recovery.py`
- `tests/mira/integration/test_recovery_ufo_integration.py`
- `docs/mira/PHASE_2_4_RECOVERY_REPORT.md`

### Modified
- `mira/config/mira_config.yaml` — Added `recovery:` config section; kept `enable_recovery: false`.
- `mira/config/__init__.py` — Added matching default `recovery` config dictionary.
- `mira/integrations/ufo_adapter.py` — Added `is_recovery_enabled()`, `set_recovery_runtime()`, `reset_recovery_runtime()`, `get_recovery_manager()`, and `attempt_recovery()`.
- `ufo/agents/processors/strategies/app_agent_processing_strategy.py` — Flag-gated recovery hook immediately after Phase 2.2 verification; updates `mira_verification_results` only when recovery yields a verified, `memory_eligible` outcome.

---

## 3. Safety Controls

- Recovery **cannot** bypass Phase 2.1 `RiskEngine.assess()`, `authorize()`, or `verify_and_consume()`.
- Every recovery action gets a fresh unique `action_id` and single-use action-bound token.
- Expired, modified, or reused tokens are rejected (`STOP_POLICY_DENIED`).
- `POLICY_BLOCKED` and `UNCERTAIN_STATE` unconditionally halt recovery; `RecoveryConfig` rejects adding them to `allowed_categories`.
- Hard cap `HARD_MAX_RECOVERY_ATTEMPTS = 2` enforced at both config validation and runtime policy evaluation.
- Recursive recovery (`is_recovery_action=True`) is blocked unconditionally.
- `INPUT_MISMATCH` never repeats typing; inspect-only strategies return `memory_eligible=False`.
- Every recovery decision and outcome is written to `AuditLogger` with secret redaction.

---

## 4. Test Results

- **Phase 2.4 Unit Tests (`tests/mira/unit/test_recovery.py`):** **13/13 passed**
- **Phase 2.4 Integration Tests (`tests/mira/integration/test_recovery_ufo_integration.py`):** **2/2 passed**
- **Prior Regression Suite (Phase 1, 2.1, 2.2, 2.3 + Audit + Final Gate):** **76/76 passed**
- **Combined Total:** **91/91 passed**
- **Dependency Check:** `python -m pip check` → `No broken requirements found.`
- **Python Version:** `Python 3.13.5`

*(Note: pre-existing upstream deprecation warnings remain from `authlib.jose`, `websockets.legacy`, `faiss`, and Pydantic `Field(enum=...)` in `ufo/llm/response_schema.py`.)*

---

## 5. Controlled Live Windows Validation

Executed against a newly spawned `notepad.exe` process (PID `29052`, HWND `984086`; no keystrokes sent, no files saved/modified, spawned PID terminated cleanly). Note that Windows 11 Notepad automatically restored its previous harmless session tab title (`*MIRA Keyboard Reliability Spaces,, - Notepad`).

- **Case 1 — Deliberately invalidated UIA control reference (`stale-999999`):**
  - `failure_category`: `STALE_CONTROL`
  - `decision`: `RECOVER`
  - `recovered`: `true`
  - `attempts_used`: `1`
  - `observed_outcome`: `doc_count=1` (live UIA refresh located the fresh `Document` control on exact HWND `984086`)
- **Case 2 — Persistently failing control lookup:**
  - `recovered`: `false`
  - `decision`: `STOP_NON_RECOVERABLE`
  - `attempts_used`: `1` (fresh verification returned `Control still missing.` without stale-control evidence, so `FailureClassifier` classified it as `VERIFICATION_FAILURE` and stopped safely rather than looping)
- **Audit trail:** `7` redacted audit entries recorded.

---

## 6. Known Limitations & Phase 2.5 Recommendations

1. **In-memory attempt tracking:** `_attempts_by_action` is per `RecoveryManager` instance (single-process lifetime).
2. **UFO² strategy executor wiring:** The strategy hook in `app_agent_processing_strategy.py` passes `executor_fn=None` by default until a dedicated UFO² command-dispatcher recovery adapter is opted in for live autonomous execution; this safely evaluates classification/policy/audit without issuing unreviewed live retries.
3. **No temporal backoff between retries** beyond the overall `timeout_seconds` guard.
4. **Windows 11 Notepad session restore:** Launching `notepad.exe` may show previously open tabs; automated live tests must avoid typing unless targeting a confirmed empty tab.

### Recommendation for Phase 2.5
Proceed to **Phase 2.5 — Integrated Evaluation & Benchmarking** (baseline UFO² vs Risk Engine vs Verification vs Memory vs Bounded Recovery ablation study on a reproducible harmless Windows task suite, measuring task success rate, unsafe action block rate, verification accuracy, memory retrieval relevance, and recovery success rate).

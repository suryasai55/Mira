# MIRA Phase 2.4.1 — Recovery Execution Integration Hardening Report

**Branch:** `fix/phase-2.4.1-recovery-executor-integration`  
**Base Commit:** `5befecb` (`feature/phase-2.4-bounded-recovery`)  
**Environment:** Windows 11, Python 3.13.5, `E:\Mira\.venv` (`pip check`: `No broken requirements found.`)  
**Feature Flag Default:** `enable_recovery: false`

---

## 1. Root Cause Found

In Phase 2.4 (`5befecb`), `app_agent_processing_strategy.py` invoked `mira_attempt_recovery()` without passing `executor_fn`, so `RecoveryManager.recover()` always terminated with `STOP_NO_STRATEGY` ("No recovery executor callback provided."). Additionally, UFO²'s `command_dispatcher.execute_commands()` is `async`, whereas `RecoveryManager.recover()` was synchronous only.

---

## 2. Implementation Summary

- **Created [mira/recovery/ufo_executor.py](file:///E:/Mira/mira/recovery/ufo_executor.py) (`UFORecoveryExecutor`):**
  - Reuses UFO²'s existing `command_dispatcher.execute_commands([Command(...)])` — does **not** duplicate `ActionExecutor`.
  - Enforces an explicit allow-list `REGISTERED_RECOVERY_TOOLS` (no shell, PowerShell, Python eval, file mutation, or typing tools).
  - Validates exact target uniqueness (`process_name`, `window_title`, `expected_handle`) using Phase 2.2's `matches_window_identity()` and UFO²'s `ControlInspectorFacade`; rejects missing, ambiguous (`> 1` matches), or `is_ambiguous=True` targets.
  - Requires a non-`None` `AuthorizationToken` and respects `timeout_seconds`.
- **Extended [mira/recovery/recovery_manager.py](file:///E:/Mira/mira/recovery/recovery_manager.py):**
  - Added `async def recover_async(...)` supporting awaitable executors on the active event loop while keeping synchronous `recover()` backward-compatible.
  - Preserves exact Phase 2.1 security sequence: `RiskEngine.assess()` → `authorize()` → `verify_and_consume()` → execute → fresh `Verifier.verify()` → `AuditLogger.record()`.
- **Updated [mira/integrations/ufo_adapter.py](file:///E:/Mira/mira/integrations/ufo_adapter.py):**
  - Added `attempt_recovery_async(...)` which constructs `UFORecoveryExecutor` when `command_dispatcher` is supplied (and fails safely with `STOP_NO_STRATEGY` if absent).
- **Updated [ufo/agents/processors/strategies/app_agent_processing_strategy.py](file:///E:/Mira/ufo/agents/processors/strategies/app_agent_processing_strategy.py):**
  - Replaced sync `mira_attempt_recovery()` call with `await mira_attempt_recovery_async(..., command_dispatcher=command_dispatcher, expected_handle=expected_hwnd)`.

### Why There Is No Double Token Consumption
`RecoveryManager.recover_async()` validates and consumes the single-use `AuthorizationToken` before calling `UFORecoveryExecutor.execute_async()`. `UFORecoveryExecutor` dispatches through `LocalCommandDispatcher.execute_commands()` without passing the already-consumed token: when `enable_risk_engine` is enabled, `LocalCommandDispatcher` independently re-runs `risk_engine.assess(req)` and permits **only** `PolicyDecision.ALLOW` (read-only/LOW-risk recovery tools), blocking anything else.

---

## 3. Files Created & Modified

- **Created:**
  - `mira/recovery/ufo_executor.py`
  - `docs/mira/PHASE_2_4_1_INTEGRATION_REPORT.md`
- **Modified:**
  - `mira/recovery/__init__.py`
  - `mira/recovery/recovery_manager.py`
  - `mira/integrations/ufo_adapter.py`
  - `ufo/agents/processors/strategies/app_agent_processing_strategy.py`
  - `tests/mira/integration/test_recovery_ufo_integration.py`

---

## 4. Test & Environment Results

- **`tests/mira/integration/test_recovery_ufo_integration.py`:** **6/6 passed**
  1. Flag OFF preserves original behavior (zero recovery/dispatch calls).
  2. Flag ON dispatches `get_app_window_controls_info` via `UFORecoveryExecutor`, runs fresh verification (`calls == 2`), and persists verified outcome into memory.
  3. Unregistered tool (`delete_file`) and ambiguous duplicate target windows rejected (`RecoveryExecutionError`, zero dispatches).
  4. Missing `command_dispatcher` fails safely (`STOP_NO_STRATEGY`).
  5. Expired token and unauthorized `HIGH`-risk recovery rejected (`STOP_POLICY_DENIED`, zero dispatches).
  6. Failed recovery stops safely and never enters memory (`store.count() == 0`).
- **Full Regression Suite (Phase 1 through 2.4.1):** **95/95 passed** (initial run 94/95 flagged a stale `collected_epoch` in the new test fixture; fixed to stamp fresh timestamp during mock post-recovery verification and re-verified 6/6 green).
- **`python -m pip check`:** `No broken requirements found.`
- **Python version:** `Python 3.13.5`

---

## 5. Controlled Live Windows Validation

Executed via `UFORecoveryExecutor` + `RecoveryManager.recover_async()` against a newly launched `notepad.exe` (PID `17552`, HWND `2099570`; no keystrokes sent, no files modified/saved, spawned process terminated cleanly). Windows 11 Notepad restored its prior harmless session tab title (`*MIRA Keyboard Reliability Spaces,, - Notepad`).

- **Dispatched command:** `["get_app_window_controls_info"]` (only registered read-only strategy; target validated via `ControlInspectorFacade` + `matches_window_identity` on exact HWND `2099570`)
- **`failure_category`:** `STALE_CONTROL`
- **`decision`:** `RECOVER`
- **`recovered`:** `true`
- **`attempts_used`:** `1`
- **`observed_outcome`:** `doc_count=1`
- **`audit_entries`:** `3`
- **`memory_eligible`:** `true`

---

## 6. Remaining Limitations

1. Live validation used a minimal `_LiveDispatcher` shim enforcing exact HWND refresh rather than spinning up the full interactive `LocalCommandDispatcher` MCP session with LLM prompts.
2. `LocalCommandDispatcher` re-checks `PolicyDecision.ALLOW` for recovery tools without a second token, which correctly allows read-only/LOW-risk recovery tools but means any hypothetical `REQUIRE_APPROVAL` recovery tool would need a dedicated second-hop dispatcher token if ever added.
3. Windows 11 Notepad restores previous session tabs on launch, so automated live tests must avoid sending keystrokes unless targeting a verified empty tab.
4. `enable_recovery` remains `false` by default in `mira/config/mira_config.yaml`.

**Phase 2.5 has not been started.**

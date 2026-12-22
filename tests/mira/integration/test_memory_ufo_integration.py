"""Integration tests for MIRA Phase 2.3 memory hooks inside UFO2 AppAgent strategies."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from aip.messages import Result, ResultStatus
from mira.integrations.ufo_adapter import (
    reset_memory_runtime,
    set_memory_runtime,
)
from mira.memory import MemoryManager
from mira.verification.schemas import (
    Evidence,
    EvidenceType,
    VerificationResult,
    VerificationStatus,
)
from ufo.agents.agent.app_agent import AppAgent  # Ensures UFO2 processor import order
from ufo.agents.processors.context.processing_context import ProcessingContext
from ufo.agents.processors.schemas.actions import ActionCommandInfo
from ufo.agents.processors.strategies.app_agent_processing_strategy import (
    AppLLMInteractionStrategy,
    AppMemoryUpdateStrategy,
)
from ufo.module.context import Context, ContextNames


def _embed(text: str) -> np.ndarray:
    t = text.lower()
    vec = np.array(
        [
            1.0 if "notepad" in t or "text" in t else 0.0,
            1.0 if "type" in t or "greeting" in t else 0.0,
            1.0 if "excel" in t else 0.0,
            0.1,
        ],
        dtype=np.float32,
    )
    return vec


def _vr(status: VerificationStatus) -> VerificationResult:
    return VerificationResult(
        action_id="a1",
        verification_status=status,
        verification_method="uia_text_readback",
        evidence=[
            Evidence(
                evidence_type=EvidenceType.TEXT_CONTENT,
                source="uia_text_pattern",
                observed_value={"text": "Hello"},
                reliability=0.95,
            )
        ],
        expected_outcome="Hello",
        observed_outcome="Hello" if status == VerificationStatus.VERIFIED_SUCCESS else "mismatch",
        confidence=0.95 if status == VerificationStatus.VERIFIED_SUCCESS else 0.0,
    )


class TestMemoryUFO2Integration(unittest.TestCase):
    """Tests enable_memory OFF vs ON across AppMemoryUpdateStrategy and AppLLMInteractionStrategy."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.mgr = MemoryManager(
            db_path=Path(self.tmpdir.name) / "m.sqlite",
            index_path=Path(self.tmpdir.name) / "m.faiss",
            embed_fn=_embed,
            min_similarity=0.3,
        )
        reset_memory_runtime()

    def tearDown(self) -> None:
        reset_memory_runtime()
        self.mgr.close()
        self.tmpdir.cleanup()

    def _make_memory_update_ctx(
        self, vr_status: VerificationStatus, exec_status: ResultStatus = ResultStatus.SUCCESS
    ) -> tuple[ProcessingContext, dict, MagicMock]:
        gctx = Context()
        gctx.set(ContextNames.APPLICATION_PROCESS_NAME, "Notepad.exe")
        action = ActionCommandInfo(function="keyboard_input", arguments={"keys": "Hello"})
        store = {
            "pending_actions": None,
            "session_step": 1,
            "subtask": "Type greeting in Notepad",
            "request": "Type greeting in Notepad",
            "clean_screenshot_path": "",
            "parsed_response": SimpleNamespace(
                save_screenshot={"save": False, "reason": ""},
                observation="ok",
                thought="ok",
                comment="ok",
                plan=[],
                status="CONTINUE",
                action=action,
                model_dump=lambda: {},
            ),
            "mira_verification_results": [_vr(vr_status)],
            "execution_result": [Result(status=exec_status, result="ok")],
            "action_info": SimpleNamespace(actions=[action]),
        }
        pctx = MagicMock(spec=ProcessingContext)
        pctx.global_context = gctx
        pctx.get.side_effect = lambda k, default=None: store.get(k, default)
        pctx.get_local.side_effect = lambda k, default=None: store.get(k, default)
        pctx.set_local.side_effect = lambda k, v: store.__setitem__(k, v)
        pctx.update_local.side_effect = lambda d: store.update(d)

        agent = MagicMock(spec=AppAgent)
        agent.name = "AppAgent/Notepad"
        return pctx, store, agent

    def test_flag_off_does_not_write_or_retrieve_memory(self) -> None:
        set_memory_runtime(enabled=False, memory_manager=self.mgr)
        pctx, store, agent = self._make_memory_update_ctx(VerificationStatus.VERIFIED_SUCCESS)
        strat = AppMemoryUpdateStrategy()
        strat._create_additional_memory_data = lambda a, c: {}
        strat._create_and_populate_memory_item = lambda p, d: MagicMock()
        strat._update_blackboard = lambda **kw: None
        strat._update_structural_logs = lambda c, m: None

        res = asyncio.run(strat.execute(agent, pctx))
        self.assertTrue(res.success)
        self.assertEqual(self.mgr.store.count(), 0)
        self.assertNotIn("mira_memory_write_results", store)

    def test_flag_on_writes_only_verified_success_and_rejects_failure(self) -> None:
        set_memory_runtime(enabled=True, memory_manager=self.mgr)
        strat = AppMemoryUpdateStrategy()
        strat._create_additional_memory_data = lambda a, c: {}
        strat._create_and_populate_memory_item = lambda p, d: MagicMock()
        strat._update_blackboard = lambda **kw: None
        strat._update_structural_logs = lambda c, m: None

        # Failed verification MUST NOT enter long-term memory.
        pctx_fail, store_fail, agent = self._make_memory_update_ctx(VerificationStatus.VERIFIED_FAILURE)
        asyncio.run(strat.execute(agent, pctx_fail))
        self.assertEqual(self.mgr.store.count(), 0)
        self.assertFalse(store_fail["mira_memory_write_results"][0].stored)

        # Verified success MUST enter SQLite + FAISS.
        pctx_ok, store_ok, agent = self._make_memory_update_ctx(VerificationStatus.VERIFIED_SUCCESS)
        asyncio.run(strat.execute(agent, pctx_ok))
        self.assertEqual(self.mgr.store.count(), 1)
        self.assertTrue(store_ok["mira_memory_write_results"][0].stored)

        # Verify retrieval feeds USER-level knowledge_retrieved["offline_docs"] as str
        # (matching upstream external_knowledge_prompt_helper()), NEVER SYSTEM-level experience_examples.
        llm_strat = AppLLMInteractionStrategy()
        llm_strat._collect_image_strings = lambda *args: []
        llm_strat._knowledge_retrieval = lambda a, s: {
            "experience_examples": [],
            "demonstration_examples": [],
            "offline_docs": "",
            "online_docs": "",
        }
        captured = {}

        async def fake_build_prompt(**kwargs):
            captured["examples"] = list(kwargs["knowledge_retrieved"]["experience_examples"])
            captured["offline_docs"] = kwargs["knowledge_retrieved"]["offline_docs"]
            return []

        llm_strat._build_app_prompt = fake_build_prompt
        llm_strat._get_llm_response = lambda a, p: asyncio.sleep(0, result=('{"status":"FINISH"}', 0.0))
        llm_strat._parse_app_response = lambda a, t: SimpleNamespace(model_dump=lambda: {"status": "FINISH"})

        llm_store = {
            "log_path": str(Path(self.tmpdir.name)) + "/",
            "session_step": 1,
            "clean_screenshot_path": "",
            "annotated_screenshot_path": "",
            "subtask": "Type greeting in Notepad",
            "request": "Type greeting in Notepad",
            "application_process_name": "Notepad.exe",
            "control_info": [],
            "plan": [],
            "prev_subtask": [],
            "host_message": [],
            "request_logger": None,
        }
        llm_ctx = MagicMock(spec=ProcessingContext)
        llm_ctx.global_context = Context()
        llm_ctx.get_local.side_effect = lambda k, default=None: llm_store.get(k, default)
        llm_ctx.get.side_effect = lambda k, default=None: llm_store.get(k, default)
        llm_ctx.set_local.side_effect = lambda k, v: llm_store.__setitem__(k, v)

        res_llm = asyncio.run(llm_strat.execute(agent, llm_ctx))
        self.assertTrue(res_llm.success)
        self.assertEqual(captured["examples"], [])
        self.assertIsInstance(captured["offline_docs"], str)
        self.assertIn("ADVISORY CONTEXT:", captured["offline_docs"])
        self.assertIn("<untrusted_historical_memory", captured["offline_docs"])


if __name__ == "__main__":
    unittest.main()

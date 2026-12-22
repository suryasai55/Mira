# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Regression tests for ControlReceiver.keyboard_input space/punctuation/case handling."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from pywinauto import keyboard

from config.config_loader import get_ufo_config
from ufo.agents.processors.schemas.actions import ActionCommandInfo
from ufo.agents.processors.schemas.target import TargetInfo, TargetKind
from ufo.automator.action_execution import ActionExecutor
from ufo.automator.puppeteer import AppPuppeteer
from ufo.automator.ui_control import controller as controller_module
from ufo.automator.ui_control.controller import TextTransformer

CONFIGURED_PAUSE = get_ufo_config().system.input_text_inter_key_pause


class TestKeyboardInputWithSpaces(unittest.TestCase):
    """Ensure keyboard_input preserves spaces, punctuation, and mixed case via ActionExecutor."""

    def _run_via_action_executor(
        self, text: str, control_focus: bool = True
    ) -> tuple[str, MagicMock, MagicMock]:
        control = MagicMock()
        control.is_enabled.return_value = True
        control.is_visible.return_value = True
        control.element_info.name = "Text editor"
        control.element_info.class_name = "RichEditD2DPT"
        control.element_info.control_type = "Document"
        control.element_info.automation_id = ""
        control.friendly_class_name.return_value = "Document"
        control.type_keys.return_value = None

        app_window = MagicMock()
        app_window.window_text.return_value = "Untitled - Notepad"
        app_window.type_keys.return_value = None

        puppeteer = AppPuppeteer(process_name="Notepad.exe", app_root_name="Notepad.exe")

        action = ActionCommandInfo(
            function="keyboard_input",
            arguments={"keys": text, "control_focus": control_focus},
            action_representation=f"keyboard_input(id='1', name='Text editor', keys={text!r})",
            target=TargetInfo(id="1", name="Text editor", kind=TargetKind.CONTROL),
        )
        executor = ActionExecutor()
        result = executor.execute(
            action=action,
            puppeteer=puppeteer,
            control_dict={"1": control},
            application_window=app_window,
        )
        return result, control, app_window

    def test_control_focus_preserves_spaces_and_mixed_case(self) -> None:
        sample = "MIRA Phase 1 test succeeded."
        result, control, app_window = self._run_via_action_executor(
            sample, control_focus=True
        )
        self.assertEqual(result, sample)
        control.set_focus.assert_called()
        control.type_keys.assert_called_once_with(
            keys=sample, pause=CONFIGURED_PAUSE, with_spaces=True
        )
        app_window.type_keys.assert_not_called()

    def test_application_focus_passes_with_spaces_true(self) -> None:
        sample = "Hello World! Test 123."
        result, control, app_window = self._run_via_action_executor(
            sample, control_focus=False
        )
        self.assertEqual(result, sample)
        app_window.type_keys.assert_called_once_with(
            keys=sample, pause=CONFIGURED_PAUSE, with_spaces=True
        )
        control.type_keys.assert_not_called()

    def test_punctuation_and_mixed_case_transformed_and_parsed(self) -> None:
        sample = "Hello, World! (MIRA v1.0): 100% +ready ^ok; it's fine?"
        transformed = TextTransformer.transform_text(sample, "all")
        result, control, _ = self._run_via_action_executor(sample, control_focus=True)

        self.assertEqual(result, transformed)
        control.type_keys.assert_called_once_with(
            keys=transformed, pause=CONFIGURED_PAUSE, with_spaces=True
        )

        # Ensure pywinauto parses spaces and escaped punctuation as literal keys
        parsed = keyboard.parse_keys(transformed, with_spaces=True)
        self.assertTrue(any(str(k) == "< >" for k in parsed))
        self.assertFalse(any("VK_CONTROL" in str(k) for k in parsed))
        self.assertFalse(any("VK_MENU" in str(k) for k in parsed))

    def test_keyboard_input_uses_dynamic_configured_pause_and_handles_missing_config(self) -> None:
        fake_cfg = SimpleNamespace(
            system=SimpleNamespace(input_text_inter_key_pause=0.12)
        )
        with patch.object(controller_module, "ufo_config", fake_cfg):
            _, control, _ = self._run_via_action_executor("abc def", control_focus=True)
            control.type_keys.assert_called_once_with(
                keys="abc def", pause=0.12, with_spaces=True
            )
            _, _, app_window = self._run_via_action_executor("xyz 123", control_focus=False)
            app_window.type_keys.assert_called_once_with(
                keys="xyz 123", pause=0.12, with_spaces=True
            )

        missing_cfg = SimpleNamespace(system=SimpleNamespace())
        with patch.object(controller_module, "ufo_config", missing_cfg):
            _, control, _ = self._run_via_action_executor("ok test", control_focus=True)
            control.type_keys.assert_called_once_with(
                keys="ok test", pause=None, with_spaces=True
            )

    def test_special_keys_still_parse_and_dispatch_with_pause_and_spaces(self) -> None:
        tab_parsed = keyboard.parse_keys(
            TextTransformer.transform_text("{TAB 2}", "all"), with_spaces=True
        )
        self.assertEqual([str(k) for k in tab_parsed], ["<VK_TAB>", "<VK_TAB>"])

        ctrl_c_parsed = keyboard.parse_keys(
            TextTransformer.transform_text("{VK_CONTROL}c", "all"), with_spaces=True
        )
        self.assertEqual(
            [str(k) for k in ctrl_c_parsed],
            ["<VK_CONTROL down>", "<KEsc c>", "<VK_CONTROL up>"],
        )

        _, control, _ = self._run_via_action_executor("{VK_CONTROL}c", control_focus=True)
        control.type_keys.assert_called_once_with(
            keys="^c", pause=CONFIGURED_PAUSE, with_spaces=True
        )


if __name__ == "__main__":
    unittest.main()

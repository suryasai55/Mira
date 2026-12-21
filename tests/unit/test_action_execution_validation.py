# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Regression tests for ActionExecutor._control_validation failure path."""

import unittest
from unittest.mock import MagicMock

from ufo.agents.processors.schemas.actions import ActionCommandInfo
from ufo.agents.processors.schemas.target import TargetInfo, TargetKind
from ufo.automator.action_execution import ActionExecutor


class TestActionExecutorControlValidation(unittest.TestCase):
    """Ensure unavailable controls raise ValueError with action_representation."""

    def _make_action(self) -> ActionCommandInfo:
        return ActionCommandInfo(
            function="keyboard_input",
            arguments={"keys": "hello", "control_focus": True},
            action_representation="keyboard_input(id='1', name='Text editor', keys='hello')",
            target=TargetInfo(
                id="1",
                name="Text editor",
                kind=TargetKind.CONTROL,
            ),
        )

    def test_disabled_control_raises_value_error_not_type_error(self) -> None:
        executor = ActionExecutor()
        action = self._make_action()
        self.assertIsInstance(action.action_representation, str)
        self.assertIn("keyboard_input", action.action_representation)

        disabled_control = MagicMock()
        disabled_control.is_enabled.return_value = False
        disabled_control.is_visible.return_value = True

        puppeteer = MagicMock()

        with self.assertRaises(ValueError) as ctx:
            executor.execute(
                action=action,
                puppeteer=puppeteer,
                control_dict={"1": disabled_control},
                application_window=None,
            )

        msg = str(ctx.exception)
        self.assertIn("Control 1: Text editor", msg)
        self.assertIn(action.action_representation, msg)
        self.assertIn("not available or not interactable", msg)
        puppeteer.execute_command.assert_not_called()

    def test_hidden_control_raises_value_error(self) -> None:
        executor = ActionExecutor()
        action = self._make_action()

        hidden_control = MagicMock()
        hidden_control.is_enabled.return_value = True
        hidden_control.is_visible.return_value = False

        puppeteer = MagicMock()

        with self.assertRaises(ValueError) as ctx:
            executor.execute(
                action=action,
                puppeteer=puppeteer,
                control_dict={"1": hidden_control},
                application_window=None,
            )

        self.assertIn(action.action_representation, str(ctx.exception))
        puppeteer.execute_command.assert_not_called()

    def test_control_validation_handles_exception_gracefully(self) -> None:
        broken_control = MagicMock()
        broken_control.is_enabled.side_effect = RuntimeError("UIA element stale")

        self.assertFalse(ActionExecutor._control_validation(broken_control))

        executor = ActionExecutor()
        action = self._make_action()
        puppeteer = MagicMock()

        with self.assertRaises(ValueError) as ctx:
            executor.execute(
                action=action,
                puppeteer=puppeteer,
                control_dict={"1": broken_control},
                application_window=None,
            )

        self.assertIn(action.action_representation, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

"""Keyboard setup and question routing through the shared settings editor."""

import json
from collections.abc import Callable, Sequence
from functools import partial

from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config.input_bindings import BINDABLE_KEYS, InputAction, InputBindings, canonical_key
from pydantic_ai_pax.plugins.menus import CloseMenu, Dialogs, FieldRow, Option, SettingsMenu
from pydantic_ai_pax.ui.menus.set_menu import SettingsSource

INPUT_SETTINGS = ('input.keyboard_labels', 'input.questions', 'input.question_submit', 'input.busy_delivery')
_ACTIONS: tuple[InputAction, ...] = ('send', 'steer', 'newline', 'question', 'queue')
_ACTION_DESCRIPTIONS: dict[InputAction, str] = {
    'send': 'Choose a decoded key; test it on this client.',
    'steer': 'While busy, does what Enter does not: queue after the turn, or with after-turn delivery steer. Choose a decoded key; test it on this client.',
    'newline': 'Choose a decoded key; test it on this client.',
    'question': 'Focus a waiting question or approval in composer mode (F2 by default; Fn+F2 on MacBooks). Test on this client.',
    'queue': 'Open queue actions and busy delivery controls (F4 by default; Fn+F4 on MacBooks). Test on this client.',
}
_TEST_TAKES_NO_VALUE = 'Choose Test a key to capture one.'


class InputSource(SettingsSource):
    """Existing scalar settings plus one row per binding and an explicit test action."""

    def __init__(self, context: CommandContext) -> None:
        super().__init__(context, keys=INPUT_SETTINGS, title='Input setup (labels do not detect terminal keys)')
        self.context = context

    def rows(self) -> list[FieldRow]:
        return [
            *super().rows(),
            *(
                FieldRow(
                    key=action,
                    label=action.capitalize(),
                    description=_ACTION_DESCRIPTIONS[action],
                    default=InputBindings().key(action),
                )
                for action in _ACTIONS
            ),
            FieldRow(
                key='test',
                label='Test a key',
                description='Safe capture. No sends or interrupts. Ctrl+G closes.',
                default='',
            ),
        ]

    def current(self, row: FieldRow) -> str:
        if row.key in _ACTIONS:
            return self.context.settings.input_bindings.key(row.key)
        return '' if row.key == 'test' else super().current(row)

    def problem(self, row: FieldRow, text: str) -> str | None:
        if row.key == 'test':
            return _TEST_TAKES_NO_VALUE
        if row.key in _ACTIONS:
            try:
                canonical_key(text)
            except ValueError as exc:
                return str(exc)
            return None
        return super().problem(row, text)

    def apply(self, row: FieldRow, raw: str) -> str:
        if row.key == 'test':
            return f'test: {_TEST_TAKES_NO_VALUE}'
        if row.key not in _ACTIONS:
            return super().apply(row, raw)
        if problem := self.problem(row, raw):
            return f'{row.key}: {problem}'
        return ' '.join(_rebind(self.context, row.key, canonical_key(raw)))

    def reset(self, row: FieldRow) -> str:
        if row.key in _ACTIONS:
            return ' '.join(_rebind(self.context, row.key, InputBindings().key(row.key)))
        return 'No captured key is saved.' if row.key == 'test' else super().reset(row)


def _rebind(context: CommandContext, action: InputAction, key: str) -> tuple[str, ...]:
    """Save `key` for `action` through the same validation as `/set`; an action holding `key` takes the old one."""
    bindings = context.settings.input_bindings
    values: dict[InputAction, str] = {other: bindings.key(other) for other in _ACTIONS}
    replaced = values[action]
    holder: InputAction | None = next(
        (other for other in _ACTIONS if other != action and canonical_key(values[other]) == key), None
    )
    values[action] = key
    if holder is not None:
        values[holder] = replaced
    saved = context.set_setting(['input.bindings', json.dumps(values)])
    if holder is None:
        return (saved,)
    return (saved, f'{action.capitalize()} is now {key}; {holder.capitalize()} moved to {replaced}.')


async def choose_binding(dialogs: Dialogs, *, context: CommandContext, action: InputAction) -> Sequence[str]:
    """Save the chosen key; a key another action holds swaps the two actions' keys."""
    chosen = await dialogs.choose(
        title=f'Key for {action}',
        options=tuple(Option(value=key, label=key) for key in BINDABLE_KEYS),
        current=context.settings.input_bindings.key(action),
        description='Test your client with /input test. Mac labels cannot recover modifiers lost over SSH. Ctrl+J inserts a newline, or steers on Windows.',
    )
    if chosen is None:
        return ()
    return _rebind(context, action, chosen)


async def test_key(dialogs: Dialogs, *, start: Callable[[], None]) -> Sequence[str]:
    """Return input ownership to the composer before capturing keys."""
    start()
    return CloseMenu(['Test a key now. Ctrl+G closes; Ctrl+J is the newline fallback.'])


def input_menu(context: CommandContext, *, start_test: Callable[[], None]) -> SettingsMenu:
    """Expose setup, remapping, calibration and per-row reset in one reachable menu."""
    return SettingsMenu(
        source=InputSource(context),
        actions={
            **{action: partial(choose_binding, context=context, action=action) for action in _ACTIONS},
            'test': partial(test_key, start=start_test),
        },
    )

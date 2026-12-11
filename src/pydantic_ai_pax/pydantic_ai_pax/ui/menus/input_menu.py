"""Keyboard setup and question routing through the shared settings editor."""

import json
from collections.abc import Callable, Sequence
from functools import partial

from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.config.input_bindings import BINDABLE_KEYS, InputAction, InputBindings, canonical_key, plugin_key
from pydantic_ai_pax.plugins import KeyBinding
from pydantic_ai_pax.plugins.menus import CloseMenu, Dialogs, FieldRow, Option, SettingsMenu
from pydantic_ai_pax.ui.menus.set_menu import SettingsSource

INPUT_SETTINGS = ('input.keyboard_labels', 'input.questions', 'input.question_submit', 'input.busy_delivery')
_ACTIONS: tuple[InputAction, ...] = ('send', 'steer', 'newline', 'question', 'queue')
_ACTION_DESCRIPTIONS: dict[InputAction, str] = {
    'send': 'Choose a decoded key; test it on this client.',
    'steer': 'Choose a decoded key; test it on this client.',
    'newline': 'Choose a decoded key; test it on this client.',
    'question': 'Focus a waiting question or approval in composer mode (F2 by default; Fn+F2 on MacBooks). Test on this client.',
    'queue': 'Open queue actions and busy delivery controls (F4 by default; Fn+F4 on MacBooks). Test on this client.',
}


class InputSource(SettingsSource):
    """Existing scalar settings plus one row per binding and an explicit test action."""

    def __init__(self, context: CommandContext, *, plugin_bindings: Sequence[tuple[str, KeyBinding]]) -> None:
        super().__init__(context, keys=INPUT_SETTINGS, title='Input setup (labels do not detect terminal keys)')
        self.context = context
        self.plugin_bindings = dict(plugin_bindings)

    def rows(self) -> list[FieldRow]:
        return [
            *super().rows(),
            *(
                FieldRow(
                    key=action,
                    label=action.capitalize(),
                    description=_ACTION_DESCRIPTIONS[action],
                    default='',
                )
                for action in _ACTIONS
            ),
            *(
                FieldRow(key=action, label=action, description=binding.description, default='')
                for action, binding in self.plugin_bindings.items()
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
        if binding := self.plugin_bindings.get(row.key):
            return self.context.settings.plugin_bindings.get(row.key, binding.key)
        return '' if row.key == 'test' else super().current(row)

    def reset(self, row: FieldRow) -> str:
        if row.key in _ACTIONS:
            return ' '.join(_rebind(self.context, row.key, InputBindings().key(row.key)))
        if row.key in self.plugin_bindings:
            kept = {action: key for action, key in self.context.settings.plugin_bindings.items() if action != row.key}
            return self.context.set_setting(['input.plugin_bindings', json.dumps(kept)])
        return 'No captured key is saved.' if row.key == 'test' else super().reset(row)


def _rebind(context: CommandContext, action: InputAction, key: str) -> tuple[str, ...]:
    """Save `key` for `action` through the same validation as `/set`; an action holding `key` takes the old one."""
    bindings = context.settings.input_bindings
    if key in context.settings.plugin_bindings.values():
        return (f"A plugin's action already uses {key}.",)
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


async def choose_plugin_binding(
    dialogs: Dialogs, *, context: CommandContext, action: str, binding: KeyBinding
) -> Sequence[str]:
    """Save the key the user typed for a plugin's action."""
    bindings = context.settings.input_bindings
    taken = {canonical_key(bindings.key(other)) for other in _ACTIONS}

    def check(text: str) -> str | None:
        try:
            key = plugin_key(text)
        except ValueError as error:
            return str(error)
        return 'An /input action already uses that key.' if key in taken else None

    typed = await dialogs.text(
        title=f'Key for {action}',
        label='Key',
        placeholder=context.settings.plugin_bindings.get(action, binding.key),
        check=check,
        description=f'{binding.description}. One of {", ".join(BINDABLE_KEYS)}, or ctrl-x and a letter or digit. A key an /input action uses is refused.',
    )
    if typed is None:
        return ()
    saved = {**context.settings.plugin_bindings, action: plugin_key(typed)}
    return (context.set_setting(['input.plugin_bindings', json.dumps(saved)]),)


async def test_key(dialogs: Dialogs, *, start: Callable[[], None]) -> Sequence[str]:
    """Return input ownership to the composer before capturing keys."""
    start()
    return CloseMenu(['Test a key now. Ctrl+G closes; Ctrl+J is the newline fallback.'])


def input_menu(
    context: CommandContext,
    *,
    start_test: Callable[[], None],
    plugin_bindings: Sequence[tuple[str, KeyBinding]] = (),
) -> SettingsMenu:
    """Expose setup, remapping, calibration and per-row reset in one reachable menu."""
    return SettingsMenu(
        source=InputSource(context, plugin_bindings=plugin_bindings),
        actions={
            **{action: partial(choose_binding, context=context, action=action) for action in _ACTIONS},
            **{
                action: partial(choose_plugin_binding, context=context, action=action, binding=binding)
                for action, binding in plugin_bindings
            },
            'test': partial(test_key, start=start_test),
        },
    )

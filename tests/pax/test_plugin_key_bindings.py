"""Plugins bind keys to their own actions, and the user rebinds them in `/input`."""

import io
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import anyio
import pytest
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.input_bindings import plugin_key
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import KeyBinding, Plugin
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.ui.menus.input_menu import input_menu
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.test_live_prompt import editor

pytestmark = pytest.mark.anyio


class Keys(Plugin):
    """Binds a chord, a single key, and a key an `/input` action already uses."""

    ran: ClassVar[list[str]] = []
    done: ClassVar[anyio.Event]

    def get_key_bindings(self) -> Sequence[KeyBinding]:
        return (
            KeyBinding(name='select', key='ctrl-x a', description='Select text', run=self.select),
            KeyBinding(name='broken', key='f3', description='Fails', run=self.fail),
            KeyBinding(name='taken', key='enter', description='Never wins', run=self.select),
        )

    async def select(self) -> None:
        self.ran.append('select')
        self.done.set()

    async def fail(self) -> None:
        self.done.set()
        raise OSError('broke')


@pytest.mark.parametrize(('key', 'expected'), [('Ctrl-X A', 'ctrl-x a'), ('option-s', 'alt-s'), ('f3', 'f3')])
def test_plugin_key(key: str, expected: str) -> None:
    assert plugin_key(key) == expected


@pytest.mark.parametrize('key', ['a', 'ctrl-x ctrl-s', 'ctrl-x ab', 'ctrl-x '])
def test_plugin_key_rejects(key: str) -> None:
    with pytest.raises(ValueError):
        plugin_key(key)


def shell_with_keys(tmp_path: Path, output: io.StringIO) -> SessionRuntime[None, str]:
    return create_shell(
        Agent(TestModel()),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=output, width=120),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[PluginSettings(id='keys', factory=f'{__name__}:Keys')],
        project=ProjectSettings(),
        headless=True,
    )


async def test_a_bound_key_runs_the_action_and_input_rebinds_it(tmp_path: Path) -> None:
    Keys.ran.clear()
    Keys.done = anyio.Event()
    output = io.StringIO()
    shell = shell_with_keys(tmp_path, output)
    await shell.loader.load_all()
    chords = shell.plugin_chords()
    assert sorted(chords) == ['ctrl-x a', 'f3'], 'send keeps enter'

    async with editor() as (live, _, _):
        live.plugin_chords = shell.plugin_chords
        live.feed('ctrl-x')
        live.feed('a')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await Keys.done.wait()
    assert Keys.ran == ['select']

    menu = input_menu(shell.context, start_test=lambda: None, plugin_bindings=shell.loader.key_bindings())
    row = next(row for row in menu.source.rows() if row.key == 'keys.select')
    assert menu.source.current(row) == 'ctrl-x a'
    shell.context.set_setting(['input.plugin_bindings', '{"keys.select": "alt-s"}'])
    assert menu.source.current(row) == 'alt-s'
    assert sorted(shell.plugin_chords()) == ['alt-s', 'f3']
    menu.source.reset(row)
    assert menu.source.current(row) == 'ctrl-x a'

    Keys.done = anyio.Event()
    shell.plugin_chords()['f3']()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await Keys.done.wait()
    await shell.loader.close('exit')
    assert 'broke' in output.getvalue()

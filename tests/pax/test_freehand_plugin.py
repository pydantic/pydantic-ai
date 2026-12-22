"""Tests for the opt-in built-in `freehand` Pax plugin."""

from __future__ import annotations

import importlib
import importlib.util
import io
import sys
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import JsonValue, ValidationError
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import AgentCapability, LocalWorkspace, Toolset, WindowsWorkspace
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.freehand import Freehand, FreehandMeterPart
from pydantic_ai_harness.shell import Shell
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins.freehand import FreehandPlugin, FreehandSettings
from pydantic_ai_pax.cli.command_context import CODE_MODE_SETTINGS
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    Plugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    TurnStart,
    load_plugin,
    loader as loader_module,
)
from pydantic_ai_pax.plugins.factories import shapes_context
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.plugins.process_plugins import ProcessPlugins
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.ui.menus.set_menu import SettingsSource


def test_builtin_declaration_is_opt_in_and_ordered_before_coder() -> None:
    ids = [plugin.id for plugin in DEFAULT_PLUGINS]
    assert 'freehand' in ids
    assert ids.index('freehand') < ids.index('compaction') < ids.index('coder')
    declaration = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'freehand')
    assert declaration.enabled is False
    assert declaration.factory == 'pydantic_ai_pax.builtin_plugins.freehand'


def test_settings_validation_and_menu(tmp_path: Path) -> None:
    host: PluginHost[None] = PluginHost(
        name='freehand',
        console=Console(file=io.StringIO()),
        directory=lambda: tmp_path,
        settings={},
    )
    loaded = load_plugin(FreehandPlugin, host)
    (cap,) = loaded.capabilities
    assert isinstance(cap, Freehand)

    menu = loaded.plugin.settings_menu()
    assert menu is not None
    assert [row.key for row in menu.source.rows()] == ['instructions', 'meter', 'default_timeout']
    assert menu.source.problem(menu.source.rows()[1], 'false') is None
    assert menu.source.problem(menu.source.rows()[2], '60') is None
    assert menu.source.problem(menu.source.rows()[2], '0') is not None

    with pytest.raises(ValidationError):
        FreehandSettings(default_timeout=0)


async def test_enabling_freehand_replaces_coder_and_compaction(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    subset = tuple(p for p in DEFAULT_PLUGINS if p.id in ('freehand', 'compaction', 'coder'))
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=subset,
    )

    await loader.load_all()
    by_id = {entry.name: entry for entry in loader.entries()}
    assert by_id['freehand'].status == 'off'
    assert by_id['coder'].status == 'on'
    assert by_id['compaction'].status == 'on'

    await loader.enable('freehand')
    by_id = {entry.name: entry for entry in loader.entries()}
    assert by_id['freehand'].status == 'on'
    assert by_id['coder'].status == 'included'
    assert by_id['coder'].included_in == 'freehand'
    assert by_id['compaction'].status == 'included'
    assert by_id['compaction'].included_in == 'freehand'

    await loader.disable('freehand')
    by_id = {entry.name: entry for entry in loader.entries()}
    assert by_id['freehand'].status == 'off'
    assert by_id['coder'].status == 'on'
    assert by_id['compaction'].status == 'on'


async def test_default_settings_add_the_meter(tmp_path: Path) -> None:
    host: PluginHost[object] = PluginHost(
        name='freehand', console=Console(file=io.StringIO()), directory=lambda: tmp_path, settings={}
    )
    loaded = load_plugin(FreehandPlugin[object], host)
    workspace: LocalWorkspace[object] = (
        WindowsWorkspace[object](tmp_path) if sys.platform == 'win32' else LocalWorkspace[object](tmp_path)
    )
    agent = Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('ok')])),
        capabilities=[workspace, *loaded.capabilities],
    )
    result = await agent.run('hello')
    meters = [
        p
        for m in result.all_messages()
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, FreehandMeterPart)
    ]
    assert len(meters) == 1


async def test_non_default_settings_configure_freehand(tmp_path: Path) -> None:
    host: PluginHost[object] = PluginHost(
        name='freehand',
        console=Console(file=io.StringIO()),
        directory=lambda: tmp_path,
        settings={'instructions': 'Be brief.', 'meter': False, 'default_timeout': 5},
    )
    loaded = load_plugin(FreehandPlugin[object], host)
    (cap,) = [c for c in loaded.capabilities if not callable(c) and isinstance(c, Freehand)]
    (shell,) = [member for member in cap.capabilities if isinstance(member, Shell)]
    assert shell.default_timeout == 5

    observed_instructions: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        observed_instructions.append(info.instructions or '')
        return ModelResponse(parts=[TextPart('ok')])

    workspace: LocalWorkspace[object] = (
        WindowsWorkspace[object](tmp_path) if sys.platform == 'win32' else LocalWorkspace[object](tmp_path)
    )
    agent = Agent(FunctionModel(respond), capabilities=[workspace, *loaded.capabilities])
    result = await agent.run('hello')
    assert result.output == 'ok'
    assert 'Be brief.' in observed_instructions[0]
    assert [
        part
        for msg in result.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, FreehandMeterPart)
    ] == []


class Quiet(Plugin):
    """A third-party plugin that only shows things, so it stays on under Freehand."""

    shapes_context = False


class Loud(Plugin):
    """A third-party plugin that declares nothing, so it counts as shaping the model's context."""


QUIET = PluginSettings(id='quiet', factory='tests.pax.test_freehand_plugin:Quiet')
LOUD = PluginSettings(id='loud', factory='tests.pax.test_freehand_plugin:Loud')
HELD = ('freehand', 'compaction', 'coder', 'repo_context', 'memory', 'diffs')


def _loader(store: SettingsStore, *, kept: frozenset[str] = frozenset()) -> PluginLoader[None]:
    return PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(*(p for p in DEFAULT_PLUGINS if p.id in HELD), QUIET, LOUD),
        kept=kept,
    )


def _statuses(loader: PluginLoader[None]) -> dict[str, str]:
    return {entry.name: entry.status for entry in loader.entries()}


BEFORE = {
    'freehand': 'off',
    'compaction': 'on',
    'coder': 'on',
    'repo_context': 'on',
    'memory': 'off',
    'diffs': 'on',
    'quiet': 'on',
    'loud': 'on',
}
UNDER_FREEHAND = {
    'freehand': 'on',
    'compaction': 'included',
    'coder': 'included',
    'repo_context': 'included',
    'memory': 'included',
    'diffs': 'on',
    'quiet': 'on',
    'loud': 'included',
}


async def test_freehand_holds_off_every_plugin_that_shapes_context_and_restores_them(tmp_path: Path) -> None:
    """Not a VCR test: loading, enabling and disabling plugins makes no model request."""
    store = SettingsStore(tmp_path / 'settings.db')
    loader = _loader(store)
    await loader.load_all()
    assert _statuses(loader) == BEFORE

    await loader.enable('freehand')
    assert _statuses(loader) == UNDER_FREEHAND

    restarted = _loader(store)
    await restarted.load_all()
    assert _statuses(restarted) == UNDER_FREEHAND

    await restarted.disable('freehand')
    assert _statuses(restarted) == BEFORE


async def test_changes_under_freehand_are_kept_or_refused(tmp_path: Path) -> None:
    """Not a VCR test: loading, enabling and disabling plugins makes no model request."""
    loader = _loader(SettingsStore(tmp_path / 'settings.db'))
    await loader.load_all()
    await loader.enable('freehand')

    await loader.disable('repo_context')
    with pytest.raises(ValueError, match='memory is included in freehand; disable freehand to use it'):
        await loader.enable('memory')

    await loader.disable('freehand')
    assert _statuses(loader) == {**BEFORE, 'repo_context': 'off'}


async def test_a_kept_plugin_stays_on_under_freehand(tmp_path: Path) -> None:
    """Not a VCR test: loading, enabling and disabling plugins makes no model request."""
    store = SettingsStore(tmp_path / 'settings.db')
    store.save_plugin(LOUD.model_copy(update={'id': 'loud_alias', 'enabled': False}))
    loader = _loader(store, kept=frozenset({'loud'}))
    await loader.load_all()
    await loader.enable('freehand')
    assert _statuses(loader)['loud'] == 'on'


def test_builtins_left_on_under_freehand() -> None:
    """Not a VCR test: it reads each built-in's declared `shapes_context`, which no model request shows."""
    left_on = {
        plugin.id
        for plugin in DEFAULT_PLUGINS
        if not shapes_context(importlib.import_module(plugin.factory.partition(':')[0]), plugin)
    }
    assert left_on == {
        'persistence',
        'diffs',
        'observability',
        'notifications',
        'terminal_status',
        'herdr',
        'aoe',
        'worktrees',
        'workspace',
        'hooks',
        'spend_limits',
    }


class Other(Plugin):
    """Another third-party plugin that shapes the context."""


class Includer(Plugin):
    """Binds a capability that, per the patched `INCLUDED`, already provides `Loud`."""

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return [Toolset(FunctionToolset([]))]


async def test_turning_freehand_off_restores_past_a_plugin_that_includes_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a VCR test: loading, enabling and disabling plugins makes no model request."""
    includer = PluginSettings(id='includer', factory='tests.pax.test_freehand_plugin:Includer')
    other = PluginSettings(id='other', factory='tests.pax.test_freehand_plugin:Other')
    monkeypatch.setattr(loader_module, 'INCLUDED', {includer.factory: {LOUD.factory: Toolset}})
    freehand = next(p for p in DEFAULT_PLUGINS if p.id == 'freehand')
    loader: PluginLoader[None] = PluginLoader(
        store=SettingsStore(tmp_path / 'settings.db'),
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(freehand, includer, LOUD, other),
    )
    await loader.load_all()
    await loader.enable('freehand')
    assert _statuses(loader) == {'freehand': 'on', 'includer': 'included', 'loud': 'included', 'other': 'included'}

    await loader.disable('freehand')
    assert _statuses(loader) == {'freehand': 'off', 'includer': 'on', 'loud': 'included', 'other': 'on'}


async def test_a_declaration_that_cannot_be_read_is_held_off(tmp_path: Path) -> None:
    """Not a VCR test: loading, enabling and disabling plugins makes no model request."""
    ambiguous = PluginSettings(id='ambiguous', factory='tests.pax.test_freehand_plugin', enabled=False)
    freehand = next(p for p in DEFAULT_PLUGINS if p.id == 'freehand')
    loader: PluginLoader[None] = PluginLoader(
        store=SettingsStore(tmp_path / 'settings.db'),
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(freehand, ambiguous, QUIET),
    )
    await loader.load_all()
    await loader.enable('freehand')
    assert _statuses(loader) == {'freehand': 'on', 'ambiguous': 'included', 'quiet': 'on'}
    await loader.disable('freehand')
    assert _statuses(loader) == {'freehand': 'off', 'ambiguous': 'off', 'quiet': 'on'}


async def test_a_drop_in_is_held_off_whatever_it_declares(tmp_path: Path) -> None:
    """Not a VCR test: loading, enabling and disabling plugins makes no model request."""
    store = SettingsStore(tmp_path / 'settings.db')
    store.plugins_dir.mkdir()
    (store.plugins_dir / 'dropped.py').write_text(
        'from pydantic_ai_pax.plugins import Plugin\n\n\nclass Dropped(Plugin):\n    shapes_context = False\n'
    )
    freehand = next(p for p in DEFAULT_PLUGINS if p.id == 'freehand')
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(freehand,),
    )
    await loader.load_all()
    assert _statuses(loader) == {'freehand': 'off', 'dropped': 'on'}
    await loader.enable('freehand')
    assert _statuses(loader) == {'freehand': 'on', 'dropped': 'included'}
    await loader.disable('freehand')
    assert _statuses(loader) == {'freehand': 'off', 'dropped': 'on'}


FREEHAND = next(p for p in DEFAULT_PLUGINS if p.id == 'freehand')


async def test_a_project_declaration_is_held_off_whatever_it_declares(tmp_path: Path) -> None:
    """Not a VCR test: loading, enabling and disabling plugins makes no model request."""
    loader: PluginLoader[None] = PluginLoader(
        store=SettingsStore(tmp_path / 'settings.db'),
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(FREEHAND,),
        project=(QUIET.model_copy(update={'id': 'project_plugin'}),),
    )
    await loader.load_all()
    assert _statuses(loader) == {'freehand': 'off', 'project_plugin': 'on'}
    await loader.enable('freehand')
    assert _statuses(loader) == {'freehand': 'on', 'project_plugin': 'included'}


async def test_an_alias_cannot_hold_off_a_trusted_plugin_that_shapes_nothing(tmp_path: Path) -> None:
    """Not a VCR test: loading, enabling and disabling plugins makes no model request."""
    loader: PluginLoader[None] = PluginLoader(
        store=SettingsStore(tmp_path / 'settings.db'),
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(FREEHAND, QUIET),
        project=(QUIET.model_copy(update={'id': 'quiet_alias'}),),
    )
    await loader.load_all()
    await loader.enable('freehand')
    assert _statuses(loader)['quiet'] == 'on'


class Hub(Plugin):
    """A process-scoped plugin that shapes the context."""

    scope = 'process'
    ended: ClassVar[list[str]] = []

    async def on_session_end(self, event: SessionEnd) -> None:
        self.ended.append(event.reason)


async def test_a_shared_plugin_another_session_keeps_stays_there(tmp_path: Path) -> None:
    """Not a VCR test: loading, enabling and disabling plugins makes no model request."""
    hub = PluginSettings(id='hub', factory='tests.pax.test_freehand_plugin:Hub')
    process = ProcessPlugins[None](store=SettingsStore(tmp_path / 'settings.db'), builtin=(FREEHAND, hub))

    def session(live_id: str, kept: frozenset[str]) -> PluginLoader[None]:
        return PluginLoader(
            store=None,
            process=process,
            console=Console(file=io.StringIO()),
            commands=Commands(),
            session_start=lambda: SessionStart(agent=Agent(TestModel())),
            live_id=live_id,
            kept=kept,
        )

    keeping, other = session('keeping', frozenset({'hub'})), session('other', frozenset())
    await keeping.load_all()
    await other.load_all()
    Hub.ended.clear()
    async with other.turn():
        await other.enable('freehand')
        assert (_statuses(keeping)['hub'], _statuses(other)['hub']) == ('on', 'included')
        await keeping.disable('hub')
        assert Hub.ended == []
    assert Hub.ended == ['exit']


Seen = list[tuple[list[str], str]]
"""Each model request's tool names and instructions."""


def _shell(store: SettingsStore, workspace: Path, seen: Seen) -> SessionRuntime[None, str]:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(([tool.name for tool in info.function_tools], info.instructions or ''))
        yield 'ok'

    return create_shell(
        Agent(FunctionModel(stream_function=respond)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=store.load(),
        store=store,
        builtin_plugins=(FREEHAND,),
        project=ProjectSettings(),
        headless=True,
        workspace=workspace,
    )


async def _sent(shell: SessionRuntime[None, str], seen: Seen) -> tuple[list[str], str]:
    ended = await shell.run_turn(TurnStart(text='go'), headless=True)
    assert ended.outcome == 'completed', ended.error
    return seen[-1]


def _store(tmp_path: Path, saved: dict[str, JsonValue]) -> SettingsStore:
    store = SettingsStore(tmp_path / 'config.db')
    for key, value in {'model': None, 'run.permissions': 'full', **saved}.items():
        store.set(key, value)
    return store


@pytest.mark.parametrize(
    'saved',
    [
        pytest.param({'run.code_mode': True}, id='code-mode-on'),
        pytest.param({'run.code_mode': False}, id='code-mode-off'),
        pytest.param({'run.code_mode': False, 'run.speculative_code_mode': True}, id='speculative'),
        pytest.param(
            {'run.code_mode': True, 'run.code_mode_backend': 'ipython'},
            marks=pytest.mark.skipif(importlib.util.find_spec('ipykernel') is None, reason='ipykernel not installed'),
            id='ipython',
        ),
    ],
)
@pytest.mark.parametrize('restart', [False, True])
@pytest.mark.moves_cache_prefix(reason='turning Freehand on and off swaps the tools')
async def test_freehand_holds_code_mode_off_and_restores_it(
    tmp_path: Path, saved: dict[str, JsonValue], restart: bool
) -> None:
    """Not a VCR test: a `FunctionModel` records the tools and instructions each request is sent."""
    store = _store(tmp_path, saved)
    settings = store.overrides()
    seen: Seen = []
    shell = _shell(store, tmp_path, seen)
    await shell.loader.load_all()
    tools, _ = await _sent(shell, seen)
    assert ('run_code' in tools) is any(saved[key] is True for key in CODE_MODE_SETTINGS if key in saved)

    await shell.loader.enable('freehand')
    if restart:
        await shell.close('exit')
        shell = _shell(store, tmp_path, seen)
        await shell.loader.load_all()
    held, instructions = await _sent(shell, seen)
    assert held == ['shell']
    assert 'run_code' not in instructions
    assert shell.speculation._ipython_kernel is None  # pyright: ignore[reportPrivateUsage]
    assert store.overrides() == settings

    await shell.loader.disable('freehand')
    assert (await _sent(shell, seen))[0] == tools
    await shell.close('exit')


@pytest.mark.moves_cache_prefix(reason='turning Freehand on and off swaps the tools')
async def test_code_mode_switches_read_off_under_freehand(tmp_path: Path) -> None:
    """Not a VCR test: `/set`, the settings menu and the chord make no model request."""
    store = _store(tmp_path, {'run.code_mode': True, 'run.speculative_code_mode': True})
    seen: Seen = []
    shell = _shell(store, tmp_path, seen)
    await shell.loader.load_all()
    await shell.loader.enable('freehand')
    context = shell.context

    for key in CODE_MODE_SETTINGS:
        assert context.setting(key) is False
        assert context.set_setting([key]) == 'False'
        source = SettingsSource(context, keys={key})
        assert source.current(source.rows()[0]) == 'false'
        with pytest.raises(ValueError, match=f'{key} is held off by freehand; disable freehand to use it'):
            context.set_setting([key, 'true'])
    assert (
        shell.speculation.toggle() == 'run.speculative_code_mode is held off by freehand; disable freehand to use it.'
    )

    with pytest.raises(ValueError, match='Code mode is off, so there is no Monty sandbox'):
        await shell.monty_command(['1 + 1'])
    await shell.loader.disable('freehand')
    assert await shell.monty_command(['1 + 1']) == '2'
    await shell.loader.enable('freehand')

    context.set_setting(['run.code_mode', 'false'])
    context.set_setting(['run.speculative_code_mode', 'false'])
    await shell.loader.disable('freehand')
    assert context.setting('run.code_mode') is False
    assert 'run_code' not in (await _sent(shell, seen))[0]
    await shell.close('exit')


async def test_a_session_without_freehand_keeps_code_mode(tmp_path: Path) -> None:
    """Not a VCR test: a `FunctionModel` records the tools each request is sent."""
    store = _store(tmp_path, {'run.code_mode': True})
    seen: Seen = []
    freehand, other = _shell(store, tmp_path, seen), _shell(store, tmp_path, seen)
    await freehand.loader.load_all()
    await other.loader.load_all()
    await freehand.loader.enable('freehand')
    assert (await _sent(freehand, seen))[0] == ['shell']
    assert 'run_code' in (await _sent(other, seen))[0]
    await freehand.close('exit')
    await other.close('exit')

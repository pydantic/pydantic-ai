"""Tests for the opt-in built-in `freehand` Pax plugin."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError
from rich.console import Console

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace, WindowsWorkspace
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.freehand import Freehand, FreehandMeterPart
from pydantic_ai_harness.shell import Shell
from pydantic_ai_pax import DEFAULT_PLUGINS
from pydantic_ai_pax.builtin_plugins.freehand import FreehandPlugin, FreehandSettings
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import PluginHost, SessionStart, load_plugin
from pydantic_ai_pax.plugins.loader import PluginLoader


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

"""`/plugins` offers only the curated built-ins; other capabilities are added on purpose."""

import asyncio
import io
import sqlite3
from collections.abc import AsyncIterator, Coroutine, Sequence
from contextlib import closing
from pathlib import Path

import pytest
from rich.console import Console
from termflow.tui import MenuItem

from pydantic_ai import Agent
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    CombinedCapability,
    CompactionRequest,
    CompactionResult,
    Instrumentation,
    NativeCompaction,
    ProcessHistory,
    WrapperCapability,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import RunContext
from pydantic_ai_harness import Coder
from pydantic_ai_harness.compaction import (
    ClearToolResults,
    FallbackCompaction,
    RelevanceCompaction,
    SlidingWindowCompaction,
)
from pydantic_ai_pax import DEFAULT_PLUGINS, chat
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin, CoderSettings
from pydantic_ai_pax.cli import headless
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import SessionStart, SessionStartReason
from pydantic_ai_pax.plugins.compatibility import AGENT_OWNER, agent_included
from pydantic_ai_pax.plugins.loader import PluginError, PluginLoader
from pydantic_ai_pax.runtime.session import agent_capabilities
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui.menus.plugin_menu import Configure, PluginMenu
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY
from tests.pax.cli_runner import CliRunner
from tests.pax.test_app_edges import inputs
from tests.pax.test_coder_plugin import _ReportedInput  # pyright: ignore[reportPrivateUsage]

CURATED = {
    'coder',
    'freehand',
    'ask_user',
    'repo_context',
    'compaction',
    'current_time',
    'label_cross_model_history',
    'refinement',
    'advisor',
    'memory',
    'system_one',
    'detect_loops',
    'plugin_loading',
    'planning',
    'persistence',
    'timers',
    'diffs',
    'observability',
    'notifications',
    'terminal_status',
    'hooks',
    'herdr',
    'aoe',
    'mcp',
    'day_ai',
    'ordinal',
    'github',
    'google_workspace',
    'pylon',
    'notion',
    'slack',
    'logfire_mcp',
    'posthog',
    'grain',
    'linear',
    'pydantic_ai_docs',
    'browser',
    'macroscope',
    'web',
    'web_search',
    'workspace',
    'spend_limits',
    'worktrees',
}
OPT_IN = {
    'advisor',
    'aoe',
    'browser',
    'day_ai',
    'freehand',
    'github',
    'google_workspace',
    'grain',
    'linear',
    'logfire_mcp',
    'macroscope',
    'memory',
    'notion',
    'ordinal',
    'planning',
    'posthog',
    'pydantic_ai_docs',
    'pylon',
    'slack',
    'spend_limits',
    'web',
    'web_search',
    'worktrees',
}


class Menu:
    def replace_items(self, items: Sequence[MenuItem]) -> None:
        self.items = items


def _loader(
    store: SettingsStore, builtin: Sequence[PluginSettings], *, project: Sequence[PluginSettings] = ()
) -> PluginLoader[None]:
    return PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=builtin,
        project=project,
    )


def _apply(action: Coroutine[object, object, object]) -> None:
    asyncio.run(action)


def test_builtins_are_the_curated_set_with_opt_in_integrations_off() -> None:
    assert sorted(plugin.id for plugin in DEFAULT_PLUGINS) == sorted(CURATED)
    assert {plugin.id for plugin in DEFAULT_PLUGINS if not plugin.enabled} == OPT_IN


def test_menu_offers_no_uncurated_harness_capabilities(tmp_path: Path) -> None:
    menu = PluginMenu(_loader(SettingsStore(tmp_path / 'settings.db'), DEFAULT_PLUGINS), apply=_apply)
    *rows, _save_and_close = menu.items()
    assert {item.value for item in rows} == CURATED | OPT_IN


async def test_coder_keeps_the_plugins_it_includes_off(tmp_path: Path) -> None:
    """`coder` includes delegation, so `subagents` greys out; `compaction` runs alongside it."""
    store = SettingsStore(tmp_path / 'settings.db')
    # A row saved from the former harness catalog, under the id it offered.
    store.save_plugin(PluginSettings(id='subagents', factory='pydantic_ai_harness.subagents:SubAgents', enabled=False))
    coder, compaction = (
        next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == name) for name in ('coder', 'compaction')
    )
    delegating = coder.model_copy(update={'settings': {**coder.settings, 'sub_agents': True}})
    plugins = _loader(store, (delegating, compaction))
    menu = PluginMenu(plugins, apply=_apply)
    try:
        await plugins.load_all()
        assert {entry.name: entry.state for entry in plugins.entries()} == {
            'coder': 'enabled, loaded',
            'compaction': 'enabled, loaded',
            'subagents': 'included in coder',
        }
        _coder, compaction_row, greyed_subagents, _save_and_close = menu.items()
        assert not compaction_row.disabled and greyed_subagents.disabled
        assert greyed_subagents.label.split() == ['○', 'subagents', 'off', 'in', 'coder']
        with pytest.raises(ValueError, match='subagents is included in coder; disable coder to use it'):
            await plugins.enable('subagents')
        assert not store.plugins()[0].enabled, 'a refused enable saves nothing'
        with pytest.raises(ValueError, match='subagents is included in coder; disable coder to use it'):
            await plugins.configure('subagents')

        await plugins.disable('coder')
        states = {entry.name: entry.state for entry in plugins.entries()}
        assert states == {'coder': 'disabled', 'compaction': 'enabled, loaded', 'subagents': 'disabled'}
        await plugins.enable('coder')
        assert plugins.entries()[2].state == 'included in coder'
        assert (await plugins.remove('coder')).startswith('coder is built in')
        assert plugins.entries()[2].state == 'included in coder'
        assert await plugins.remove('subagents') == 'Removed subagents.'
    finally:
        await plugins.close('exit')


async def test_compaction_is_on_beside_coder_with_one_chain(tmp_path: Path) -> None:
    """`coder` binds no history compaction, so the built-in chain and `/compact` are on, once."""
    store = SettingsStore(tmp_path / 'settings.db')
    coder, compaction = (
        next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == name) for name in ('coder', 'compaction')
    )
    assert compaction.enabled
    commands = Commands()
    plugins = PluginLoader[None](
        store=store,
        console=Console(file=io.StringIO()),
        commands=commands,
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(coder, compaction),
    )

    def chains() -> int:
        return sum(isinstance(capability, FallbackCompaction) for capability in plugins.capabilities())

    try:
        await plugins.load_all()
        assert [entry.state for entry in plugins.entries()] == ['enabled, loaded', 'enabled, loaded']
        assert chains() == 1 and 'compact' in commands
        # Enabling or loading it again is a no-op: no second chain, no duplicate `/compact`.
        await plugins.enable('compaction')
        await plugins.load_all()
        assert chains() == 1 and 'compact' in commands
        assert store.plugins()[0].enabled
    finally:
        await plugins.close('exit')


async def test_coder_binding_history_compaction_keeps_compaction_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `coder` that compacts history itself includes `compaction`, so two chains never run."""
    store = SettingsStore(tmp_path / 'settings.db')
    coder, compaction = (
        next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == name) for name in ('coder', 'compaction')
    )
    get_capabilities = CoderPlugin.get_capabilities

    def compacting(self: CoderPlugin[None]) -> Sequence[AgentCapability[None]]:
        return (*get_capabilities(self), SlidingWindowCompaction[None]())

    monkeypatch.setattr(CoderPlugin, 'get_capabilities', compacting)
    reasons: list[tuple[str, SessionStartReason]] = []
    load = PluginLoader.load

    async def recording(
        self: PluginLoader[None], name: str, *, reason: SessionStartReason, fresh: bool = False
    ) -> None:
        reasons.append((name, reason))
        await load(self, name, reason=reason, fresh=fresh)

    monkeypatch.setattr(PluginLoader, 'load', recording)
    commands = Commands()
    plugins = PluginLoader[None](
        store=store,
        console=Console(file=io.StringIO()),
        commands=commands,
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(coder, compaction),
    )
    try:
        await plugins.load_all()
        assert plugins.entries()[1].state == 'included in coder' and 'compact' not in commands
        with pytest.raises(ValueError, match='compaction is included in coder; disable coder to use it'):
            await plugins.enable('compaction')
        with pytest.raises(ValueError, match='compaction is included in coder'):
            await plugins.command(['add', 'compaction', 'pydantic_ai_pax.builtin_plugins.compaction'])
        with pytest.raises(ValueError, match='compaction is included in coder; disable coder to use it'):
            await plugins.configure('compaction')
        assert store.plugins() == [], 'a refused enable or add saves nothing'
        await plugins.disable('coder')
        assert plugins.entries()[1].state == 'enabled, loaded' and 'compact' in commands
        assert reasons[-1] == ('compaction', 'enabled'), 'released by the plugin that included it'
        await plugins.enable('coder')
        assert plugins.entries()[1].state == 'included in coder' and 'compact' not in commands
    finally:
        await plugins.close('exit')


async def test_coder_without_sub_agents_leaves_subagents_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`coder` binds no `SubAgents` with `sub_agents` off, so a separate one still delegates."""
    store = SettingsStore(tmp_path / 'settings.db')
    store.save_plugin(PluginSettings(id='subagents', factory='pydantic_ai_harness.sub_agents:SubAgents'))
    coder = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder')
    plugins = _loader(store, (coder.model_copy(update={'settings': {**coder.settings, 'sub_agents': False}}),))

    def configure_sub_agents(enabled: bool) -> None:
        loaded = plugins.entries()[0].loaded
        assert loaded is not None

        async def save() -> str:
            loaded.host.save_settings(CoderSettings(sub_agents=enabled))
            return 'saved'

        monkeypatch.setattr(loaded.plugin, 'configure', save)

    try:
        await plugins.load_all()
        assert [entry.state for entry in plugins.entries()] == ['enabled, loaded', 'enabled, loaded']

        configure_sub_agents(True)
        await plugins.configure('coder')
        assert plugins.entries()[1].state == 'included in coder'

        configure_sub_agents(False)
        await plugins.configure('coder')
        assert plugins.entries()[1].state == 'enabled, loaded'
    finally:
        await plugins.close('exit')


async def test_failed_coder_reload_brings_back_what_it_included(tmp_path: Path) -> None:
    """A `coder` that no longer loads includes nothing, so a separate `SubAgents` runs again."""
    store = SettingsStore(tmp_path / 'settings.db')
    store.save_plugin(PluginSettings(id='subagents', factory='pydantic_ai_harness.sub_agents:SubAgents'))
    coder = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder')
    delegating = coder.model_copy(update={'settings': {**coder.settings, 'sub_agents': True}})
    plugins = _loader(store, (delegating,))
    try:
        await plugins.load_all()
        assert plugins.entries()[1].state == 'included in coder'
        store.save_plugin(coder.model_copy(update={'settings': {'sub_agents': 'yes'}}))
        with pytest.raises(PluginError):
            await plugins.reload('coder')
        assert [entry.loaded is not None for entry in plugins.entries()] == [False, True]
    finally:
        await plugins.close('exit')


async def test_disabling_coder_loads_the_rest_when_one_it_included_fails(tmp_path: Path) -> None:
    """A released plugin that fails to load is reported without stopping the others."""
    store = SettingsStore(tmp_path / 'settings.db')
    factory = 'pydantic_ai_harness.sub_agents:SubAgents'
    store.save_plugin(PluginSettings(id='broken_subagents', factory=factory, settings={'nonsense': True}))
    store.save_plugin(PluginSettings(id='subagents', factory=factory))
    coder = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder')
    delegating = coder.model_copy(update={'settings': {**coder.settings, 'sub_agents': True}})
    plugins = _loader(store, (delegating,))
    try:
        await plugins.load_all()
        await plugins.disable('coder')
        states = {entry.name: entry.state for entry in plugins.entries()}
        assert states['broken_subagents'].startswith('enabled, failed:')
        assert (states['coder'], states['subagents']) == ('disabled', 'enabled, loaded')
    finally:
        await plugins.close('exit')


_COMPACTION_FACTORY = 'pydantic_ai_pax.builtin_plugins.compaction'
COMPACTING_AGENT = Agent(
    TestModel(call_tools=[], custom_output_text='done'),
    capabilities=[FallbackCompaction([SlidingWindowCompaction()])],
)
"""An agent with its own history compaction, so `compaction` is marked included in `the agent`."""


def test_agent_with_compaction_skips_compaction_plugin_in_terminal(tmp_path: Path, run_cli: CliRunner) -> None:
    """An agent with its own history compaction skips `-x compaction` with a notice and refuses `/plugins enable`."""
    store = SettingsStore(tmp_path / 'config.db')
    result = run_cli(
        '--database',
        str(store.path),
        '-a',
        'tests.pax.test_builtin_plugins:COMPACTING_AGENT',
        '-x',
        'compaction',
        cwd=tmp_path,
        input='/plugins list\r/plugins enable compaction\r/exit\r',
    )
    assert result.returncode == 0, result.stderr
    stdout = ' '.join(result.stdout.split())
    assert 'Skipped plugin compaction: the agent already provides it.' in stdout
    assert 'compaction: pydantic_ai_pax.builtin_plugins.compaction (built-in) (included in the agent)' in stdout
    assert 'compaction is already provided by the agent.' in stdout


async def test_agent_with_compaction_skips_compaction_plugin_in_headless(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    store = SettingsStore(tmp_path / 'config.db')
    # Named after `web` alphabetically so `web` loads first and includes it (plugin-included, no agent notice).
    store.save_plugin(
        PluginSettings(id='z_menu', factory='pydantic_ai_pax.builtin_plugins.ask_user_menu', enabled=False)
    )
    capsys.readouterr()
    assert (
        await headless.run_headless(
            text='go',
            settings=Settings(model=None, code_mode=False),
            store=store,
            project=ProjectSettings(),
            agent=COMPACTING_AGENT,
            only_plugins=frozenset(),
            launch_plugins=['compaction', 'web', 'z_menu'],
        )
        == 0
    )
    captured = capsys.readouterr()
    assert captured.out.strip() == 'done'
    assert 'Skipped plugin compaction: the agent already provides it.' in captured.err
    assert 'z_menu' not in captured.err


@pytest.mark.parametrize(
    ('capabilities', 'expected'),
    [
        pytest.param([], frozenset[str](), id='plain-agent'),
        pytest.param([Coder()], frozenset[str](), id='coder-without-compaction'),
        pytest.param([ProcessHistory(lambda _ctx, messages: messages)], frozenset[str](), id='process-history'),
        pytest.param([NativeCompaction()], frozenset[str](), id='native-compaction'),
        pytest.param(
            [FallbackCompaction([SlidingWindowCompaction()])], frozenset({_COMPACTION_FACTORY}), id='fallback'
        ),
        pytest.param([RelevanceCompaction(TestModel())], frozenset({_COMPACTION_FACTORY}), id='relevance'),
        pytest.param(
            [CombinedCapability([SlidingWindowCompaction()])],
            frozenset({_COMPACTION_FACTORY}),
            id='combined-compaction',
        ),
        pytest.param(
            [WrapperCapability(wrapped=SlidingWindowCompaction())],
            frozenset({_COMPACTION_FACTORY}),
            id='wrapped-compaction',
        ),
    ],
)
async def test_agent_included_detects_history_compaction(
    tmp_path: Path, capabilities: Sequence[AgentCapability[None]], expected: frozenset[str]
) -> None:
    agent = Agent(TestModel(), deps_type=type(None), capabilities=capabilities)
    assert agent_included(agent_capabilities(agent) or ()) == expected
    shell = create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=DEFAULT_PLUGINS,
        project=ProjectSettings(),
        headless=True,
        only_plugins=frozenset(),
        launch_plugins=['compaction'],
    )
    compaction = next(entry for entry in shell.loader.entries() if entry.name == 'compaction')
    assert compaction.included_in == (AGENT_OWNER if expected else None)
    await shell.close('exit')


def test_agent_included_visits_nested_wrappers_once() -> None:
    """Wrappers around combined capabilities, nested deep, are scanned in linear time."""
    capability: AbstractCapability[None] = Coder()
    for _ in range(40):
        capability = WrapperCapability(wrapped=CombinedCapability([capability]))
    assert agent_included([capability]) == frozenset()


async def test_agent_compaction_skip_notice_prints_once_across_restart_and_siblings(tmp_path: Path) -> None:
    """`restart()` and sibling sessions in the same process do not repeat the agent compaction skip notice."""
    first_out, second_out = io.StringIO(), io.StringIO()
    store = SettingsStore(tmp_path / 'config.db')
    first = create_shell(
        COMPACTING_AGENT,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=first_out, width=200),
        settings=None,
        store=store,
        builtin_plugins=DEFAULT_PLUGINS,
        project=ProjectSettings(),
        headless=True,
        only_plugins=frozenset(),
        launch_plugins=['compaction'],
    )
    second = create_shell(
        COMPACTING_AGENT,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=second_out, width=200),
        settings=None,
        store=None,
        builtin_plugins=[],
        project=ProjectSettings(),
        headless=True,
        process=first.process,
    )
    notice = 'Skipped plugin compaction: the agent already provides it.'
    await first.loader.load_all()
    assert first_out.getvalue().count(notice) == 1
    compaction_row = next(item for item in PluginMenu(first.loader, apply=_apply).items() if item.value == 'compaction')
    assert compaction_row.disabled and compaction_row.label.split() == ['○', 'compaction', 'off', 'in', 'the', 'agent']
    await first.loader.restart(project=())
    assert first_out.getvalue().count(notice) == 1
    await second.loader.load_all()
    assert second_out.getvalue() == ''
    for shell in (second, first):
        await shell.close('exit')


def test_saved_logfire_opens_observability_setup_when_enabled(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    store.save_plugin(
        PluginSettings(
            id='logfire',
            factory='pydantic_ai_pax.builtin_plugins.logfire',
            enabled=False,
            settings={'send_to_logfire': False, 'include_content': False},
        )
    )
    builtin = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'observability')
    plugins = _loader(store, (builtin,))
    menu = PluginMenu(plugins, apply=_apply)
    item, _save_and_close = menu.items()
    assert item.value == 'observability' and '○ observability' in item.label
    assert plugins.entries()[0].state == 'disabled'
    try:
        result = menu.toggle(Menu(), item)
        assert result is not None and result.item is not None
        assert result.item.value == Configure('observability')
        assert len(plugins.entries()) == 1
        assert sum(isinstance(capability, Instrumentation) for capability in plugins.capabilities()) == 1
        (saved,) = store.plugins()
        assert saved.id == 'observability' and saved.enabled
        assert saved.settings == {'send_to_logfire': False, 'include_content': False}
        assert menu.toggle(Menu(), item) is None
        assert not store.plugins()[0].enabled
    finally:
        asyncio.run(plugins.close('exit'))


@pytest.mark.parametrize('source', ['project', 'folder', 'builtin'])
async def test_legacy_logfire_sources_share_one_runtime_identity(tmp_path: Path, source: str) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    legacy = PluginSettings(
        id='logfire',
        factory='pydantic_ai_pax.builtin_plugins.logfire',
        enabled=False,
        settings={'send_to_logfire': False, 'include_content': False},
    )
    project: tuple[PluginSettings, ...] = (legacy,)
    if source == 'folder':
        store.plugins_dir.mkdir()
        path = store.plugins_dir / 'logfire.py'
        path.write_text(
            'from pydantic_ai_pax.builtin_plugins.logfire import LogfirePlugin\n\n\n'
            'class Observability(LogfirePlugin):\n'
            '    pass\n'
        )
        store.save_plugin(legacy.model_copy(update={'path': str(path)}))
        project = ()
    builtin = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'observability')
    if source == 'builtin':
        builtin = legacy.model_copy(update={'enabled': True})
        store.save_plugin(legacy)
        project = ()
    plugins = _loader(store, (builtin,), project=project)
    try:
        await plugins.load_all()
        assert [entry.name for entry in plugins.entries()] == ['observability']
        assert not plugins.capabilities()
        await plugins.enable('observability')
        assert sum(isinstance(capability, Instrumentation) for capability in plugins.capabilities()) == 1
        await plugins.disable('observability')
        assert not plugins.capabilities()
        assert not store.plugins()[0].enabled
    finally:
        await plugins.close('exit')


async def test_legacy_logfire_add_replaces_observability_without_duplicate_hosts(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    builtin = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'observability')
    plugins = _loader(store, (builtin.model_copy(update={'settings': {'send_to_logfire': False}}),))
    try:
        await plugins.load_all()
        message = await plugins.command(['add', 'logfire', 'pydantic_ai_harness.tool_output_limits:ToolOutputLimits'])
        assert message == 'Replaced built-in observability.'
        await plugins.load_all()
        assert [entry.name for entry in plugins.entries()] == ['observability']
        assert len(plugins.capabilities()) == 1
        assert await plugins.command(['disable', 'logfire']) == 'Disabled observability.'
        assert not plugins.capabilities()
    finally:
        await plugins.close('exit')


async def test_old_sandbox_and_workspaces_ids_reach_workspace_and_worktrees(tmp_path: Path) -> None:
    """Rows saved under the old ids load as the new plugins and stay stored there. Local settings: no VCR."""
    store = SettingsStore(tmp_path / 'settings.db')
    renamed = tuple(plugin for plugin in DEFAULT_PLUGINS if plugin.id in ('workspace', 'worktrees'))
    sandbox = next(plugin for plugin in renamed if plugin.id == 'workspace')
    store.save_plugin(sandbox.model_copy(update={'id': 'sandbox', 'enabled': False}))
    plugins = _loader(store, renamed)
    try:
        await plugins.load_all()
        assert {entry.name: entry.loaded is not None for entry in plugins.entries()} == {
            'workspace': False,
            'worktrees': False,
        }
        assert await plugins.command(['enable', 'sandbox']) == (
            'Enabled workspace.\nConfigure Workspace settings from a terminal: /plugins configure workspace'
        )
        assert (await plugins.command(['enable', 'workspaces'])).startswith('Enabled worktrees.')
        assert [entry.name for entry in plugins.entries()] == ['workspace', 'worktrees']
        with closing(sqlite3.connect(store.path)) as connection:
            stored = {row[0] for row in connection.execute('SELECT id FROM plugins')}
        assert stored == {'sandbox', 'workspaces'}, 'stored under the old ids, which older builds read'
    finally:
        await plugins.close('exit')


def test_capability_saved_from_the_old_catalog_still_loads(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'settings.db')
    store.save_plugin(
        PluginSettings(
            id='tool_output_limits',
            factory='pydantic_ai_harness.tool_output_limits:ToolOutputLimits',
            enabled=True,
        )
    )
    plugins = _loader(store, ())
    asyncio.run(plugins.load_all())
    assert len(plugins.capabilities()) == 1
    menu = PluginMenu(plugins, apply=_apply)
    item, _save_and_close = menu.items()
    assert 'built-in' not in menu.details(item)
    assert 'installed' in item.description and 'on' in item.description
    menu.remove(Menu(), item)
    assert store.plugins() == []
    assert plugins.entries() == []
    assert plugins.capabilities() == []


class _RecordCompactions(AbstractCapability[None]):
    def __init__(self) -> None:
        self.handlers: list[str] = []

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[object]) -> AgentRunResult[object]:
        self.handlers.extend(compaction.handler for compaction in result.compactions)
        return result


@pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
async def test_default_plugins_summarize_in_a_long_tool_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The summarizer runs in a tool loop, and `coder`'s small clears don't rewrite the cache before it.

    Before `ClearToolResults` declined small threshold clears, the first handler to answer a compaction request won, so
    with `coder` first the summarizer never ran in a tool loop. Between `coder`'s 70% and the chain's threshold,
    clearing one result at a time frees less than a quarter of the history, so `ClearToolResults` is asked and declines,
    and nothing compacts until the summarizer's threshold.
    """
    asked: list[tuple[str, bool]] = []
    compact_history = ClearToolResults.compact_history

    async def recording(
        self: ClearToolResults[object], ctx: RunContext[object], request: CompactionRequest
    ) -> CompactionResult | None:
        result = await compact_history(self, ctx, request)
        asked.append((request.reason, result is None))
        return result

    monkeypatch.setattr(ClearToolResults, 'compact_history', recording)
    usage = [10_000] * 8 + [72_000, 78_000, 84_000, 88_000, 92_000, 96_000, 97_000, 98_000]
    requests = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal requests
        requests += 1
        if requests > len(usage):
            yield 'done'
        else:
            yield {0: DeltaToolCall(name='list_files', json_args='{}')}

    model = FunctionModel(
        lambda messages, info: ModelResponse(parts=[TextPart('Summary.')]),
        stream_function=stream,
        profile=ModelProfile(context_window=100_000),
    )
    recorded = _RecordCompactions()
    # `list_files` runs in an empty project, not in `HOME`: the files Pax writes there come and go as it runs (a
    # search index lock, live-session state), and how much clearing their listings frees decides the fraction.
    project = tmp_path / 'project'
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setenv('HOME', str(tmp_path))
    inputs(monkeypatch, ['go', '/exit'])
    await chat(
        Agent(model),
        deps=None,
        plugins=[_ReportedInput(list(usage)), recorded],
        console=Console(file=io.StringIO(), width=200),
        settings=Settings(model=None),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=[
            plugin.model_copy(update={'settings': {'protected_tokens': 0}}) if plugin.id == 'compaction' else plugin
            for plugin in DEFAULT_PLUGINS
            if plugin.id in ('coder', 'compaction')
        ],
    )
    assert 'summarizing' in recorded.handlers
    assert 'clear_tool_results' not in recorded.handlers[: recorded.handlers.index('summarizing')]
    assert ('threshold', True) in asked, '`ClearToolResults` was asked at a threshold and declined the small clear'

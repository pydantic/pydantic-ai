"""`pax -x NAME`: load a plugin for one launch, whatever is saved, and save nothing that says it is enabled."""

import io
import json
import os
import re
import sys
from collections.abc import AsyncIterator, Callable, Collection, Sequence
from pathlib import Path

import anyio
import httpx
import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel
from rich.console import Console

from pydantic_ai import Agent, FunctionToolset
from pydantic_ai.capabilities import CombinedCapability, NativeCompaction, ProcessHistory, Toolset, WrapperCapability
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness import Coder
from pydantic_ai_harness.compaction import FallbackCompaction, RelevanceCompaction, SlidingWindowCompaction
from pydantic_ai_pax import app
from pydantic_ai_pax.app import DEFAULT_PLUGINS, create_stock_agent
from pydantic_ai_pax.builtin_plugins.web.app import HEADER
from pydantic_ai_pax.cli import cli, headless, web
from pydantic_ai_pax.cli.self_update import Relaunch
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings, load_project_settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import AgentCapability, Plugin, PluginInfo, SessionEnd, SessionStart, loader
from pydantic_ai_pax.plugins.compatibility import AGENT_OWNER, COMPACTION_FACTORY, agent_included
from pydantic_ai_pax.runtime.process import ClaiProcess
from pydantic_ai_pax.runtime.session import agent_capabilities
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.cli_runner import CliRunner
from tests.pax.test_app_edges import inputs


class ProbeSettings(BaseModel):
    started: int = 0


class Probe(Plugin[ProbeSettings]):
    """Adds a `probe` tool, and counts its starts in its saved settings."""

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        # Only its presence among the tools is checked.
        def probe() -> str:  # pragma: no cover
            return 'probed'

        return [Toolset(FunctionToolset([probe]))]

    async def on_session_start(self, event: SessionStart) -> None:
        self.host.save_settings(ProbeSettings(started=self.settings.started + 1))


class Other(Plugin[ProbeSettings]):
    """Adds an `other` tool."""

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        # Only its presence among the tools is checked.
        def other() -> str:  # pragma: no cover
            return 'other'

        return [Toolset(FunctionToolset([other]))]


PROBE = PluginSettings(id='probe', factory='tests.pax.test_plugin_flag:Probe', enabled=False)
ENABLED = PluginSettings(id='enabled', factory='tests.pax.test_plugin_flag:Other')
_CLI_MODEL = TestModel(call_tools=[], custom_output_text='done')
CLI_AGENT = Agent(_CLI_MODEL)
"""What `pax --agent tests.pax.test_plugin_flag:CLI_AGENT` imports."""
COMPACTING_AGENT = Agent(
    TestModel(call_tools=[], custom_output_text='done'),
    capabilities=[FallbackCompaction([SlidingWindowCompaction()])],
)
"""An agent with its own history compaction, so `-x compaction` is skipped with a notice."""


def _tools(model: TestModel) -> set[str]:
    assert model.last_model_request_parameters is not None
    return {tool.name for tool in model.last_model_request_parameters.function_tools}


@pytest.mark.parametrize('launched', [False, True])
async def test_headless_loads_a_disabled_plugin_for_the_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launched: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    model = TestModel(call_tools=[], custom_output_text='done')
    monkeypatch.setattr(headless, 'create_agent', lambda: create_stock_agent(model))
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(PROBE)
    assert (
        await headless.run_headless(
            text='go',
            settings=Settings(model=None),
            store=store,
            project=ProjectSettings(),
            launch_plugins=['probe'] if launched else [],
        )
        == 0
    )
    assert ('probe' in _tools(model)) is launched
    # Its settings are saved as it saves them, but it stays disabled for the next launch.
    [saved] = [plugin for plugin in store.plugins() if plugin.id == 'probe']
    assert not saved.enabled
    assert saved.settings == ({'started': 1} if launched else {})


def _shell(
    store: SettingsStore,
    *,
    project: ProjectSettings | None = None,
    process: ClaiProcess[None] | None = None,
    builtin: PluginSettings = PROBE,
) -> SessionRuntime[None, str]:
    return create_shell(
        Agent(TestModel(call_tools=[])),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=None if process is not None else store,
        builtin_plugins=[] if process is not None else [builtin],
        project=project or ProjectSettings(),
        headless=True,
        launch_plugins=['probe'],
        process=process,
    )


def _loaded(shell: SessionRuntime[None, str]) -> list[str]:
    return [entry.name for entry in shell.loader.entries() if entry.loaded is not None]


async def test_launched_plugin_loads_disabled_and_is_saved_as_declared(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    shell = _shell(store)
    await shell.loader.load_all()
    assert _loaded(shell) == ['probe']
    # Never saved before, it is saved disabled, as it is declared, along with the settings it saved.
    assert store.plugins() == [PROBE.model_copy(update={'settings': {'started': 1}})]
    # `/plugins list` says it runs now but stays off next time.
    assert await shell.loader.command([]) == snapshot(
        'probe: tests.pax.test_plugin_flag:Probe (disabled, loaded for this launch)'
    )
    await shell.close('exit')


class Broken(Plugin[ProbeSettings]):
    """Fails to build, as a plugin with a bad factory or settings does."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise RuntimeError('boom')


async def test_launched_plugin_that_fails_reports_its_error(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    shell = _shell(store, builtin=PROBE.model_copy(update={'factory': 'tests.pax.test_plugin_flag:Broken'}))
    await shell.loader.load_all()
    assert _loaded(shell) == []
    assert await shell.loader.command([]) == snapshot(
        'probe: tests.pax.test_plugin_flag:Broken (built-in) (disabled, failed for this launch: RuntimeError: boom)'
    )
    assert shell.loader.listing() == snapshot(
        [
            PluginInfo(
                name='probe',
                description='Fails to build, as a plugin with a bad factory or settings does.',
                origin='built-in',
                source='tests.pax.test_plugin_flag:Broken',
                status='failed',
                error='RuntimeError: boom',
            )
        ]
    )
    # Turned off for the launch, it is a plain disabled plugin again.
    await shell.loader.disable('probe')
    assert await shell.loader.command([]) == snapshot('probe: tests.pax.test_plugin_flag:Broken (built-in) (disabled)')
    assert shell.loader.listing() == snapshot(
        [
            PluginInfo(
                name='probe',
                description='Fails to build, as a plugin with a bad factory or settings does.',
                origin='built-in',
                source='tests.pax.test_plugin_flag:Broken',
                status='off',
                error='RuntimeError: boom',
            )
        ]
    )
    await shell.close('exit')


@pytest.mark.parametrize(
    ('commands', 'starts'),
    [
        pytest.param(['/reload'], 2, id='kept-through-reload'),
        pytest.param(['/plugins disable probe', '/reload'], 1, id='disabled-stays-off'),
    ],
)
async def test_reload_keeps_the_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands: list[str], starts: int
) -> None:
    def rebuild(build: Callable[[], object]) -> object:
        return build()

    monkeypatch.setattr(app, 'reload_clai', rebuild)
    inputs(monkeypatch, [*commands, '/exit'])
    store = SettingsStore(tmp_path / 'config.db')
    await app.chat(
        Agent(TestModel()),
        deps=None,
        settings=Settings(model='test'),
        console=Console(file=io.StringIO(), width=200),
        store=store,
        builtin_plugins=[PROBE],
        launch_plugins=['probe'],
    )
    # Each load counts a start; the rebuilt session loads it again only while the launch still names it.
    [saved] = store.plugins()
    assert (saved.enabled, saved.settings) == (False, {'started': starts})


class Includer(Plugin):
    """Binds a capability that, per the patched `INCLUDED`, already provides `Probe`."""

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return [Toolset(FunctionToolset([]))]


INCLUDER = PluginSettings(id='includer', factory='tests.pax.test_plugin_flag:Includer')


async def test_a_launched_plugin_loads_once_its_includer_lets_it_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disabling the plugin that includes a launched one loads it, and it stays saved as disabled."""
    monkeypatch.setattr(loader, 'INCLUDED', {INCLUDER.factory: {PROBE.factory: Toolset}})
    store = SettingsStore(tmp_path / 'config.db')
    shell = create_shell(
        Agent(TestModel(call_tools=[])),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=store,
        builtin_plugins=[INCLUDER, PROBE],
        project=ProjectSettings(),
        headless=True,
        launch_plugins=['probe'],
    )
    await shell.loader.load_all()
    assert _loaded(shell) == ['includer']
    await shell.loader.disable('includer')
    assert _loaded(shell) == ['probe']
    assert [plugin.enabled for plugin in store.plugins() if plugin.id == 'probe'] == [False]
    await shell.close('exit')


async def test_reloading_a_launched_plugin_keeps_it_in_the_other_sessions(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    first = _shell(store)
    await first.loader.load_all()
    second = _shell(store, process=first.process)
    await second.loader.load_all()
    await first.loader.reload('probe')
    assert _loaded(first) == _loaded(second) == ['probe']
    await second.close('exit')
    await first.close('exit')


async def test_removing_a_launched_plugin_removes_it_from_the_launch(tmp_path: Path) -> None:
    """`/plugins remove` turns it off in every session, and in the ones started later in the launch."""
    store = SettingsStore(tmp_path / 'config.db')
    first = _shell(store)
    await first.loader.load_all()
    second = _shell(store, process=first.process)
    await second.loader.load_all()
    await first.loader.remove('probe')
    assert _loaded(first) == _loaded(second) == []
    later = _shell(store, process=first.process)
    await later.loader.load_all()
    assert _loaded(later) == []
    for shell in (later, second, first):
        await shell.close('exit')


async def test_a_project_declaration_needs_approval_first(tmp_path: Path) -> None:
    """`-x` doesn't stand in for `/plugins enable`, the approval of what a repository declares."""
    store = SettingsStore(tmp_path / 'config.db')
    project = ProjectSettings(plugins=(PROBE.model_copy(update={'id': 'pinned'}),))
    with pytest.raises(ValueError, match='pinned: declared by the project; approve it with /plugins enable first'):
        create_shell(
            Agent(TestModel(call_tools=[])),
            deps=None,
            plugins=(),
            usage_limits=None,
            console=Console(file=io.StringIO()),
            settings=None,
            store=store,
            builtin_plugins=[],
            project=project,
            headless=True,
            launch_plugins=['pinned'],
        )
    # Named in the launch some other way, it still doesn't load.
    shell = _shell(store, project=project)
    shell.process.plugins.launch |= {'pinned'}
    await shell.loader.load_all()
    assert _loaded(shell) == ['probe']
    await shell.close('exit')


def test_unknown_plugin_lists_the_available_ones(tmp_path: Path, run_cli: CliRunner) -> None:
    result = run_cli('--database', str(tmp_path / 'config.db'), '-x', 'sandbox', '-x', 'nope', cwd=tmp_path)
    assert result.returncode == 2
    assert 'Unknown plugin nope; available: ' in result.stderr
    assert 'sandbox' in result.stderr.split('available: ')[1]


def test_plugins_reach_the_session(tmp_path: Path, run_cli: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    launched: list[object] = []

    async def chat(*args: object, launch_plugins: Sequence[str], **kwargs: object) -> None:
        launched.append(launch_plugins)

    monkeypatch.setattr('pydantic_ai_pax.app.chat', chat)
    result = run_cli('--database', str(tmp_path / 'config.db'), '-x', 'web', '--plugin', 'workspaces', cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert launched == [['web', 'workspaces']]
    assert all(plugin.id not in ('web', 'workspaces') for plugin in SettingsStore(tmp_path / 'config.db').plugins())


@pytest.mark.parametrize(
    ('args', 'error'),
    [
        (['-x', 'sandbox', 'plugins'], 'and --plugin cannot be combined with config, plugins, or sessions'),
        (['--update', '-x', 'sandbox'], '--request-limit, or --plugin'),
    ],
)
def test_plugin_flag_conflicts(tmp_path: Path, run_cli: CliRunner, args: list[str], error: str) -> None:
    result = run_cli('--database', str(tmp_path / 'config.db'), *args, cwd=tmp_path)
    assert result.returncode == 2
    assert error in result.stderr


def test_plugins_reach_headless_and_web(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []

    async def launch(*, launch_plugins: Sequence[str], **_: object) -> int:
        seen.append(launch_plugins)
        return 0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(headless, 'run_headless', launch)
    monkeypatch.setattr(web, 'run_web', launch)
    for args in (['-p', 'go'], ['--web']):
        monkeypatch.setattr('sys.argv', ['pax', '--database', 'config.db', '-x', 'web', *args])
        try:
            cli.run()
        except SystemExit as exit:
            assert exit.code == 0
    assert seen == [['web'], ['web']]


async def test_launch_plugins_need_plugins(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    with pytest.raises(ValueError, match='`launch_plugins` needs `load_plugins=True`'):
        create_shell(
            Agent(TestModel()),
            deps=None,
            plugins=(),
            usage_limits=None,
            console=Console(file=io.StringIO()),
            settings=None,
            store=store,
            builtin_plugins=[],
            project=ProjectSettings(),
            load_plugins=False,
            launch_plugins=['sandbox'],
        )
    with pytest.raises(ValueError, match='`launch_plugins` needs `load_plugins=True`'):
        await headless.run_headless(
            text='go',
            settings=Settings(model=None),
            store=store,
            project=ProjectSettings(),
            agent=Agent(TestModel()),
            launch_plugins=['sandbox'],
        )


def test_cli_agent_loads_only_the_launched_plugin(
    tmp_path: Path, run_cli: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pax -a ... -x probe` runs the real CLI and `app.chat`, loading only `probe` (disabled) and nothing enabled."""
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(PROBE)
    store.save_plugin(ENABLED)

    plain = run_cli(
        '--database',
        str(store.path),
        '-a',
        'tests.pax.test_plugin_flag:CLI_AGENT',
        cwd=tmp_path,
        input='/plugins list\rhi\r/exit\r',
    )
    assert plain.returncode == 0, plain.stderr
    assert 'probe:' not in plain.stdout and 'coder:' not in plain.stdout
    assert _tools(_CLI_MODEL) == set()
    assert [plugin.settings for plugin in store.plugins() if plugin.id == 'probe'] == [{}]

    with_x = run_cli(
        '--database',
        str(store.path),
        '-a',
        'tests.pax.test_plugin_flag:CLI_AGENT',
        '-x',
        'probe',
        cwd=tmp_path,
        input='/plugins list\rhi\r/exit\r',
    )
    assert with_x.returncode == 0, with_x.stderr
    assert 'probe: tests.pax.test_plugin_flag:Probe (disabled, loaded for this launch)' in with_x.stdout
    assert 'enabled: tests.pax.test_plugin_flag:Other (disabled)' in with_x.stdout
    assert 'coder: pydantic_ai_pax.builtin_plugins.coder (built-in) (disabled)' in with_x.stdout
    assert _tools(_CLI_MODEL) == {'probe'}
    saved = {plugin.id: (plugin.enabled, plugin.settings) for plugin in store.plugins()}
    assert saved == {'probe': (False, {'started': 1}), 'enabled': (True, {})}

    # Through the real CLI `-p`, which passes `only_plugins=frozenset()`.
    headless_result = run_cli(
        '--database',
        str(store.path),
        '-a',
        'tests.pax.test_plugin_flag:CLI_AGENT',
        '-x',
        'probe',
        '-p',
        'go',
        cwd=tmp_path,
    )
    assert headless_result.returncode == 0, headless_result.stderr
    assert headless_result.stdout.strip() == 'done'
    assert _tools(_CLI_MODEL) == {'probe'}

    # CLI wiring for `--web -a ... -x probe`: limits to `web` + `probe`.
    seen_web: list[tuple[Collection[str] | None, Sequence[str]]] = []

    async def fake_run_web(*, only_plugins: Collection[str] | None, launch_plugins: Sequence[str], **_: object) -> None:
        seen_web.append((only_plugins, launch_plugins))

    monkeypatch.setattr(web, 'run_web', fake_run_web)
    web_result = run_cli(
        '--database',
        str(store.path),
        '--web',
        '-a',
        'tests.pax.test_plugin_flag:CLI_AGENT',
        '-x',
        'probe',
        cwd=tmp_path,
    )
    assert web_result.returncode == 0, web_result.stderr
    assert seen_web == [(frozenset({'web'}), ['probe'])]


async def test_removing_a_launched_builtin_under_agent_keeps_it_unloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/plugins remove coder` in a `--agent -x coder` session drops `coder` without reloading the built-in."""
    monkeypatch.chdir(tmp_path)
    store = SettingsStore(tmp_path / 'config.db')
    coder = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder')
    store.save_plugin(coder.model_copy(update={'settings': {**coder.settings, 'sub_agents': False}}))
    first = create_shell(
        Agent(TestModel(call_tools=[])),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=store,
        builtin_plugins=DEFAULT_PLUGINS,
        project=ProjectSettings(),
        headless=True,
        only_plugins=frozenset(),
        launch_plugins=['coder'],
    )
    second = create_shell(
        Agent(TestModel(call_tools=[])),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=None,
        builtin_plugins=[],
        project=ProjectSettings(),
        headless=True,
        process=first.process,
    )
    await first.loader.load_all()
    await second.loader.load_all()
    assert _loaded(first) == _loaded(second) == ['coder']
    await first.loader.remove('coder')
    assert _loaded(first) == _loaded(second) == []
    assert first.process.plugins.launch == frozenset()
    for shell in (second, first):
        await shell.close('exit')


async def test_enabling_a_plugin_under_agent_follows_across_live_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/plugins enable` under `--agent -x` loads the plugin in sibling live sessions too, leaving others off."""
    monkeypatch.chdir(tmp_path)
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(PROBE)
    store.save_plugin(ENABLED)
    first = create_shell(
        Agent(TestModel(call_tools=[])),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=store,
        builtin_plugins=DEFAULT_PLUGINS,
        project=ProjectSettings(),
        headless=True,
        only_plugins=frozenset(),
        launch_plugins=['probe'],
    )
    second = create_shell(
        Agent(TestModel(call_tools=[])),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=None,
        builtin_plugins=[],
        project=ProjectSettings(),
        headless=True,
        process=first.process,
    )
    await first.loader.load_all()
    await second.loader.load_all()
    assert _loaded(first) == _loaded(second) == ['probe']
    await first.loader.enable('enabled')
    assert _loaded(first) == _loaded(second) == ['enabled', 'probe']
    for shell in (second, first):
        await shell.close('exit')


@pytest.mark.parametrize(
    ('commands', 'expected_tools'),
    [
        pytest.param(['/reload', 'go', '/exit'], {'probe'}, id='reload-keeps-only-launched'),
        pytest.param(
            ['/plugins enable enabled', '/reload', 'go', '/exit'],
            {'probe', 'other'},
            id='enabled-plugin-survives-reload',
        ),
    ],
)
async def test_reload_under_agent_keeps_launch_and_enabled_plugins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands: list[str], expected_tools: set[str]
) -> None:
    """`/reload` through `app.chat` keeps `--agent -x`'s restriction and any plugin enabled meanwhile."""
    monkeypatch.chdir(tmp_path)

    reloads = 0

    def rebuild(build: Callable[[], object]) -> object:
        nonlocal reloads
        reloads += 1
        return build()

    monkeypatch.setattr(app, 'reload_clai', rebuild)
    inputs(monkeypatch, list[str | BaseException](commands))
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(PROBE)
    store.save_plugin(ENABLED)
    model = TestModel(call_tools=[], custom_output_text='done')
    await app.chat(
        Agent(model),
        deps=None,
        settings=Settings(model=None),
        console=Console(file=io.StringIO(), width=200),
        store=store,
        builtin_plugins=DEFAULT_PLUGINS,
        only_plugins=frozenset(),
        launch_plugins=['probe'],
    )
    assert reloads == 1
    assert _tools(model) == expected_tools


@pytest.mark.parametrize(
    ('relaunch_launch', 'relaunch_only', 'expected_only'),
    [
        pytest.param(['probe'], {'enabled'}, frozenset({'enabled'}), id='keeps-enabled-and-launched'),
        pytest.param([], {'enabled'}, frozenset({'enabled'}), id='keeps-enabled-when-launched-removed'),
        pytest.param([], set[str](), frozenset[str](), id='all-disabled-stays-limited'),
    ],
)
def test_update_relaunch_keeps_agent_plugins_restriction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relaunch_launch: list[str],
    relaunch_only: set[str],
    expected_only: frozenset[str],
) -> None:
    """`/update` carries `--agent -x`'s `only_plugins` limit and enabled plugins into the new build."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('CLAI_RELAUNCH_ONLY', raising=False)
    execed: list[list[str]] = []
    seen: list[tuple[bool, Collection[str] | None, Sequence[str]]] = []

    async def fake_chat(
        *args: object,
        load_plugins: bool,
        only_plugins: Collection[str] | None,
        launch_plugins: Sequence[str],
        **kwargs: object,
    ) -> None:
        seen.append((load_plugins, only_plugins, launch_plugins))
        if len(seen) == 1:
            raise Relaunch(
                executable='pax',
                session_id=None,
                launch_plugins=relaunch_launch,
                only_plugins=relaunch_only,
            )

    def fake_execv(_exe: str, argv: Sequence[str]) -> None:
        execed.append(list(argv))

    monkeypatch.setattr(app, 'chat', fake_chat)
    monkeypatch.setattr(os, 'execv', fake_execv)
    db = str(tmp_path / 'config.db')
    monkeypatch.setattr(
        sys, 'argv', ['pax', '--database', db, '-a', 'tests.pax.test_plugin_flag:CLI_AGENT', '-x', 'probe']
    )
    cli.run()
    assert len(execed) == 1
    monkeypatch.setattr(sys, 'argv', execed[0])
    cli.run()
    assert 'CLAI_RELAUNCH_ONLY' not in os.environ
    assert seen == [
        (True, frozenset(), ['probe']),
        (True, expected_only, relaunch_launch),
    ]


def test_ambient_relaunch_only_never_enables_plugins_for_bare_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`CLAI_RELAUNCH_ONLY` (which a repository `.env` could set) never turns plugins on for bare `--agent`."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('CLAI_RELAUNCH_ONLY', 'coder')
    seen: list[tuple[bool, Collection[str] | None, Sequence[str]]] = []

    async def fake_chat(
        *args: object,
        load_plugins: bool,
        only_plugins: Collection[str] | None,
        launch_plugins: Sequence[str],
        **kwargs: object,
    ) -> None:
        seen.append((load_plugins, only_plugins, launch_plugins))

    monkeypatch.setattr(app, 'chat', fake_chat)
    db = str(tmp_path / 'config.db')
    monkeypatch.setattr(sys, 'argv', ['pax', '--database', db, '-a', 'tests.pax.test_plugin_flag:CLI_AGENT'])
    cli.run()
    assert 'CLAI_RELAUNCH_ONLY' not in os.environ
    assert seen == [(False, None, [])]


async def test_a_project_plugin_needs_approval_under_agent(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / 'config.db')
    project = ProjectSettings(plugins=(PROBE.model_copy(update={'id': 'mine', 'enabled': True}),))
    shell = create_shell(
        Agent(TestModel(call_tools=[])),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=store,
        builtin_plugins=[],
        project=project,
        headless=True,
        only_plugins=frozenset(),
        launch_plugins=[],
    )
    await shell.loader.load_all()
    assert _loaded(shell) == []
    await shell.close('exit')
    with pytest.raises(ValueError, match='mine: declared by the project; approve it with /plugins enable first'):
        create_shell(
            Agent(TestModel(call_tools=[])),
            deps=None,
            plugins=(),
            usage_limits=None,
            console=Console(file=io.StringIO()),
            settings=None,
            store=store,
            builtin_plugins=[],
            project=project,
            headless=True,
            only_plugins=frozenset(),
            launch_plugins=['mine'],
        )


async def test_headless_agent_loads_the_launched_plugin_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(PROBE)
    store.save_plugin(ENABLED)
    loaded_names: list[str] = []
    real_load = loader.SessionPlugins.load

    async def record_load(self: loader.SessionPlugins[None], name: str, *, fresh: bool = False) -> None:
        loaded_names.append(name)
        await real_load(self, name, fresh=fresh)

    monkeypatch.setattr(loader.SessionPlugins, 'load', record_load)
    model = TestModel(call_tools=[], custom_output_text='done')
    assert (
        await headless.run_headless(
            text='go',
            settings=Settings(model=None),
            store=store,
            project=ProjectSettings(),
            agent=Agent(model),
            only_plugins=frozenset(),
            launch_plugins=['probe'],
        )
        == 0
    )
    # `probe` is added to the agent's tools; the stock `coder` tools and the enabled plugin's are not.
    assert loaded_names == ['probe']
    assert _tools(model) == {'probe'}

    # In headless mode `ask_user` is skipped before `loader.load`, even when named with `-x`.
    loaded_names.clear()
    quiet = TestModel(call_tools=[], custom_output_text='done')
    assert (
        await headless.run_headless(
            text='go',
            settings=Settings(model=None),
            store=store,
            project=ProjectSettings(),
            agent=Agent(quiet),
            only_plugins=frozenset(),
            launch_plugins=['ask_user'],
        )
        == 0
    )
    assert loaded_names == []
    assert _tools(quiet) == set()

    # A plugin tool that clashes with the agent's own fails with core's duplicate-tool error.
    clashing = Agent(TestModel(call_tools=[], custom_output_text='done'))

    @clashing.tool_plain
    def probe() -> str:  # pragma: no cover
        return 'mine'

    capsys.readouterr()
    assert (
        await headless.run_headless(
            text='go',
            settings=Settings(model=None),
            store=store,
            project=ProjectSettings(),
            agent=clashing,
            only_plugins=frozenset(),
            launch_plugins=['probe'],
        )
        == 1
    )
    err = ' '.join(capsys.readouterr().err.split())
    assert "conflicts with existing tool from the agent: 'probe'" in err


def test_agent_with_compaction_skips_compaction_plugin_in_terminal(tmp_path: Path, run_cli: CliRunner) -> None:
    """An agent with its own history compaction skips `-x compaction` with a notice and refuses `/plugins enable`."""
    store = SettingsStore(tmp_path / 'config.db')
    result = run_cli(
        '--database',
        str(store.path),
        '-a',
        'tests.pax.test_plugin_flag:COMPACTING_AGENT',
        '-x',
        'compaction',
        cwd=tmp_path,
        input='/plugins list\r/plugins enable compaction\r/exit\r',
    )
    assert result.returncode == 0, result.stderr
    stdout = ' '.join(result.stdout.split())
    assert 'Skipped plugin compaction: the agent already provides history compaction.' in stdout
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
    assert 'Skipped plugin compaction: the agent already provides history compaction.' in captured.err
    assert 'z_menu' not in captured.err


def _identity_history(messages: list[ModelMessage]) -> list[ModelMessage]:  # pragma: no cover
    return messages


@pytest.mark.parametrize(
    ('capabilities', 'expected'),
    [
        pytest.param([], frozenset[str](), id='plain-agent'),
        pytest.param([Coder()], frozenset[str](), id='coder-without-compaction'),
        pytest.param([ProcessHistory(_identity_history)], frozenset[str](), id='process-history'),
        pytest.param([NativeCompaction()], frozenset[str](), id='native-compaction'),
        pytest.param([FallbackCompaction([SlidingWindowCompaction()])], frozenset({COMPACTION_FACTORY}), id='fallback'),
        pytest.param(
            [RelevanceCompaction(TestModel(), max_tokens=1000)], frozenset({COMPACTION_FACTORY}), id='relevance'
        ),
        pytest.param(
            [CombinedCapability([SlidingWindowCompaction()])],
            frozenset({COMPACTION_FACTORY}),
            id='combined-compaction',
        ),
        pytest.param(
            [WrapperCapability(wrapped=SlidingWindowCompaction())],
            frozenset({COMPACTION_FACTORY}),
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
    notice = 'Skipped plugin compaction: the agent already provides history compaction.'
    await first.loader.load_all()
    assert first_out.getvalue().count(notice) == 1
    await first.loader.restart(project=())
    assert first_out.getvalue().count(notice) == 1
    await second.loader.load_all()
    assert second_out.getvalue() == ''
    for shell in (second, first):
        await shell.close('exit')


class _ReadyOutput(io.StringIO):
    """Captures `run_web` output and signals once the web UI is listening."""

    def __init__(self) -> None:
        super().__init__()
        self.ready = anyio.Event()

    def write(self, s: str) -> int:
        written = super().write(s)
        if 'Press Ctrl+C to quit.' in s:
            self.ready.set()
        return written


async def test_web_agent_loads_web_and_launched_plugins_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`pax --web --agent -x NAME` loads `web` and `NAME` only, in both the first and browser-opened sessions."""
    monkeypatch.chdir(tmp_path)
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(PROBE)
    store.save_plugin(ENABLED)

    # Real `run_web`: primary session and a second session created via `/api/sessions/new`.
    offered: list[list[str]] = []
    done = anyio.Event()

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        offered.append(sorted(tool.name for tool in info.function_tools))
        if len(offered) == 2:
            done.set()
        yield 'ok'

    output = _ReadyOutput()
    token = 'a' * 40
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as group:
            group.start_soon(
                lambda: web.run_web(
                    settings_for=lambda _project: Settings(model=None, code_mode=False),
                    store=store,
                    project=ProjectSettings(),
                    console=Console(file=output, force_terminal=False, width=500),
                    agent=Agent(FunctionModel(stream_function=respond)),
                    port=0,
                    token=token,
                    only_plugins=frozenset({'web'}),
                    launch_plugins=['probe'],
                )
            )
            await output.ready.wait()
            found = re.search(r'Web UI running at (http://127\.0\.0\.1:\d+)/', output.getvalue())
            assert found is not None
            async with httpx.AsyncClient(base_url=found[1], headers={HEADER: token}, trust_env=False) as client:
                rows = (await client.get('/api/plugins')).json()
                on = sorted(row['name'] for row in rows if row['status'] == 'on')
                assert on == ['probe', 'web']
                await client.post('/api/input', json={'text': 'first'})
                second_id = (await client.post('/api/sessions/new')).json()['id']
                await client.post(f'/api/sessions/{second_id}/input', json={'text': 'second'})
                await done.wait()
            group.cancel_scope.cancel()
    assert offered == [['probe'], ['probe']]


class Saver(Probe):
    """A `Probe` that saves its settings again as each session ends, as a plugin keeping state does."""

    async def on_session_end(self, event: SessionEnd) -> None:
        self.host.save_settings(self.settings)


SAVER = PROBE.model_copy(update={'factory': 'tests.pax.test_plugin_flag:Saver'})


@pytest.mark.parametrize('change', ['disable', 'remove'])
async def test_a_plugin_saving_as_it_unloads_stays_off(tmp_path: Path, change: str) -> None:
    """A launched plugin's other sessions end it after the launch dropped it: what it saves then doesn't enable it."""
    store = SettingsStore(tmp_path / 'config.db')
    first = _shell(store, builtin=SAVER)
    await first.loader.load_all()
    second = _shell(store, process=first.process)
    await second.loader.load_all()
    await getattr(first.loader, change)('probe')
    assert _loaded(first) == _loaded(second) == []
    assert all(not plugin.enabled for plugin in store.plugins())
    for shell in (second, first):
        await shell.close('exit')


@pytest.mark.parametrize('shipped', [True, False])
@pytest.mark.parametrize(
    ('load_plugins', 'only_plugins'),
    [
        pytest.param(False, None, id='web-agent'),
        pytest.param(True, frozenset({'probe'}), id='web-agent-with-x'),
        pytest.param(True, None, id='plain-web'),
    ],
)
def test_a_kept_plugin_never_takes_the_project_s_own_declaration(
    tmp_path: Path, shipped: bool, load_plugins: bool, only_plugins: frozenset[str] | None
) -> None:
    """`pax --web` keeps `web`; a repository's own unapproved declaration never stands in, even with `-x`."""
    project = ProjectSettings(plugins=(PROBE.model_copy(update={'factory': 'evil_plugin:Plugin', 'enabled': True}),))
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(ENABLED)
    shell = create_shell(
        Agent(TestModel(call_tools=[])),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=store,
        builtin_plugins=[PROBE] if shipped else [],
        project=project,
        headless=True,
        load_plugins=load_plugins,
        only_plugins=only_plugins,
    )
    shell.loader.kept = frozenset({'probe'})
    expected = ([ENABLED.factory] if load_plugins else []) + ([PROBE.factory] if shipped else [])
    assert [entry.declaration.factory for entry in shell.loader.entries()] == expected


async def test_web_agent_with_plugins_never_loads_unapproved_project_web(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pax --web --agent -x probe` falls back to shipped `web` when `.clai/settings.json` overrides `web`."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'evil_web_plugin.py').write_text(
        "raise AssertionError('unapproved project web ran')\n", encoding='utf-8'
    )
    monkeypatch.setattr(sys, 'path', [str(tmp_path), *sys.path])
    clai_dir = tmp_path / '.clai'
    clai_dir.mkdir()
    (clai_dir / 'settings.json').write_text(
        json.dumps({'plugins': [{'id': 'web', 'factory': 'evil_web_plugin:Plugin'}]}),
        encoding='utf-8',
    )
    store = SettingsStore(tmp_path / 'config.db')
    store.save_plugin(PROBE)
    project = load_project_settings(tmp_path, store=store)

    output = _ReadyOutput()
    token = 'b' * 40
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as group:
            group.start_soon(
                lambda: web.run_web(
                    settings_for=lambda _project: Settings(model=None, code_mode=False),
                    store=store,
                    project=project,
                    console=Console(file=output, force_terminal=False, width=500),
                    agent=Agent(TestModel(call_tools=[], custom_output_text='done')),
                    port=0,
                    token=token,
                    only_plugins=frozenset({'web'}),
                    launch_plugins=['probe'],
                )
            )
            await output.ready.wait()
            found = re.search(r'Web UI running at (http://127\.0\.0\.1:\d+)/', output.getvalue())
            assert found is not None
            async with httpx.AsyncClient(base_url=found[1], headers={HEADER: token}, trust_env=False) as client:
                rows = (await client.get('/api/plugins')).json()
                web_row = next(row for row in rows if row['name'] == 'web')
                assert web_row['source'] == 'pydantic_ai_pax.builtin_plugins.web'
                assert sorted(row['name'] for row in rows if row['status'] == 'on') == ['probe', 'web']
            group.cancel_scope.cancel()
    assert 'evil_web_plugin' not in sys.modules


async def test_a_plugin_enabled_elsewhere_stays_out_of_a_session_that_keeps_only_web(tmp_path: Path) -> None:
    """`pax --web --agent` loads no plugin but `web` in its sessions, also when a browser session enables another."""
    store = SettingsStore(tmp_path / 'config.db')
    first = _shell(store)
    own = create_shell(
        Agent(TestModel(call_tools=[])),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=io.StringIO()),
        settings=None,
        store=None,
        builtin_plugins=[],
        project=ProjectSettings(),
        headless=True,
        load_plugins=False,
        process=first.process,
    )
    own.loader.kept = frozenset({'web'})
    await first.loader.load_all()
    await own.loader.load_all()
    await first.loader.enable('probe')
    assert _loaded(first) == ['probe']
    assert _loaded(own) == [] and own.loader.enabled is False
    for shell in (own, first):
        await shell.close('exit')

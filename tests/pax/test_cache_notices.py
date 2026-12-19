"""Prompt-cache miss notices in Pax: `coder` plugin, footer field, transcript note, and sub-agents."""

import io
import warnings
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import JsonValue
from rich.console import Console, RenderableType

from pydantic_ai import Agent, PartDeltaEvent, PartEndEvent, PartStartEvent, TextPartDelta
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.sub_agents import DelegationStartedEvent, DelegationTask, DelegationTaskEvent, SubAgents
from pydantic_ai_harness.warn_on_cache_busts import CacheBustDetectedEvent, WarnOnCacheBusts
from pydantic_ai_pax.app import DEFAULT_PLUGINS, create_stock_agent
from pydantic_ai_pax.builtin_plugins.coder import (
    CACHE_NOTICES_CAPABILITY_ID,
    CoderPlugin,
    CoderSettings,
    CoderSource,
)
from pydantic_ai_pax.builtin_plugins.coder_cache_notices import cache_footer_label, cache_notice_row
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    NoSettings,
    Plugin,
    PluginHost,
    SessionStart,
    TaskInfo,
    TaskProgress,
    TurnStart,
    collect,
)
from pydantic_ai_pax.plugins.loader import PluginLoader, plugin_summary
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.tasks import Tasks
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, trust_scope
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.status import Status
from tests.harness._replay_model import ReplayModel


def _usage(*, read: int = 0, write: int = 0, input_tokens: int = 100) -> RequestUsage:
    return RequestUsage(input_tokens=input_tokens, output_tokens=10, cache_read_tokens=read, cache_write_tokens=write)


def _coder_capabilities(**settings: JsonValue) -> list[AbstractCapability[None]]:
    host = PluginHost[None](
        name='coder',
        console=Console(file=io.StringIO()),
        settings={'repo_context': False, 'skill_folders': [], **settings},
    )
    return [cap for cap in CoderPlugin[None].from_host(host).get_capabilities() if not callable(cap)]


def _response(
    parts: list[TextPart | ToolCallPart],
    *,
    read: int = 0,
    write: int = 0,
    provider_name: str | None = 'anthropic',
    model_name: str | None = 'claude-sonnet-4-5',
) -> ModelResponse:
    return ModelResponse(
        parts=parts,
        usage=_usage(read=read, write=write),
        provider_name=provider_name,
        model_name=model_name,
        timestamp=datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC),
    )


async def _shell(
    tmp_path: Path,
    responses: Sequence[ModelResponse],
    *,
    sub_agents: bool = False,
    cache_notices: bool = True,
    footer_fields: list[JsonValue] | None = None,
) -> tuple[SessionRuntime[None, str], io.StringIO]:
    store = SettingsStore(tmp_path / 'config.db')
    store.set('model', None)
    store.set('run.code_mode', False)
    if sub_agents:
        store.set('run.permissions', 'full')
    if footer_fields is not None:
        store.set('display.footer_fields', footer_fields)
    coder = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder')
    builtin = (
        coder.model_copy(
            update={
                'settings': {
                    **coder.settings,
                    'repo_context': False,
                    'skill_folders': [],
                    'agent_folders': [],
                    'sub_agents': sub_agents,
                    'cache_notices': cache_notices,
                }
            }
        ),
    )
    output = io.StringIO()
    console = Console(file=output, force_terminal=False, width=200)
    model = ReplayModel(
        responses,
        profile=ModelProfile(default_cache_retention=timedelta(minutes=5)),
        model_name='claude-sonnet-4-5',
        system='anthropic',
    )
    shell = create_shell(
        create_stock_agent(model),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=console,
        settings=store.load(),
        store=store,
        builtin_plugins=builtin,
        project=ProjectSettings(),
        headless=True,
        workspace=tmp_path,
        trust=WorkspaceTrust(scope=trust_scope(tmp_path), trusted=True),
    )
    await shell.loader.load_all()
    shell.status.status_segments = tuple(shell.loader.status_segments())
    return shell, output


def test_cache_notice_formatting_and_sanitization() -> None:
    miss = CacheBustDetectedEvent(
        step=2,
        reason='unexpected',
        established_tokens=166_000,
        cache_read_tokens=0,
        missed_tokens=166_000,
        earlier_run=False,
        idle_seconds=10.0,
        retention_seconds=300.0,
        provider_name='anthropic',
        model_name='claude-sonnet-4-5',
    )
    assert cache_footer_label(miss) == 'cache miss 0/166k'
    assert cache_footer_label(miss, sub_agent=True) == 'sub-agent cache miss 0/166k'
    assert cache_notice_row(miss).plain == (
        'Prompt cache: request 2 reused 0 of ~166,000 previously cached tokens (anthropic/claude-sonnet-4-5).'
    )

    drop = CacheBustDetectedEvent(
        step=1,
        reason='unknown',
        established_tokens=1_500_000,
        cache_read_tokens=41_000,
        missed_tokens=1_459_000,
        earlier_run=True,
        idle_seconds=30.0,
        provider_name=None,
        model_name=None,
    )
    assert cache_footer_label(drop) == 'cache drop 41k/1.5m'
    assert cache_footer_label(drop, sub_agent=True) == 'sub-agent cache drop 41k/1.5m'
    assert cache_notice_row(drop, sub_agent='Explore [12345678]').plain == (
        'Prompt cache (Explore [12345678]): request 1 reused 41,000 of ~1,500,000 tokens cached in an earlier turn.'
    )

    dirty = CacheBustDetectedEvent(
        step=1,
        reason='unknown',
        established_tokens=8000,
        cache_read_tokens=0,
        missed_tokens=8000,
        earlier_run=False,
        idle_seconds=1.0,
        provider_name='prov\x1b[31m',
        model_name='mod\nline',
    )
    row = cache_notice_row(dirty)
    assert '\x1b' not in row.plain and '\n' not in row.plain
    assert row.style == theme.color(theme.INFO)


@pytest.mark.parametrize('name,background', [('default', None), ('default', '#FFFFFF'), ('tokyo_night', None)])
@pytest.mark.parametrize('sub_agent', [None, 'Explore [12345678]'])
def test_cache_notice_style(name: str, background: str | None, sub_agent: str | None) -> None:
    event = CacheBustDetectedEvent(
        step=2,
        reason='unexpected',
        established_tokens=166_000,
        cache_read_tokens=0,
        missed_tokens=166_000,
        earlier_run=False,
        idle_seconds=10.0,
    )
    console = Console()
    with theme.use(lambda: name, background=background):
        row = cache_notice_row(event, sub_agent=sub_agent)
        assert row.style == theme.color(theme.INFO)
        assert row.get_style_at_offset(console, 0).bold is True
        assert row.get_style_at_offset(console, len('Prompt cache') - 1).bold is True
        assert row.get_style_at_offset(console, len('Prompt cache')).bold is not True


def test_coder_plugin_enables_cache_monitor_by_default_and_menu_saves_setting() -> None:
    assert CoderSettings().cache_notices is True

    default = _coder_capabilities(sub_agents=True)
    monitors = [cap for cap in default if isinstance(cap, WarnOnCacheBusts)]
    assert len(monitors) == 1
    assert monitors[0].warn is False
    assert monitors[0].id == CACHE_NOTICES_CAPABILITY_ID
    (coder,) = [cap for cap in default if isinstance(cap, Coder)]
    (delegation,) = [cap for cap in coder.capabilities if isinstance(cap, SubAgents)]
    assert monitors[0] in delegation.shared_capabilities

    disabled = _coder_capabilities(sub_agents=True, cache_notices=False)
    assert not any(isinstance(cap, WarnOnCacheBusts) for cap in disabled)
    (disabled_coder,) = [cap for cap in disabled if isinstance(cap, Coder)]
    (disabled_delegation,) = [cap for cap in disabled_coder.capabilities if isinstance(cap, SubAgents)]
    assert not any(isinstance(cap, WarnOnCacheBusts) for cap in disabled_delegation.shared_capabilities)

    with_review_notices_disabled = _coder_capabilities(sub_agents=True, review_agent=True, cache_notices=False)
    (review_coder,) = [cap for cap in with_review_notices_disabled if isinstance(cap, Coder)]
    (review_delegation,) = [cap for cap in review_coder.capabilities if isinstance(cap, SubAgents)]
    assert not any(isinstance(cap, WarnOnCacheBusts) for cap in review_delegation.shared_capabilities)

    saved: list[dict[str, JsonValue]] = []
    host = PluginHost[object](
        name='coder', console=Console(file=io.StringIO()), settings={}, save_settings=saved.append
    )
    source = CoderSource(host)
    row = next(row for row in source.rows() if row.key == 'cache_notices')
    assert (row.label, row.default, source.current(row)) == ('Cache notices', 'true', 'true')
    assert source.apply(row, 'false') == 'Saved Cache notices.'
    assert saved == [{'cache_notices': False}]
    assert source.current(row) == 'false'
    assert source.reset(row) == 'Reset Cache notices.'
    assert source.current(row) == 'true'


async def test_coder_plugin_owns_cache_notice_lifecycle_and_respects_opt_out() -> None:
    bust = CacheBustDetectedEvent(
        step=2,
        reason='unexpected',
        established_tokens=10_000,
        cache_read_tokens=0,
        missed_tokens=10_000,
        earlier_run=False,
        idle_seconds=5.0,
        retention_seconds=300.0,
        provider_name='anthropic',
        model_name='claude-sonnet-4-5',
    )
    task = TaskInfo(
        id='abcd1234efgh',
        parent_id=None,
        agent='Explore',
        model='claude-sonnet-4-5',
        prompt='scan',
        status='running',
        outcome=None,
        started_at=datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC),
        finished_at=None,
        background=False,
        resumable=False,
        activity='working',
        usage=RunUsage(),
    )

    enabled = CoderPlugin[None].from_host(
        PluginHost[None](name='coder', console=Console(file=io.StringIO()), settings={})
    )
    (segment,) = enabled.get_status_segments()
    assert segment() == ''
    assert enabled.render(bust) is not None
    assert segment() == 'cache miss 0/10k'
    # Same conversation retitled keeps the notice; switching conversation clears it.
    await enabled.on_conversation_changed(
        ConversationChanged(conversation_id=enabled.host.conversation.conversation_id, title='Renamed')
    )
    assert segment() == 'cache miss 0/10k'
    await enabled.on_conversation_changed(ConversationChanged(conversation_id='other-conv', title=None))
    assert segment() == ''

    # Sub-agent task event updates the segment and returns a labeled transcript row; automated turn keeps it.
    assert enabled.render_task(TaskProgress(task=task, event=bust)) is not None
    assert segment() == 'sub-agent cache miss 0/10k'
    await enabled.on_turn_start(TurnStart(text='', automated=True))
    assert segment() == 'sub-agent cache miss 0/10k'
    await enabled.on_turn_start(TurnStart(text='next prompt'))
    assert segment() == ''

    disabled = CoderPlugin[None].from_host(
        PluginHost[None](name='coder', console=Console(file=io.StringIO()), settings={'cache_notices': False})
    )
    assert disabled.get_status_segments() == ()
    assert disabled.render(bust) is None
    assert disabled.render_task(TaskProgress(task=task, event=bust)) is None


@pytest.mark.parametrize(
    'factory',
    [
        'pydantic_ai_harness.warn_on_cache_busts:WarnOnCacheBusts',
        'pydantic_ai_harness:WarnOnCacheBusts',
    ],
)
async def test_separate_warn_on_cache_busts_plugin_is_included_while_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, factory: str
) -> None:
    """A standalone `WarnOnCacheBusts` plugin stays off while `coder` binds it, and returns when off."""
    store = SettingsStore(tmp_path / 'settings.db')
    store.save_plugin(PluginSettings(id='cache', factory=factory))
    coder = next(plugin for plugin in DEFAULT_PLUGINS if plugin.id == 'coder')
    plugins: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
        builtin=(coder.model_copy(update={'settings': {**coder.settings, 'skill_folders': []}}),),
    )

    def configure_notices(enabled: bool) -> None:
        loaded = plugins.entries()[1].loaded
        assert loaded is not None

        async def save() -> str:
            loaded.host.save_settings(CoderSettings(skill_folders=[], cache_notices=enabled))
            return 'saved'

        monkeypatch.setattr(loaded.plugin, 'configure', save)

    try:
        await plugins.load_all()
        assert {entry.name: entry.state for entry in plugins.entries()} == {
            'cache': 'included in coder',
            'coder': 'enabled, loaded',
        }

        configure_notices(False)
        await plugins.configure('coder')
        assert {entry.name: entry.state for entry in plugins.entries()} == {
            'cache': 'enabled, loaded',
            'coder': 'enabled, loaded',
        }

        configure_notices(True)
        await plugins.configure('coder')
        assert {entry.name: entry.state for entry in plugins.entries()} == {
            'cache': 'included in coder',
            'coder': 'enabled, loaded',
        }
    finally:
        await plugins.close('exit')


async def test_main_turn_and_continuation_surface_footer_and_transcript_notices(tmp_path: Path) -> None:
    """Cache misses appear in the muted footer field and transcript, clear on next user prompt, and emit no stderr warnings."""
    (tmp_path / 'note.txt').write_text('hello\n')
    responses = [
        # Turn 1: establish 8k prefix, then miss completely on request 2.
        _response([ToolCallPart('read_file', {'path': 'note.txt'})], read=0, write=8_000),
        _response([TextPart('First answer.')], read=0, write=8_200),
        # Turn 2: healthy read-back (re-arms the latch and clears the previous turn's footer notice).
        _response([TextPart('Second answer.')], read=8_200, write=400),
        # Turn 3: partial drop against earlier turn's 8.6k prefix.
        _response([TextPart('Third answer.')], read=2_000, write=6_600),
        # Automated task wake-up (text=None): healthy request must keep the previous footer notice.
        _response([TextPart('Automated answer.')], read=8_600, write=100),
    ]
    shell, output = await _shell(tmp_path, responses)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            first = await shell.run_turn(TurnStart(text='read note'))
        assert first.outcome == 'completed'
        assert 'cache miss 0/8k' in shell.status.text()
        assert (theme.MUTED, 'cache miss 0/8k') in shell.status.toolbar()
        assert (
            'Prompt cache: request 2 reused 0 of ~8,000 previously cached tokens (anthropic/claude-sonnet-4-5).'
            in output.getvalue()
        )

        # Next user prompt clears the footer notice when its turn has no miss.
        output.seek(0)
        output.truncate()
        second = await shell.run_turn(TurnStart(text='continue'))
        assert second.outcome == 'completed'
        assert 'cache miss' not in shell.status.text()
        assert 'Prompt cache:' not in output.getvalue()

        # Across-turn cache drop surfaces `cache drop` and `earlier turn`.
        third = await shell.run_turn(TurnStart(text='after change'))
        assert third.outcome == 'completed'
        assert 'cache drop 2k/9k' in shell.status.text()
        assert (
            'Prompt cache: request 1 reused 2,000 of ~8,600 tokens cached in an earlier turn '
            '(anthropic/claude-sonnet-4-5).' in output.getvalue()
        )

        # Automated wake-up turn does not erase the previous footer notice before the user prompts again.
        automated = await shell.run_turn(TurnStart(text='', automated=True), automated=True)
        assert automated.outcome == 'completed'
        assert 'cache drop 2k/9k' in shell.status.text()

        # Switching conversations clears the notice.
        await shell.session.clear()
        assert 'cache drop' not in shell.status.text()
    finally:
        await shell.close('exit')


async def test_hiding_plugins_footer_field_keeps_transcript_note_and_unloading_coder_removes_segment(
    tmp_path: Path,
) -> None:
    (tmp_path / 'note.txt').write_text('hello\n')
    responses = [
        _response([ToolCallPart('read_file', {'path': 'note.txt'})], read=0, write=10_000),
        _response([TextPart('Done.')], read=0, write=10_000),
    ]
    shell, output = await _shell(tmp_path, responses, footer_fields=['model', 'activity'])
    try:
        ended = await shell.run_turn(TurnStart(text='go'))
        assert ended.outcome == 'completed'
        assert 'cache miss 0/10k' not in shell.status.text()
        assert 'Prompt cache: request 2 reused 0 of ~10,000 previously cached tokens' in output.getvalue()
        # Unloading `coder` leaves no stale cache segment behind in the footer.
        await shell.loader.unload('coder')
        shell.status.status_segments = tuple(shell.loader.status_segments())
        assert shell.status.status_segments == ()
    finally:
        await shell.close('exit')

    # Narrow width drops `plugins` (carrying the cache notice) before `permissions`, `context`, and `model`.
    status = Status(
        fields=lambda: ['model', 'context', 'activity', 'plugins'],
        model='opus',
        context_tokens=50_000,
        context_window=200_000,
        activity='ready',
        status_segments=(lambda: 'cache miss 0/166k',),
    )
    assert 'cache miss 0/166k' in status.text()
    narrow = ''.join(text for _, text in status.toolbar(width=45))
    assert 'cache miss 0/166k' not in narrow
    assert 'ready' in narrow


async def test_subagent_self_and_specialist_cache_busts_label_separately_without_duplicating(tmp_path: Path) -> None:
    """Both `self` and specialist sub-agents detect misses once, update footer with `sub-agent`, and name the child in transcript."""
    (tmp_path / 'note.txt').write_text('hello\n')
    responses = [
        # Main turn delegates to `self` (general-purpose).
        _response([ToolCallPart('delegate_task', {'agent_name': 'self', 'task': 'read note'})], read=0, write=4_000),
        # `self` sub-agent: request 1 establishes 8k, request 2 misses 0/8k (must fire ONCE, not twice).
        _response([ToolCallPart('read_file', {'path': 'note.txt'})], read=0, write=8_000),
        _response([TextPart('self done')], read=0, write=8_000),
        # Main turn delegates to specialist `Explore` (which does not inherit StockAgent capabilities directly).
        _response([ToolCallPart('delegate_task', {'agent_name': 'Explore', 'task': 'inspect note'})], read=4_000),
        # `Explore` sub-agent: request 1 establishes 10k, request 2 drops to 2k/10k.
        _response([ToolCallPart('read_file', {'path': 'note.txt'})], read=0, write=10_000),
        _response([TextPart('explore done')], read=2_000, write=8_000),
        # Main turn finishes with a healthy cache read.
        _response([TextPart('All done.')], read=4_000),
    ]
    shell, output = await _shell(tmp_path, responses, sub_agents=True)
    try:
        async with shell.process.tasks.opened(view=shell.tasks) as owner:
            shell.session.delegations = owner
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                ended = await shell.run_turn(TurnStart(text='delegate both'))
        assert ended.outcome == 'completed'
        text = output.getvalue()
        # `self` sub-agent missed once (not duplicated by agent-layer + shared_capabilities).
        assert text.count('Prompt cache (general-purpose [') == 1
        assert 'reused 0 of ~8,000 previously cached tokens (anthropic/claude-sonnet-4-5).' in text
        # Specialist `Explore` also ran `WarnOnCacheBusts` via `shared_capabilities`.
        assert text.count('Prompt cache (Explore [') == 1
        assert 'reused 2,000 of ~10,000 previously cached tokens (anthropic/claude-sonnet-4-5).' in text
        # Footer shows the latest sub-agent cache drop label via `coder`'s status segment.
        assert 'sub-agent cache drop 2k/10k' in shell.status.text()
    finally:
        shell.session.delegations = None
        await shell.close('exit')


async def test_background_subagent_render_task_prints_and_releases_held_start_row() -> None:
    """Between turns (`render_sink=None`), `Plugin.render_task` updates the footer segment and prints after any held start row."""
    output = io.StringIO()
    console = Console(file=output, force_terminal=False, width=200)
    coder = CoderPlugin[None].from_host(PluginHost[None](name='coder', console=console, settings={}))
    (segment,) = coder.get_status_segments()
    tasks = Tasks(console=console, conversation_id=lambda: 'conv-1', task_renderers=lambda: (coder.render_task,))
    record = DelegationTask(
        id='abcd1234efgh',
        conversation_id='conv-1',
        agent_name='Explore',
        prompt='scan files',
        status='running',
        started_at=1.0,
        background=True,
    )
    started = DelegationStartedEvent(
        agent_name='Explore',
        task='scan files',
        truncated=False,
        model=None,
        task_id=record.id,
        inherits_tools=False,
    )
    bust = CacheBustDetectedEvent(
        step=2,
        reason='unexpected',
        established_tokens=20_000,
        cache_read_tokens=0,
        missed_tokens=20_000,
        earlier_run=False,
        idle_seconds=5.0,
        retention_seconds=300.0,
        provider_name='anthropic',
        model_name='claude-sonnet-4-5',
    )
    await tasks.deliver(DelegationTaskEvent(task=record, event=started))
    assert output.getvalue() == '', 'start row waits for model name until another lifecycle event arrives'
    await tasks.deliver(DelegationTaskEvent(task=record, event=bust))
    assert segment() == 'sub-agent cache miss 0/20k'
    lines = [line for line in output.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    assert 'Explore [abcd1234] scan files' in lines[0]
    assert (
        lines[1]
        == 'Prompt cache (Explore [abcd1234]): request 2 reused 0 of ~20,000 previously cached tokens (anthropic/claude-sonnet-4-5).'
    )


async def test_task_renderers_skip_part_deltas_and_emit_on_held_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`Tasks` skips `task_renderers` on part deltas, consults renderers in order, and emits on held start rows."""

    class Silent(Plugin[NoSettings, None]):
        def render_task(self, event: TaskProgress) -> RenderableType | None:
            del event
            return None

    class Label(Plugin[NoSettings, None]):
        def __init__(self, host: PluginHost[None], settings: NoSettings) -> None:
            super().__init__(host, settings)
            self.seen: list[object] = []

        def render_task(self, event: TaskProgress) -> RenderableType | None:
            self.seen.append(event.event)
            return f'task:{event.task.agent}'

    host = PluginHost[None](name='label', console=Console(file=io.StringIO()), settings={})
    label_plugin = Label.from_host(host)
    loaded = collect(label_plugin)
    assert plugin_summary(loaded) == '1 renderer'

    base = Plugin[NoSettings, None](host, NoSettings())
    assert plugin_summary(collect(base)) == 'nothing yet'
    task = TaskInfo(
        id='t1',
        parent_id=None,
        agent='Explore',
        model=None,
        prompt='go',
        status='running',
        outcome=None,
        started_at=datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC),
        finished_at=None,
        background=False,
        resumable=False,
        activity='working',
        usage=RunUsage(),
    )
    assert base.render_task(TaskProgress(task=task, event=None)) is None

    store = SettingsStore(tmp_path / 'plugins.db')
    loader: PluginLoader[None] = PluginLoader(
        store=store,
        console=Console(file=io.StringIO()),
        commands=Commands(),
        session_start=lambda: SessionStart(agent=Agent(TestModel())),
    )
    assert loader.task_renderers() == []
    loader._loaded['a'] = collect(Silent.from_host(host))  # pyright: ignore[reportPrivateUsage]
    loader._loaded['b'] = loaded  # pyright: ignore[reportPrivateUsage]
    loader._loaded['c'] = collect(base)  # pyright: ignore[reportPrivateUsage]
    assert len(loader.task_renderers()) == 2

    output = io.StringIO()
    tasks = Tasks(
        console=Console(file=output, force_terminal=False, width=200),
        conversation_id=lambda: 'conv-1',
        task_renderers=loader.task_renderers,
    )
    record = DelegationTask(
        id='abcd1234efgh',
        conversation_id='conv-1',
        agent_name='Explore',
        prompt='scan files',
        status='running',
        started_at=1.0,
    )

    # Text/part streaming deltas must never build `TaskInfo` or call `render_task`.
    info_calls = 0
    real_info = tasks.info

    def tracked_info(rec: DelegationTask) -> TaskInfo:
        nonlocal info_calls
        info_calls += 1
        return real_info(rec)

    monkeypatch.setattr(tasks, 'info', tracked_info)
    for delta_event in (
        PartStartEvent(index=0, part=TextPart('hi')),
        PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' there')),
        PartEndEvent(index=0, part=TextPart('hi there')),
    ):
        await tasks.deliver(DelegationTaskEvent(task=record, event=delta_event))
    assert info_calls == 0
    assert label_plugin.seen == []
    assert output.getvalue() == ''

    # A plugin `render_task` renderable for `DelegationStartedEvent` still emits while `show_task_models()` holds the start row.
    started = DelegationStartedEvent(
        agent_name='Explore',
        task='scan files',
        truncated=False,
        model=None,
        task_id=record.id,
        inherits_tools=False,
    )
    await tasks.deliver(DelegationTaskEvent(task=record, event=started))
    assert info_calls == 1
    assert label_plugin.seen == [started]
    assert output.getvalue().strip() == 'task:Explore'

    # When no renderer returns a value, nothing prints.
    loader._loaded.pop('b')  # pyright: ignore[reportPrivateUsage]
    output.seek(0)
    output.truncate()
    await tasks.deliver(DelegationTaskEvent(task=record, event=started))
    assert output.getvalue() == ''

"""Prompt-cache miss notices in Pax: `coder` plugin, footer field, transcript note, and sub-agents."""

import io
import warnings
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ModelResponseStreamEvent,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage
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
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Conversation, PluginHost, SessionEnd, SessionStart, TurnStart
from pydantic_ai_pax.plugins.loader import PluginLoader
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.tasks import Tasks
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, trust_scope
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.cache_notice import cache_footer_label, cache_notice_row, cache_notice_text
from pydantic_ai_pax.ui.rendering.status import Status


def _usage(*, read: int = 0, write: int = 0, input_tokens: int = 100) -> RequestUsage:
    return RequestUsage(input_tokens=input_tokens, output_tokens=10, cache_read_tokens=read, cache_write_tokens=write)


@dataclass
class _PresetStream(StreamedResponse):
    """Stream one preset `ModelResponse` with exact cache usage and model/provider identity."""

    response: ModelResponse

    def __post_init__(self) -> None:
        self._usage = self.response.usage

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        for index, part in enumerate(self.response.parts):
            if isinstance(part, TextPart):
                for event in self._parts_manager.handle_text_delta(vendor_part_id=index, content=part.content):
                    yield event
            else:
                assert isinstance(part, ToolCallPart)
                maybe = self._parts_manager.handle_tool_call_delta(
                    vendor_part_id=index,
                    tool_name=part.tool_name,
                    args=part.args_as_json_str(),
                    tool_call_id=part.tool_call_id,
                )
                assert maybe is not None
                yield maybe

    @property
    def model_name(self) -> str:
        return self.response.model_name or 'claude-sonnet-4-5'

    @property
    def provider_name(self) -> str | None:
        return self.response.provider_name

    @property
    def provider_url(self) -> str | None:
        return self.response.provider_url

    @property
    def timestamp(self) -> datetime:
        return self.response.timestamp


class _ReplayModel(Model):
    """Model replaying preset `ModelResponse`s in order across requests and sub-agents."""

    def __init__(self, responses: Sequence[ModelResponse], *, profile: ModelProfile | None = None) -> None:
        super().__init__(profile=profile)
        self._responses = list(responses)

    @property
    def model_name(self) -> str:
        return 'claude-sonnet-4-5'

    @property
    def system(self) -> str:
        return 'anthropic'

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        raise NotImplementedError

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        yield _PresetStream(model_request_parameters=model_request_parameters, response=self._responses.pop(0))


def _coder_capabilities(**settings: JsonValue) -> list[AbstractCapability[None]]:
    host = PluginHost[None](
        name='coder',
        console=Console(file=io.StringIO()),
        settings={'repo_context': False, 'skill_folders': [], **settings},
    )
    return cast(list[AbstractCapability[None]], list(CoderPlugin[None].from_host(host).get_capabilities()))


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
    model = _ReplayModel(responses, profile=ModelProfile(default_cache_retention=timedelta(minutes=5)))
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
    assert cache_footer_label(miss, subagent=True) == 'sub-agent cache miss 0/166k'
    assert cache_notice_text(miss) == (
        'Prompt cache: request 2 reused 0 of ~166,000 previously cached tokens (anthropic/claude-sonnet-4-5).'
    )

    drop = CacheBustDetectedEvent(
        step=1,
        reason='unknown',
        established_tokens=166_000,
        cache_read_tokens=41_000,
        missed_tokens=125_000,
        earlier_run=True,
        idle_seconds=30.0,
        provider_name=None,
        model_name=None,
    )
    assert cache_footer_label(drop) == 'cache drop 41k/166k'
    assert cache_footer_label(drop, subagent=True) == 'sub-agent cache drop 41k/166k'
    assert cache_notice_text(drop, subagent='Explore [12345678]') == (
        'Prompt cache (Explore [12345678]): request 1 reused 41,000 of ~166,000 tokens cached in an earlier turn.'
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
    assert row.style == theme.color(theme.MUTED)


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

    with_review_disabled = _coder_capabilities(sub_agents=True, review_agent=True, cache_notices=False)
    (review_coder,) = [cap for cap in with_review_disabled if isinstance(cap, Coder)]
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


async def test_coder_on_session_end_clears_stale_cache_notice_when_enabled() -> None:
    status = Status(cache_notice='cache miss 0/10k')
    enabled = CoderPlugin[None].from_host(
        PluginHost[None](name='coder', console=Console(file=io.StringIO()), settings={}, status=status)
    )
    await enabled.on_session_end(SessionEnd(reason='exit'))
    assert status.cache_notice == ''

    status.cache_notice = 'cache miss 0/10k'
    disabled = CoderPlugin[None].from_host(
        PluginHost[None](
            name='coder', console=Console(file=io.StringIO()), settings={'cache_notices': False}, status=status
        )
    )
    await disabled.on_session_end(SessionEnd(reason='exit'))
    assert status.cache_notice == 'cache miss 0/10k'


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
        session_start=lambda: SessionStart(agent=Agent(TestModel()), settings=store.load()),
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
        assert shell.status.cache_notice == 'cache miss 0/8k'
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
        assert shell.status.cache_notice == ''
        assert 'Prompt cache:' not in output.getvalue()

        # Across-turn cache drop surfaces `cache drop` and `earlier turn`.
        third = await shell.run_turn(TurnStart(text='after change'))
        assert third.outcome == 'completed'
        assert shell.status.cache_notice == 'cache drop 2k/9k'
        assert (
            'Prompt cache: request 1 reused 2,000 of ~8,600 tokens cached in an earlier turn '
            '(anthropic/claude-sonnet-4-5).' in output.getvalue()
        )

        # Automated wake-up turn does not erase the previous footer notice before the user prompts again.
        automated = await shell.run_turn(TurnStart(text=''), automated=True)
        assert automated.outcome == 'completed'
        assert shell.status.cache_notice == 'cache drop 2k/9k'

        # Switching conversations clears the notice.
        await shell.session.clear()
        assert shell.status.cache_notice == ''
    finally:
        await shell.close('exit')


async def test_hiding_cache_footer_field_keeps_transcript_note_and_narrow_row_hides_cache(tmp_path: Path) -> None:
    (tmp_path / 'note.txt').write_text('hello\n')
    responses = [
        _response([ToolCallPart('read_file', {'path': 'note.txt'})], read=0, write=10_000),
        _response([TextPart('Done.')], read=0, write=10_000),
    ]
    shell, output = await _shell(tmp_path, responses, footer_fields=['model', 'activity'])
    try:
        ended = await shell.run_turn(TurnStart(text='go'))
        assert ended.outcome == 'completed'
        assert shell.status.cache_notice == 'cache miss 0/10k'
        assert 'cache miss 0/10k' not in shell.status.text()
        assert 'Prompt cache: request 2 reused 0 of ~10,000 previously cached tokens' in output.getvalue()
    finally:
        await shell.close('exit')

    # Narrow width drops `cache` before `plugins`, `permissions`, `context`, and `model`.
    status = Status(
        fields=lambda: ['model', 'context', 'activity', 'cache', 'plugins'],
        model='opus',
        context_tokens=50_000,
        context_window=200_000,
        activity='ready',
        cache_notice='cache miss 0/166k',
        status_segments=(lambda: 'sandbox',),
    )
    assert 'cache miss 0/166k' in status.text()
    narrow = ''.join(text for _, text in status.toolbar(width=62))
    assert 'cache miss 0/166k' not in narrow
    assert 'sandbox' in narrow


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
        # Footer shows the latest sub-agent cache drop label.
        assert shell.status.cache_notice == 'sub-agent cache drop 2k/10k'
        assert 'sub-agent cache drop 2k/10k' in shell.status.text()
    finally:
        shell.session.delegations = None
        await shell.close('exit')


async def test_background_subagent_cache_bust_prints_and_releases_held_start_row() -> None:
    """Between turns (`sink=None`), a background task's cache bust updates the footer and prints after any held start row."""
    output = io.StringIO()
    console = Console(file=output, force_terminal=False, width=200)
    notices: list[str] = []
    tasks = Tasks(console=console, conversation_id=lambda: 'conv-1', on_cache_bust=notices.append)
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
    assert notices == ['sub-agent cache miss 0/20k']
    lines = [line for line in output.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    assert 'Explore [abcd1234] scan files' in lines[0]
    assert (
        lines[1]
        == 'Prompt cache (Explore [abcd1234]): request 2 reused 0 of ~20,000 previously cached tokens (anthropic/claude-sonnet-4-5).'
    )
    # A main-run CacheBustDetectedEvent not tracked by `Tasks` returns None from `row`.
    assert tasks.row(bust) is None
    # Delivering without an `on_cache_bust` callback still prints the transcript note cleanly.
    tasks.on_cache_bust = None
    await tasks.deliver(DelegationTaskEvent(task=record, event=bust))
    assert len(notices) == 1


async def test_rewind_clears_previous_cache_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeEditor:
        @asynccontextmanager
        async def suspended(self) -> AsyncGenerator[None]:
            yield

    responses = [ModelResponse(parts=[TextPart('ok')], usage=_usage(write=10_000), provider_name='anthropic')]
    shell, _ = await _shell(tmp_path, responses)
    try:
        await shell.run_turn(TurnStart(text='first'))
        shell.status.cache_notice = 'cache miss 0/10k'

        async def cancel_rewind(session: object, editor: object) -> str:
            return 'No changes.'

        monkeypatch.setattr('pydantic_ai_pax.runtime.session_runtime.rewind', cancel_rewind)
        shell.editor = _FakeEditor()  # type: ignore[assignment]
        await shell._rewind()  # pyright: ignore[reportPrivateUsage]
        assert shell.status.cache_notice == 'cache miss 0/10k'

        async def apply_rewind(session: Conversation, editor: object) -> str:
            await session.commit_messages([])
            return 'Conversation rewound.'

        monkeypatch.setattr('pydantic_ai_pax.runtime.session_runtime.rewind', apply_rewind)
        await shell._rewind()  # pyright: ignore[reportPrivateUsage]
        assert shell.status.cache_notice == ''
    finally:
        shell.editor = None
        await shell.close('exit')


def test_default_settings_include_cache_footer_field() -> None:
    assert 'cache' in Settings().footer_fields

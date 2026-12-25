"""Session roots group UI and agent traces without spreading identity tags."""

import asyncio
import io
import json
import os
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import anyio
import logfire
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent, AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import DEFAULT_PLUGINS, chat
from pydantic_ai_pax.builtin_plugins import logfire_session
from pydantic_ai_pax.builtin_plugins.logfire_session import SessionTracing
from pydantic_ai_pax.cli import headless
from pydantic_ai_pax.cli.command_context import CommandContext
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config import Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    ConversationDeleted,
    LiveSessions,
    PluginHost,
    SessionStart,
    TurnEnd,
    TurnStart,
)
from pydantic_ai_pax.runtime.session import Session, current_session_id
from pydantic_ai_pax.runtime.session_runtime import create_shell
from pydantic_ai_pax.ui import telemetry
from pydantic_ai_pax.ui.menus.session_browser import SessionBrowser
from tests.pax.test_forks import Model
from tests.pax.test_logfire import Recorder, close, load_logfire, make_host, operation, recorder as recorder

TEAM: dict[str, JsonValue] = {'name': 'LOGFIRE_TOKEN_TEAM'}
SIGNED_IN: dict[str, JsonValue] = {'email': 'signed-in@example.com', 'token': TEAM}


@pytest.mark.parametrize('ui_events', [False, True])
@pytest.mark.parametrize('email', [None, 'developer@example.com'])
@pytest.mark.parametrize('multiple_plugins', [False, True])
async def test_session_root_groups_turns_tools_and_nested_runs(
    recorder: Recorder, ui_events: bool, email: str | None, multiple_plugins: bool
) -> None:
    signed_in: dict[str, JsonValue] = {'token': TEAM, 'account': {'email': email, 'token': TEAM} if email else None}
    previous = load_logfire(make_host(ui_events=ui_events, **signed_in)) if multiple_plugins else None
    plugin = load_logfire(
        PluginHost(
            name='observability',
            console=Console(file=io.StringIO()),
            settings={'ui_events': ui_events, **signed_in},
            session_id=lambda: 'session-123',
        )
    )
    capabilities = [*(previous.capabilities if previous else ()), *plugin.capabilities]
    agent = Agent(TestModel(), deps_type=type(None), name='parent')
    nested = Agent(TestModel(), deps_type=type(None), name='child')

    @agent.tool_plain
    async def delegate() -> str:
        result = await nested.run('nested', capabilities=capabilities)
        return result.output

    # Neither construction nor startup leaves a current span attached to the caller.
    original = trace.get_current_span()
    provider = TracerProvider(shutdown_on_exit=False)
    with provider.get_tracer('caller').start_as_current_span('unrelated caller') as caller:
        if previous is not None:
            await previous.dispatch(SessionStart(agent=agent))
        await plugin.dispatch(SessionStart(agent=agent))
        try:
            for prompt in ('first', 'second'):
                with telemetry.span('command'):
                    telemetry.record('menu choice')
                    await agent.run(prompt, capabilities=capabilities)
                await plugin.dispatch(TurnEnd(text=prompt, outcome='completed'))
            assert trace.get_current_span().get_span_context() == caller.get_span_context()
        finally:
            await close(plugin)
            if previous is not None:
                await close(previous)
    provider.shutdown()
    assert trace.get_current_span() is original

    spans = recorder.exporters[-1].get_finished_spans()
    root = next(span for span in spans if span.name == 'Pax session')
    assert root.parent is None
    assert root.context is not None
    assert (root.attributes or {})['agent_session_id'] == 'session-123'
    assert root.instrumentation_scope is not None and root.instrumentation_scope.name == 'pax'
    assert (root.attributes or {})['logfire.tags'] == ((email,) if email else ())
    assert (root.attributes or {}).get('user.email') == email
    assert (root.attributes or {})['reason'] == 'exit'
    children = [span for span in spans if span is not root]
    assert children
    assert all(span.context is not None and span.context.trace_id == root.context.trace_id for span in children)
    assert all(span.parent is not None for span in children)
    # Only the root and the log announcing it carry the identity; that log is queryable before the root ends.
    opened = [span for span in children if span.name == 'Pax session opened']
    assert [(span.attributes or {}).get('user.email') for span in opened] == [email] * len(opened)
    children = [span for span in children if span.name != 'Pax session opened']
    assert all({'logfire.tags', 'user.email'}.isdisjoint(span.attributes or {}) for span in children)
    if email:
        assert email not in json.dumps([dict(span.attributes or {}) for span in children])
    tools = [span for span in spans if operation(span) == 'execute_tool']
    nested_runs = [
        span
        for span in spans
        if (span.attributes or {}).get('gen_ai.agent.name') == 'child' and operation(span) == 'invoke_agent'
    ]
    assert len(nested_runs) == len(tools) == 2
    assert [span.parent for span in nested_runs] == [span.context for span in tools]
    ui = [
        span for span in children if span.instrumentation_scope and span.instrumentation_scope.name == telemetry.SCOPE
    ]
    assert bool(ui) is ui_events
    if ui_events:
        commands = [span for span in ui if span.name == 'command']
        choices = [span for span in ui if span.name == 'menu choice']
        assert all(span.parent == root.context for span in commands)
        assert [span.parent for span in choices] == [span.context for span in commands]
        parent_runs = [
            span
            for span in spans
            if operation(span) == 'invoke_agent' and (span.attributes or {}).get('gen_ai.agent.name') == 'parent'
        ]
        assert [span.parent for span in parent_runs] == [span.context for span in commands]


@pytest.mark.parametrize(
    ('settings', 'email'),
    [
        ({}, None),
        ({'token': TEAM, 'account': SIGNED_IN}, 'signed-in@example.com'),
        # The token changed since setup, for example by an older build sharing the settings: the email is stale.
        ({'account': SIGNED_IN}, None),
        ({'token': {'name': 'LOGFIRE_TOKEN_OTHER'}, 'account': SIGNED_IN}, None),
        ({'user_tag': 'git-email', 'token': TEAM, 'account': SIGNED_IN}, 'developer@example.com'),
        ({'user_tag': 'git-email'}, 'developer@example.com'),
        ({'user_tag': False, 'token': TEAM, 'account': SIGNED_IN}, None),
    ],
)
async def test_user_tag_chooses_the_root_email_and_only_git_email_runs_git(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, settings: dict[str, JsonValue], email: str | None
) -> None:
    looked_up = False

    async def configured_email(*, cwd: Path) -> str:
        nonlocal looked_up
        looked_up = True
        return 'developer@example.com'

    monkeypatch.setattr('pydantic_ai_pax.builtin_plugins.logfire.git_email', configured_email)
    host = PluginHost(
        name='observability', console=Console(file=io.StringIO()), settings=settings, session_id=lambda: 'session-1'
    )
    plugin = load_logfire(host)
    await plugin.dispatch(SessionStart(agent=Agent(TestModel())))
    await close(plugin)
    assert looked_up is (settings.get('user_tag') == 'git-email')
    root = next(span for span in recorder.spans() if span.name == 'Pax session')
    assert (root.attributes or {})['logfire.tags'] == ((email,) if email else ())
    assert (root.attributes or {}).get('user.email') == email
    # The root is exported only at exit, so a log under it carries the identity while the session runs.
    [opened] = [span for span in recorder.spans() if span.name == 'Pax session opened']
    assert opened.parent is not None and root.context is not None
    assert opened.parent.span_id == root.context.span_id
    assert (opened.attributes or {})['agent_session_id'] == (root.attributes or {})['agent_session_id']
    assert (opened.attributes or {}).get('logfire.tags') == ((email,) if email else None)
    assert (opened.attributes or {}).get('user.email') == email


async def test_clear_resume_and_reload_follow_saved_conversation_ids(recorder: Recorder, tmp_path: Path) -> None:
    shell = create_shell(
        Agent(TestModel(), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        settings=None,
        project=ProjectSettings(),
        console=Console(file=io.StringIO()),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=tuple(
            plugin.model_copy(update={'settings': {'ui_events': True}})
            for plugin in DEFAULT_PLUGINS
            if plugin.id == 'observability'
        ),
    )
    original = trace.get_current_span()
    try:
        await shell.loader.load_all()
        first_id = shell.session.summary.id
        assert (await shell.run_turn(TurnStart(text='first'), headless=True)).outcome == 'completed'
        child = await shell.fork_session(None, [])
        await child.prompt('fork')
        await shell.session.clear()
        second_id = shell.session.summary.id
        assert (await shell.run_turn(TurnStart(text='second'), headless=True)).outcome == 'completed'
        with telemetry.span('resume command'):
            await shell.session.resume(first_id)
            telemetry.record('after resume')
        assert (await shell.run_turn(TurnStart(text='resumed'), headless=True)).outcome == 'completed'
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loader.reload, 'observability')
        assert (await shell.run_turn(TurnStart(text='reloaded'), headless=True)).outcome == 'completed'
    finally:
        await shell.loader.close('exit')
    assert trace.get_current_span() is original
    roots = [span for span in recorder.spans() if span.name == 'Pax session']
    runs = [span for span in recorder.spans() if operation(span) == 'invoke_agent']
    assert len(roots) == 5
    assert len(runs) == 5
    assert first_id != second_id
    assert [(span.attributes or {})['agent_session_id'] for span in roots] == [
        first_id,
        child.summary.id,
        second_id,
        first_id,
        first_id,
    ]
    assert [span.parent for span in runs] == [span.context for span in roots]
    resumed = next(span for span in recorder.spans() if span.name == 'after resume')
    assert resumed.parent == roots[3].context
    # Resuming continues the conversation's trace; a reload starts a new one.
    assert roots[3].parent == roots[0].context
    assert all(span.parent is None for span in roots if span is not roots[3])
    assert all(span.end_time is not None for span in roots)
    assert all(exporter.closed for exporter in recorder.exporters)


class _Commands(AbstractCapability[None]):
    def __init__(self, *commands: Command) -> None:
        self.commands = commands

    def get_commands(self, context: CommandContext) -> Sequence[Command]:
        return self.commands


@pytest.mark.parametrize(('mode', 'run_turn'), [('id', True), ('browser', True), ('headless', True), ('id', False)])
@pytest.mark.parametrize('ui_events', [False, True])
async def test_startup_resume_opens_only_the_saved_conversation_root(
    recorder: Recorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, run_turn: bool, ui_events: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    agent = Agent(TestModel(call_tools=[], custom_output_text='answer'))
    saved = Session(
        agent, deps=None, conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'), workspace=tmp_path
    )
    await saved.prompt('saved')

    def select(_browser: SessionBrowser) -> str:
        return saved.summary.id

    monkeypatch.setattr(SessionBrowser, 'run', select)

    def announced() -> list[object]:
        opened = [span for span in recorder.spans() if span.name == 'Pax session opened']
        return [(span.attributes or {})['agent_session_id'] for span in opened]

    store = SettingsStore(tmp_path / 'config.db')
    settings = Settings(model=None, session_namer=True)
    plugins = tuple(
        plugin.model_copy(update={'settings': {'ui_events': ui_events}})
        for plugin in DEFAULT_PLUGINS
        if plugin.id == 'observability'
    )
    if mode == 'headless':
        monkeypatch.setattr(headless, 'create_agent', lambda: agent)
        monkeypatch.setattr(headless, 'STOCK_PLUGINS', plugins)
        assert (
            await headless.run_headless(
                text='resumed',
                settings=settings,
                store=store,
                project=ProjectSettings(),
                resume=saved.summary.id,
            )
            == 0
        )
    else:
        idle: list[object] = []

        def probe(args: list[str]) -> str:
            idle.extend(announced())
            return ''

        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            pipe.send_text('/probe\n' + ('resumed\n' if run_turn else '') + '/exit\n')
            await chat(
                agent,
                deps=None,
                plugins=[_Commands(Command(name='probe', description='Probe', handler=probe))],
                console=Console(file=io.StringIO()),
                store=store,
                settings=settings,
                builtin_plugins=plugins,
                resume='' if mode == 'browser' else saved.summary.id,
            )
        # Announced again with the saved ID as soon as startup selects it, before the first prompt is handled.
        assert idle[-1] == saved.summary.id
    roots = [span for span in recorder.spans() if span.name == 'Pax session']
    assert [(span.attributes or {})['agent_session_id'] for span in roots] == [saved.summary.id]
    assert announced()[-1] == saved.summary.id
    root_context = roots[0].context
    assert root_context is not None
    ui = [
        span
        for span in recorder.spans()
        if span is not roots[0] and span.instrumentation_scope and span.instrumentation_scope.name == telemetry.SCOPE
    ]
    assert bool(ui) is ui_events
    if ui_events:
        startup = next(span for span in ui if span.name == 'session started')
        resumed = next(span for span in ui if span.name == 'conversation resumed')
        assert startup.parent == resumed.parent == root_context
    # The browser names sessions in the background, before any root is chosen: its own traces.
    namer = {
        span.context.trace_id
        for span in recorder.spans()
        if span.name == 'invoke_agent session_namer' and span.context is not None
    }
    assert bool(namer) is (mode == 'browser')
    assert all(
        span.context is not None and span.context.trace_id in {root_context.trace_id, *namer}
        for span in recorder.spans()
    )


@pytest.mark.parametrize(('prompt', 'outcome'), [('hello', 'completed'), ('explode', 'failed'), ('block', 'cancelled')])
async def test_fork_turn_end_stays_under_its_saved_conversation_root(
    recorder: Recorder, tmp_path: Path, prompt: str, outcome: str
) -> None:
    model = Model()
    shell = create_shell(
        Agent(FunctionModel(stream_function=model.respond)),
        deps=None,
        plugins=(),
        usage_limits=None,
        settings=None,
        project=ProjectSettings(),
        console=Console(file=io.StringIO()),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=tuple(
            plugin.model_copy(update={'settings': {'ui_events': True}})
            for plugin in DEFAULT_PLUGINS
            if plugin.id == 'observability'
        ),
        headless=True,
    )
    try:
        await shell.loader.load_all()
        await shell.forks.start(prompt)
        (fork,) = shell.forks.records
        if outcome == 'cancelled':
            await model.started.wait()
            fork.task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await fork.task
        else:
            await fork.task
        assert current_session_id() is None
    finally:
        await shell.loader.close('exit')
    roots = [span for span in recorder.spans() if span.name == 'Pax session']
    assert len(roots) == 2
    child_root = next(span for span in roots if (span.attributes or {})['agent_session_id'] == fork.session_id)
    finished = next(span for span in recorder.spans() if span.name == 'turn {outcome}')
    assert (finished.attributes or {})['outcome'] == outcome
    assert finished.parent == child_root.context
    assert 'logfire.tags' not in (finished.attributes or {})


async def test_background_run_keeps_nested_agents_and_threaded_ui_in_its_conversation(recorder: Recorder) -> None:
    plugin = load_logfire(
        PluginHost(
            name='observability',
            console=Console(file=io.StringIO()),
            settings={'ui_events': True},
            session_id=lambda: current_session_id() or 'foreground',
        )
    )
    background = Agent(TestModel(), deps_type=type(None), name='background')
    nested = Agent(TestModel(), deps_type=type(None), name='nested')
    background_session = Session(background, deps=None, plugins=plugin.capabilities)

    @background.tool_plain
    async def delegate() -> str:
        await anyio.to_thread.run_sync(telemetry.record, 'background UI')
        return (await nested.run('nested', capabilities=plugin.capabilities)).output

    try:
        await plugin.dispatch(SessionStart(agent=background))
        await background_session.prompt('fork')
        telemetry.record('foreground UI')
    finally:
        await close(plugin)
    spans = recorder.spans()
    roots = [span for span in spans if span.name == 'Pax session']
    assert [(span.attributes or {})['agent_session_id'] for span in roots] == [
        'foreground',
        background_session.summary.id,
    ]
    runs = [span for span in spans if operation(span) == 'invoke_agent']
    tool = next(span for span in spans if operation(span) == 'execute_tool')
    nested_run, background_run = runs
    assert nested_run.parent == tool.context
    assert background_run.parent == roots[1].context
    background_ui = next(span for span in spans if span.name == 'background UI')
    foreground_ui = next(span for span in spans if span.name == 'foreground UI')
    assert background_ui.parent == tool.context
    assert foreground_ui.parent == roots[0].context


async def roots_ended(recorder: Recorder, count: int) -> None:
    """Wait for `count` session roots to be exported, as `ROOT_LIFETIME` ends them."""
    with anyio.fail_after(5):
        while len([span for span in recorder.spans() if span.name == 'Pax session']) < count:
            await anyio.sleep(0)


async def test_roots_end_within_their_lifetime_even_when_idle_until_exit(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Logfire rejects a span that started over a day before export, so a root left open until exit was lost."""
    monkeypatch.setattr(logfire_session, 'ROOT_LIFETIME', 0)
    session_id: str | None = None
    plugin = load_logfire(
        PluginHost(
            name='observability',
            console=Console(file=io.StringIO()),
            settings={'ui_events': True},
            session_id=lambda: session_id,
        )
    )
    agent = Agent(TestModel(), deps_type=type(None), name='parent')
    nested = Agent(TestModel(), deps_type=type(None), name='child')

    def roots() -> list[ReadableSpan]:
        return [span for span in recorder.spans() if span.name == 'Pax session']

    async def ended(count: int) -> None:
        await roots_ended(recorder, count)

    @agent.tool_plain
    async def delegate() -> str:
        await ended(2)
        # The run's root has ended, but what the run records still nests where it ran.
        telemetry.record('during run')
        return (await nested.run('nested', capabilities=plugin.capabilities)).output

    await plugin.dispatch(SessionStart(agent=agent))
    try:
        # Ended before startup selects the conversation: it is not bound to it, a new root is.
        await ended(1)
        session_id = 'session-1'
        await agent.run('first', capabilities=plugin.capabilities)
        # `/clear` selects another conversation; the first one's ended root stays ended.
        session_id = 'session-2'
        telemetry.record('after run')
        # Left idle until exit, as a terminal left open overnight.
        await ended(3)
    finally:
        await close(plugin)

    spans = recorder.spans()
    provisional, run_root, later = roots()
    assert [(span.attributes or {})['agent_session_id'] for span in (run_root, later)] == ['session-1', 'session-2']
    assert (provisional.attributes or {})['agent_session_id'] not in {'session-1', 'session-2'}
    assert all('reason' not in (span.attributes or {}) for span in roots())
    opened = [span for span in spans if span.name == 'Pax session opened']
    assert [span.parent for span in opened] == [span.context for span in roots()]
    tool = next(span for span in spans if operation(span) == 'execute_tool')
    child_run, parent_run = [span for span in spans if operation(span) == 'invoke_agent']
    assert parent_run.parent == run_root.context
    assert child_run.parent == tool.context
    assert next(span for span in spans if span.name == 'during run').parent == tool.context
    assert next(span for span in spans if span.name == 'after run').parent == later.context


async def test_leaving_a_conversation_ends_its_root_and_resuming_continues_its_trace(recorder: Recorder) -> None:
    """A root stayed open for every conversation the shell had left, until exit or `ROOT_LIFETIME`."""
    session_id = 'first'
    plugin = load_logfire(
        PluginHost(
            name='observability',
            console=Console(file=io.StringIO()),
            settings={'ui_events': True},
            session_id=lambda: session_id,
        )
    )
    agent = Agent(TestModel(), deps_type=type(None))

    def roots() -> list[ReadableSpan]:
        return [span for span in recorder.spans() if span.name == 'Pax session']

    await plugin.dispatch(SessionStart(agent=agent))
    try:
        for session_id in ('first', 'second', 'third'):
            await plugin.dispatch(ConversationChanged(conversation_id=session_id, title=None))
            await agent.run(session_id, capabilities=plugin.capabilities)
        assert [(span.attributes or {})['agent_session_id'] for span in roots()] == ['first', 'second']
        session_id = 'first'
        await plugin.dispatch(ConversationChanged(conversation_id=session_id, title=None))
        await agent.run('resumed', capabilities=plugin.capabilities)
    finally:
        await close(plugin)

    first, _, _, resumed = roots()
    assert [(span.attributes or {})['agent_session_id'] for span in roots()] == ['first', 'second', 'third', 'first']
    assert resumed.parent == first.context
    runs = [span for span in recorder.spans() if operation(span) == 'invoke_agent']
    assert runs[-1].parent == resumed.context


@pytest.mark.parametrize('forget', ['rotate', 'delete'])
async def test_rotation_and_deletion_forget_left_conversations(
    recorder: Recorder, monkeypatch: pytest.MonkeyPatch, forget: str
) -> None:
    """A left conversation resumed after its trace expired, or after it was deleted, starts a new trace."""
    if forget == 'rotate':
        monkeypatch.setattr(logfire_session, 'ROOT_LIFETIME', 0.5)
    session_id = 'first'
    plugin = load_logfire(
        PluginHost(
            name='observability', console=Console(file=io.StringIO()), settings={}, session_id=lambda: session_id
        )
    )
    agent = Agent(TestModel(), deps_type=type(None))

    def roots() -> list[ReadableSpan]:
        return [span for span in recorder.spans() if span.name == 'Pax session']

    await plugin.dispatch(SessionStart(agent=agent))
    try:
        await agent.run('first', capabilities=plugin.capabilities, conversation_id=session_id)
        session_id = 'second'
        await plugin.dispatch(ConversationChanged(conversation_id=session_id, title=None))
        await agent.run('second', capabilities=plugin.capabilities, conversation_id=session_id)
        if forget == 'rotate':
            await roots_ended(recorder, 2)
        else:
            await plugin.dispatch(ConversationDeleted(conversation_id='first'))
        session_id = 'first'
        await plugin.dispatch(ConversationChanged(conversation_id=session_id, title=None))
        await agent.run('again', capabilities=plugin.capabilities)
    finally:
        await close(plugin)
    assert [(span.attributes or {})['agent_session_id'] for span in roots()] == ['first', 'second', 'first']
    assert all(span.parent is None for span in roots())


async def test_switching_keeps_the_roots_of_conversations_other_live_sessions_hold(recorder: Recorder) -> None:
    session_id = 'other'
    held = ['other']

    def subscribe(listener: Callable[[], None]) -> Callable[[], None]:
        return lambda: None

    live = SimpleNamespace(
        listing=lambda: [SimpleNamespace(session_id=held_id) for held_id in held], subscribe=subscribe
    )
    plugin = load_logfire(
        PluginHost(
            name='observability',
            console=Console(file=io.StringIO()),
            settings={},
            session_id=lambda: session_id,
            live=cast(LiveSessions, live),
        )
    )
    agent = Agent(TestModel(), deps_type=type(None))

    def roots() -> list[object]:
        return [(span.attributes or {})['agent_session_id'] for span in recorder.spans() if span.name == 'Pax session']

    await plugin.dispatch(SessionStart(agent=agent))
    try:
        await agent.run('other', capabilities=plugin.capabilities)
        session_id = 'first'
        held = ['other', 'first']
        await plugin.dispatch(ConversationChanged(conversation_id=session_id, title=None))
        await agent.run('first', capabilities=plugin.capabilities)
        session_id = 'second'
        held = ['other', 'second']
        await plugin.dispatch(ConversationChanged(conversation_id=session_id, title=None))
        assert roots() == ['first']
    finally:
        await close(plugin)
    assert sorted(map(str, roots())) == ['first', 'other']


async def test_a_background_run_keeps_its_nesting_when_the_shell_leaves_its_conversation(recorder: Recorder) -> None:
    foreground = 'first'
    plugin = load_logfire(
        PluginHost(
            name='observability',
            console=Console(file=io.StringIO()),
            settings={'ui_events': True},
            session_id=lambda: current_session_id() or foreground,
        )
    )
    background = Agent(TestModel(), deps_type=type(None), name='background')
    nested = Agent(TestModel(), deps_type=type(None), name='nested')
    background_session = Session(background, deps=None, plugins=plugin.capabilities)
    started, switched = anyio.Event(), anyio.Event()

    @background.tool_plain
    async def delegate() -> str:
        started.set()
        await switched.wait()
        return (await nested.run('nested', capabilities=plugin.capabilities)).output

    await plugin.dispatch(SessionStart(agent=background))
    try:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(background_session.prompt, 'fork')
            await started.wait()
            foreground = 'second'
            await plugin.dispatch(ConversationChanged(conversation_id=foreground, title=None))
            switched.set()
    finally:
        await close(plugin)
    spans = recorder.spans()
    tool = next(span for span in spans if operation(span) == 'execute_tool')
    nested_run, background_run = [span for span in spans if operation(span) == 'invoke_agent']
    assert nested_run.parent == tool.context
    roots = [span for span in spans if span.name == 'Pax session']
    assert [(span.attributes or {})['agent_session_id'] for span in roots] == [
        'first',
        background_session.summary.id,
        background_session.summary.id,
    ]
    assert background_run.parent == roots[1].context
    assert roots[2].parent == roots[1].context


@pytest.mark.parametrize('email', [None, '', 'developer@example.com'])
async def test_git_email_uses_git_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, email: str | None
) -> None:
    config = tmp_path / 'gitconfig'
    config.write_text(f'[user]\nemail = {email}\n' if email is not None else '')
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', str(config))
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    assert await logfire_session.git_email(cwd=tmp_path) == (email or None)


async def test_git_email_is_the_repositorys_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A repository's own `user.email` comes from the directory asked about, not the process's."""
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    repo = tmp_path / 'repo'
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    subprocess.run(['git', '-C', str(repo), 'config', 'user.email', 'repo@example.com'], check=True)
    monkeypatch.chdir(tmp_path)
    assert await logfire_session.git_email(cwd=repo) == 'repo@example.com'
    assert await logfire_session.git_email(cwd=tmp_path) is None


@pytest.mark.parametrize('unavailable', ['missing', 'timeout'])
async def test_git_email_is_optional(monkeypatch: pytest.MonkeyPatch, unavailable: str) -> None:
    deadline = anyio.CancelScope()

    async def run_process(command: list[str], *, cwd: Path, check: bool, env: dict[str, str]) -> None:
        assert env['GIT_TERMINAL_PROMPT'] == '0'
        if unavailable == 'missing':
            raise FileNotFoundError('git')
        deadline.cancel()  # The time limit passes while Git runs.
        await anyio.sleep_forever()

    monkeypatch.setattr(logfire_session, 'run_process', run_process)
    if unavailable == 'timeout':

        def timeout(delay: float) -> anyio.CancelScope:
            return deadline

        monkeypatch.setattr(logfire_session, 'move_on_after', timeout)
    assert await logfire_session.git_email(cwd=Path()) is None


async def test_git_email_gives_up_while_git_is_looked_up(monkeypatch: pytest.MonkeyPatch) -> None:
    deadline = anyio.CancelScope()

    def git_executable() -> str:
        anyio.from_thread.run_sync(deadline.cancel)  # The time limit passes while Git is looked up.
        return 'git'

    async def run_process(command: list[str], *, cwd: Path, check: bool) -> None:
        raise AssertionError('Git started after the time limit passed')  # pragma: no cover

    def timeout(delay: float) -> anyio.CancelScope:
        return deadline

    monkeypatch.setattr(logfire_session, 'git_executable', git_executable)
    monkeypatch.setattr(logfire_session, 'run_process', run_process)
    monkeypatch.setattr(logfire_session, 'move_on_after', timeout)
    assert await logfire_session.git_email(cwd=Path()) is None


async def test_a_tracing_started_twice_records_a_run_error_once() -> None:
    tracing = SessionTracing(instance=logfire.Logfire(), session_id=lambda: None)
    tracing.start()
    tracing.start()
    error = ValueError('boom')

    async def handler() -> AgentRunResult[None]:
        raise error

    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run')
    with pytest.raises(ValueError, match='boom'):
        await tracing.wrap_run(ctx, handler=handler)
    # A duplicate registration would record the error twice, so a second match would still succeed.
    assert tracing.raised_in_run(error)
    assert not tracing.raised_in_run(error)
    tracing.end('exit')


async def test_raised_in_run_matches_only_errors_that_left_a_run() -> None:
    tracing = SessionTracing(instance=logfire.Logfire(), session_id=lambda: None)
    tracing.start()
    first, second = ValueError('first'), ValueError('second')

    async def failing(error: Exception) -> None:
        async def handler() -> AgentRunResult[None]:
            raise error

        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run')
        with pytest.raises(type(error)):
            await tracing.wrap_run(ctx, handler=handler)

    await failing(first)
    await failing(second)
    assert tracing.raised_in_run(second)
    assert not tracing.raised_in_run(second)
    assert tracing.raised_in_run(first)
    tracing.end('exit')

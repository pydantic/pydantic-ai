"""`SessionRuntime`: live sessions built over the `PaxProcess` whose stores and services they share."""

import asyncio
import io
import signal
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import ClassVar

import anyio
import httpx2
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.color import ColorSystem
from rich.console import Console
from rich.style import Style

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.messages import ModelMessage, ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openai_codex import OpenAICodexModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import DeferredToolRequests
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.ask_user import (
    AskUserAnsweredEvent,
    AskUserRequest,
    AskUserRequestedEvent,
    AskUserResponse,
    Question,
    QuestionOption,
)
from pydantic_ai_harness.sub_agents import (
    DelegationFinishedEvent,
    DelegationStartedEvent,
    DelegationTask,
    DelegationTaskEvent,
)
from pydantic_ai_pax import Session
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import (
    CommandEnd,
    Plugin,
    SessionEnd,
    SessionEndReason,
    TaskProgress,
    TurnStart,
    git as plugin_git,
)
from pydantic_ai_pax.runtime import memory as runtime_memory
from pydantic_ai_pax.runtime.process import PaxProcess
from pydantic_ai_pax.runtime.question_status import QuestionStatus
from pydantic_ai_pax.runtime.session import resolve_model_name
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.tasks import TaskRouter, Tasks
from pydantic_ai_pax.ui.prompt.image_input import ImageInput
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text
from tests.pax.test_tasks import task


def runtime_over(
    process: PaxProcess, workspace: Path, agent: Agent[None, str] | None = None, *, colored: bool = False
) -> tuple[SessionRuntime[None, str], io.StringIO]:
    workspace.mkdir(exist_ok=True)
    output = io.StringIO()
    console = (
        Console(file=output, color_system='truecolor', width=120)
        if colored
        else Console(file=output, force_terminal=False, width=120)
    )
    runtime = create_shell(
        agent or Agent(TestModel(), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=console,
        settings=Settings(model='test') if agent is None else None,
        store=None,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=workspace,
        process=process,
        signals=False,
    )
    return runtime, output


async def test_a_runtime_without_a_terminal_serves_input_over_the_process_stores(tmp_path: Path) -> None:
    """With no terminal, `send_input` feeds the read loop; the turn is saved in the process's conversation store."""
    process = PaxProcess.open(SettingsStore(tmp_path / 'config.db'))
    runtime, output = runtime_over(process, tmp_path / 'project')
    assert (runtime.process, runtime.context.store, runtime.sessions.store) == (
        process,
        process.store,
        process.conversations,
    )

    runtime.send_input('hello')
    runtime.send_input('/exit')

    assert await runtime.run() == 'exit'
    assert '> hello\n\nsuccess (no tool calls)' in output.getvalue()
    saved = await process.conversations.get(conversation_id=runtime.session.summary.id)
    assert saved.summary.workspace == str((tmp_path / 'project').resolve())


async def test_command_results_and_errors_are_shown_as_returned(tmp_path: Path) -> None:
    """Rich's repr highlighter does not colour a command's result or error, such as `True` or `/set`."""
    process = PaxProcess.open(SettingsStore(tmp_path / 'config.db'))
    runtime, output = runtime_over(process, tmp_path / 'project', colored=True)

    result = '10\u202fkm\xa0ok'
    runtime.commands.register(Command(name='distance', description='Distance', handler=lambda _: result))
    runtime.send_input('/distance')
    runtime.send_input('/set display.thinking')
    runtime.send_input('/set nope 1')
    runtime.send_input('/exit')

    assert await runtime.run() == 'exit'
    lines = output.getvalue().splitlines()
    # The result has no escape codes, and the error only the error colour around the whole line.
    assert result in lines
    assert 'True' in lines
    usage = 'Usage: /set SETTING VALUE. Press Tab for suggestions.'
    assert Style.parse(theme.color(theme.ERROR)).render(usage, color_system=ColorSystem.TRUECOLOR) in lines


async def test_a_failed_command_shows_a_rejected_header_value_redacted(tmp_path: Path) -> None:
    """A command whose error echoes a rejected header value, as a transport's `Illegal header value` does, prints it redacted.

    Not a VCR test: the failing command is local and sends no model request.
    """
    process = PaxProcess.open(SettingsStore(tmp_path / 'config.db'))
    runtime, output = runtime_over(process, tmp_path / 'project')

    def reject(_: list[str]) -> str:
        raise RuntimeError("Client failed to connect: Illegal header value b'Bearer malformedVALUE9f3a2b'")

    runtime.commands.register(Command(name='reject', description='Reject', handler=reject))
    runtime.send_input('/reject')
    runtime.send_input('/exit')

    assert await runtime.run() == 'exit'
    assert "Client failed to connect: Illegal header value '[redacted]'" in output.getvalue()
    assert 'malformedVALUE9f3a2b' not in output.getvalue()


class _CommandEndRecorder(Plugin):
    events: ClassVar[list[CommandEnd]] = []

    async def on_command_end(self, event: CommandEnd) -> None:
        _CommandEndRecorder.events.append(event)


async def test_command_results_and_errors_sanitize_terminal_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slash-command output and errors escape terminal controls before reaching `PromptSurface`, keeping raw `CommandEnd`."""
    _CommandEndRecorder.events.clear()
    recorder = PluginSettings(id='cmd-recorder', factory=f'{__name__}:_CommandEndRecorder')
    process = PaxProcess[None].open(SettingsStore(tmp_path / 'config.db'), builtin_plugins=(recorder,))
    workspace = tmp_path / 'project'
    workspace.mkdir()
    terminal = io.StringIO()
    surface = PromptSurface(output=terminal, size=lambda: (240, 24))
    console = Console(file=surface, force_terminal=False, color_system=None, width=240)
    runtime = create_shell(
        Agent(TestModel(), deps_type=type(None)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=console,
        settings=Settings(model='test'),
        store=None,
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        workspace=workspace,
        process=process,
        signals=False,
    )
    await runtime.loader.load_all()

    result_payload = (
        'start \x1b]52;c;cHJvYmU=\x1b\\ \x1b]52;c;YmVs\x07 \x1b]0;title\x1b\\ '
        '\x1b]9;notice\x1b\\ \x1b[31mred\x1b[0m \x07 \x1b\n\tkept'
    )
    error_payload = 'err \x1b]52;c;ZXJy\x1b\\ \x1b]0;bad\x1b\\ \x1b]9;warn\x1b\\ \x1b[31mfail\x1b[0m \x07 \x1b'
    clone_stderr = 'fatal: \x1b]52;c;Y2xvbmU=\x1b\\ \x1b]9;clone\x07'

    def broken(_: list[str]) -> str:
        raise ValueError(error_payload)

    async def fail_clone(url: str, destination: Path) -> tuple[int, bytes]:
        return 1, clone_stderr.encode()

    monkeypatch.setattr(plugin_git, 'clone_repository', fail_clone)
    runtime.commands.register(Command(name='noisy', description='noisy', handler=lambda _: result_payload))
    runtime.commands.register(Command(name='broken', description='broken', handler=broken))
    runtime.commands.register(Command(name='quiet', description='quiet', handler=lambda _: '\r\n'))

    runtime.send_input('/noisy')
    runtime.send_input('/broken')
    runtime.send_input('/quiet')
    runtime.send_input('/plugins add https://example.com/org/demo.git')
    runtime.send_input('/exit')

    assert await runtime.run() == 'exit'
    transcript = surface.transcript.printed(width=240)
    assert terminal.getvalue() == ''
    assert '\x1b' not in transcript
    assert '\x07' not in transcript
    assert terminal_text(result_payload.splitlines()[0]) in transcript
    assert 'kept' in transcript
    assert '\\x09' not in transcript
    assert '\\x0a' not in transcript
    assert terminal_text(error_payload) in transcript
    assert terminal_text(f'Could not clone the plugin repository: {clone_stderr}') in transcript
    assert '\\x0d' not in transcript

    by_text = {event.text: event for event in _CommandEndRecorder.events}
    assert by_text['/noisy'].output == result_payload
    assert str(by_text['/broken'].error) == error_payload
    assert by_text['/quiet'].output == ''
    assert str(by_text['/plugins add https://example.com/org/demo.git'].error) == (
        f'Could not clone the plugin repository: {clone_stderr}'
    )


async def test_exiting_the_codex_model_leaves_the_shared_provider_open(tmp_path: Path) -> None:
    """Exiting a session's Codex model keeps the process-held provider open until the process itself closes.

    Not a VCR test: a cassette records the requests sent, not whether a provider client stayed open and closed on exit.
    """
    process = PaxProcess.open(SettingsStore(tmp_path / 'config.db'))
    runtime, _ = runtime_over(process, tmp_path / 'a')
    model = await resolve_model_name(runtime.session.resolve_model, 'openai-codex:gpt-5')
    assert type(model) is OpenAICodexModel
    provider = process.codex_providers['openai-codex']
    async with model:
        pass
    assert not provider.client.is_closed()
    await runtime.close('exit')
    assert not provider.client.is_closed(), 'closing one session must not close the process-shared provider'
    await process.aclose()
    assert provider.client.is_closed()
    assert process.codex_providers == {}
    # Closing an already-closed process is an idempotent no-op.
    await process.aclose()


async def test_process_closes_multiple_forgotten_and_unentered_codex_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing a process closes providers across accounts, base URLs, forgotten entries, and sync-built entries.

    Not a VCR test: provider HTTP client lifecycle is internal resource cleanup with no wire exchange.
    """
    # Bypass `track_httpx_clients`' per-test client cache so each provider gets its own distinct HTTP client.
    monkeypatch.setattr('pydantic_ai.providers._oauth_provider.create_async_httpx2_client', httpx2.AsyncClient)
    store = SettingsStore(tmp_path / 'config.db')
    proxy_url = 'https://proxy.example/v1'
    store.save_model_settings('openai-codex@work:gpt-6', {'base_url': proxy_url})
    resolvers: list[ModelResolver] = []
    resolve = ModelResolver.resolve

    async def capture(resolver: ModelResolver, name: str) -> Model | str:
        resolvers.append(resolver)
        return await resolve(resolver, name)

    monkeypatch.setattr(ModelResolver, 'resolve', capture)
    process = PaxProcess.open(store)
    runtime, _ = runtime_over(process, tmp_path / 'a')

    default_model = await resolve_model_name(runtime.session.resolve_model, 'openai-codex:gpt-5')
    work_model = await resolve_model_name(runtime.session.resolve_model, 'openai-codex@work:gpt-5')
    proxy_model = await resolve_model_name(runtime.session.resolve_model, 'openai-codex@work:gpt-6')
    assert default_model is not None and work_model is not None and proxy_model is not None
    default_provider = process.codex_providers['openai-codex']
    work_provider = process.codex_providers['openai-codex@work']
    proxy_provider = process.codex_providers[f'openai-codex@work {proxy_url}']
    # Build one provider synchronously without entering it; process exit still closes it.
    # The session's own sign-in, so signing out goes through the process's release hook.
    auth = resolvers[-1].codex_auth()
    sync_provider = auth.account_provider('openai-codex@sync')

    async with default_model, work_model, proxy_model:
        pass
    assert not any(p.client.is_closed() for p in (default_provider, work_provider, proxy_provider, sync_provider))

    # Forgetting an account drops and closes all its keys (including custom base_url) so next resolve builds afresh.
    await auth.forget('openai-codex@work')
    assert work_provider.client.is_closed() and proxy_provider.client.is_closed()
    assert 'openai-codex@work' not in process.codex_providers
    assert f'openai-codex@work {proxy_url}' not in process.codex_providers
    rebuilt_model = await resolve_model_name(runtime.session.resolve_model, 'openai-codex@work:gpt-5')
    assert rebuilt_model is not None
    rebuilt_provider = process.codex_providers['openai-codex@work']
    assert rebuilt_provider is not work_provider

    async with process:
        pass
    assert all(
        p.client.is_closed() for p in (default_provider, work_provider, proxy_provider, rebuilt_provider, sync_provider)
    )


async def test_runtimes_share_the_process_services(tmp_path: Path) -> None:
    """One task owner, one naming worker and one Codex sign-in, whichever session uses them."""
    process = PaxProcess.open(SettingsStore(tmp_path / 'config.db'))
    a, _ = runtime_over(process, tmp_path / 'a')
    b, _ = runtime_over(process, tmp_path / 'b')
    assert a.tasks is not b.tasks
    assert a.tasks.owner is b.tasks.owner is process.tasks.owner
    assert process.tasks.views == [a.tasks, b.tasks]
    assert a.sessions.namer is b.sessions.namer is process.namer
    assert a.sessions.naming is not b.sessions.naming
    assert process.tasks.owner.directory == tmp_path / 'sessions.db.tasks'
    # Every account's Codex provider, and so its token refresh, is built once for all sessions.
    assert await resolve_model_name(a.session.resolve_model, 'openai-codex:gpt-5') is not None
    provider = process.codex_providers['openai-codex']
    assert await resolve_model_name(b.session.resolve_model, 'openai-codex:gpt-5') is not None
    assert list(process.codex_providers) == ['openai-codex']
    assert process.codex_providers['openai-codex'] is provider
    assert not (a.interrupts.signals or b.interrupts.signals)
    alone, _ = runtime_over(PaxProcess.open(SettingsStore(tmp_path / 'other.db')), tmp_path / 'alone')
    assert alone.tasks.owner is not process.tasks.owner


async def test_closing_one_runtime_leaves_the_others_tasks_running(tmp_path: Path) -> None:
    """The owner stays open while any runtime runs: A's exit cancels A's tasks, whose plugins close, not B's."""
    process = PaxProcess.open(SettingsStore(tmp_path / 'config.db'))
    started, release = anyio.Event(), anyio.Event()

    async def blocked(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await release.wait()
        yield 'B finished.'

    a, a_output = runtime_over(process, tmp_path / 'a')
    b, b_output = runtime_over(process, tmp_path / 'b', Agent(FunctionModel(stream_function=blocked)))
    background = task(conversation_id=b.session.summary.id)
    background.background = True
    # A's own: one of its conversation, and one it started in a conversation it has since left.
    own, earlier = task(task_id='d' * 32, conversation_id=a.session.summary.id), task(task_id='e' * 32)
    # B's, though in the conversation A holds now: it runs with B's plugins.
    foreign = task(task_id='f' * 32, conversation_id=a.session.summary.id)
    reasons: dict[str, str] = {}

    async def run(name: str, runtime: SessionRuntime[None, str]) -> None:
        reasons[name] = await runtime.run()

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(run, 'b', b)
            b.send_input('wait here')
            await started.wait()
            process.tasks.owner.records[background.id] = background
            assert b.background_running() and not a.background_running()
            assert b.plugins_busy('/plugins list') and not a.plugins_busy('/plugins list')
            process.tasks.owner.records.update({own.id: own, earlier.id: earlier, foreign.id: foreign})
            process.tasks.started.update({earlier.id: a.tasks, foreign.id: b.tasks})
            assert a.background_running()
            assert b.tasks.runs(foreign) and not a.tasks.runs(foreign)
            a.send_input('hello')
            a.send_input('/exit')
            await run('a', a)
            assert '> hello\n\nsuccess (no tool calls)' in a_output.getvalue()
            # B's turn is still streaming, and its task is neither cancelled nor finished.
            assert [(record.status, record.outcome) for record in (background, foreign)] == [('running', None)] * 2
            assert [(record.outcome, record.user_stopped) for record in (own, earlier)] == [('cancelled', False)] * 2
            release.set()
            b.send_input('/exit')
    assert reasons == {'a': 'exit', 'b': 'exit'}
    assert 'B finished.' in b_output.getvalue()
    # The last runtime out closes the owner, which cancels what still runs.
    assert (background.status, background.outcome) == ('finished', 'cancelled')


async def test_task_events_reach_only_the_session_holding_the_conversation() -> None:
    """Wake-ups, plugin events and rows go to the conversation's session; every task's progress is kept."""
    router = TaskRouter(directory=None)
    held = {'a': 'a', 'b': 'b'}
    woken: list[str] = []
    fired: dict[str, list[TaskProgress]] = {'a': [], 'b': []}
    outputs = {'a': io.StringIO(), 'b': io.StringIO()}

    def view(name: str) -> Tasks:
        async def fire(event: TaskProgress) -> None:
            fired[name].append(event)

        tasks = Tasks(
            console=Console(file=outputs[name], width=120),
            conversation_id=lambda: held[name],
            router=router,
            fire=fire,
        )
        tasks.wake = lambda: woken.append(name)
        return tasks

    a, b = view('a'), view('b')
    assert router.view('b') is b and router.view('missing') is None
    record = task(conversation_id='b')
    record.background = True
    router.owner.records[record.id] = record
    assert b.running() and not a.running()
    record.status, record.outcome = 'finished', 'ok'
    end = DelegationFinishedEvent(
        agent_name='worker', outcome='failed', output='', truncated=False, usage=None, duration_ms=1000.0
    )
    await router.observe(DelegationTaskEvent(task=record, event=end))
    assert woken == ['b']
    assert [event.task.id for event in fired['b']] == [record.id] and not fired['a']
    assert 'failed' in outputs['b'].getvalue() and not outputs['a'].getvalue()
    # A finished task is no session's any more.
    assert not router.started

    # A session that moves to another conversation keeps the tasks it started counted as its own.
    record.status, record.outcome = 'running', None
    await router.observe(DelegationTaskEvent(task=record))
    assert router.started == {record.id: b}
    held['b'] = 'b2'
    assert b.running() and not b.records() and not a.running()
    # A session that takes the conversation over does not take over B's task, until it resumes the task.
    held['a'] = 'b'
    assert a.records() == (record,) and not a.running()
    start = DelegationStartedEvent(
        agent_name='worker', task='inspect', truncated=False, inherits_tools=True, model=None
    )
    await router.observe(DelegationTaskEvent(task=record, event=start))
    assert router.started == {record.id: a}
    assert a.running() and not b.running()
    # A child runs with its parent's plugins, whichever session holds the conversation when it starts.
    child = task(task_id='c' * 32, parent_id=record.id, conversation_id='b')
    router.started[record.id] = b
    await router.observe(DelegationTaskEvent(task=child, event=start))
    assert router.started[child.id] is b and not a.runs(child)
    router.started[record.id] = a
    # With no session holding its conversation, a task's events reach none, and its progress is still kept.
    held['a'] = 'a'
    router.progress.clear()
    await a.observe(DelegationTaskEvent(task=record))
    assert woken == ['b'] and record.id in router.progress


async def test_the_owner_opens_once_for_overlapping_users(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trims: list[int] = []

    class Glibc:
        def malloc_trim(self, pad: int) -> int:
            trims.append(pad)
            return 1

    def load(name: str | None) -> Glibc:
        return Glibc()

    monkeypatch.setattr(runtime_memory.ctypes, 'CDLL', load)
    monkeypatch.setattr(runtime_memory.sys, 'platform', 'linux')
    router = TaskRouter(directory=tmp_path / 'tasks')
    first, second = (
        Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: name, router=router)
        for name in ('root', 'other')
    )
    async with router.opened(view=first) as owner:
        record = task()
        owner.records[record.id] = record
        async with router.opened(view=second) as again:
            assert again is owner
        # The session that left first ran none of it.
        assert record.status == 'running'
    assert (record.status, record.outcome) == ('finished', 'cancelled')
    assert (tmp_path / 'tasks' / f'{record.id}.json').exists()
    async with router.opened(view=first) as reopened:
        assert reopened.records[record.id].outcome == 'cancelled'
    # Each open of the owner returned the memory its load freed; the second user joined the open owner.
    assert trims == [0, 0]


async def test_a_task_that_ignores_cancellation_does_not_crash_closing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The last session's close logs a task that outlives the owner's drain bound, instead of raising."""
    original = anyio.move_on_after

    def short(delay: float | None, *, shield: bool = False) -> anyio.CancelScope:
        return original(0.01, shield=shield)

    monkeypatch.setattr(anyio, 'move_on_after', short)
    router = TaskRouter(directory=tmp_path / 'tasks')
    view = Tasks(console=Console(file=io.StringIO()), conversation_id=lambda: 'root', router=router)
    started, release = anyio.Event(), anyio.Event()

    async def stuck(record: DelegationTask) -> str:
        started.set()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass
        return 'done'

    async with router.opened(view=view) as owner:
        await owner.delegate(
            agent_name='self', prompt='go', conversation_id='root', model=None, background=True, resume=None, run=stuck
        )
        await started.wait()
    assert 'Delegated tasks did not close cleanly' in caplog.text and 'cleanup timed out' in caplog.text
    release.set()
    (worker,) = [task for task in asyncio.all_tasks() if task.get_name().startswith('delegate-')]
    await worker


async def test_only_the_signalling_session_installs_the_ctrl_c_handler() -> None:
    """Overlapping runs, ending in either order, leave the terminal session's handler and then the original."""
    terminal, background = Interrupts(signals=True), Interrupts(signals=False)
    original = signal.getsignal(signal.SIGINT)
    seen: dict[str, object] = {}
    results: dict[str, bool] = {}
    started = {'terminal': anyio.Event(), 'background': anyio.Event()}
    release = {'terminal': anyio.Event(), 'background': anyio.Event()}
    done = {'terminal': anyio.Event(), 'background': anyio.Event()}

    async def run(interrupts: Interrupts, name: str) -> None:
        async def operation() -> None:
            started[name].set()
            await release[name].wait()
            seen[name] = signal.getsignal(signal.SIGINT)

        results[name] = await interrupts.run(operation())
        done[name].set()

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            # The background run starts first and ends while the terminal's still runs.
            group.start_soon(run, background, 'background')
            await started['background'].wait()
            assert signal.getsignal(signal.SIGINT) == original
            group.start_soon(run, terminal, 'terminal')
            await started['terminal'].wait()
            installed = signal.getsignal(signal.SIGINT)
            assert installed != original
            release['background'].set()
            await done['background'].wait()
            assert signal.getsignal(signal.SIGINT) == installed
            release['terminal'].set()
            await done['terminal'].wait()
            assert seen == {'background': installed, 'terminal': installed}
    assert results == {'background': True, 'terminal': True}
    assert signal.getsignal(signal.SIGINT) == original

    # A session without signals is still cancelled from a key or the browser.
    started['background'] = anyio.Event()
    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(run, background, 'background')
            await started['background'].wait()
            assert signal.getsignal(signal.SIGINT) == original
            assert background.cancel(exit_on_repeat=False)
    assert results['background'] is False
    assert signal.getsignal(signal.SIGINT) == original


def test_a_runtime_takes_its_store_from_the_process(tmp_path: Path) -> None:
    """`store` and `process` name the settings twice, so passing both is refused rather than one dropped."""
    store = SettingsStore(tmp_path / 'config.db')
    with pytest.raises(TypeError, match='`store` or `process`, not both'):
        create_shell(
            Agent(TestModel(), deps_type=type(None)),
            deps=None,
            plugins=(),
            usage_limits=None,
            console=Console(file=io.StringIO()),
            settings=None,
            store=store,
            builtin_plugins=(),
            project=ProjectSettings(),
            headless=True,
            process=PaxProcess.open(store),
        )


class _EndRecorder(Plugin):
    reasons: ClassVar[list[SessionEndReason]] = []

    async def on_session_end(self, event: SessionEnd) -> None:
        _EndRecorder.reasons.append(event.reason)


async def test_close_still_closes_plugins_when_saving_an_unsaved_turn_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-lock failure in `save_unsaved_turn` during `close` still closes plugins and cleans up the runtime."""
    _EndRecorder.reasons.clear()
    recorder = PluginSettings(id='end-recorder', factory=f'{__name__}:_EndRecorder')
    process = PaxProcess[None].open(SettingsStore(tmp_path / 'config.db'), builtin_plugins=(recorder,))
    runtime, _ = runtime_over(process, tmp_path / 'project')
    await runtime.loader.load_all()

    async def fail_save() -> None:
        raise sqlite3.OperationalError('disk I/O error')

    monkeypatch.setattr(runtime.session, 'save_unsaved_turn', fail_save)
    with pytest.raises(sqlite3.OperationalError, match='disk I/O error'):
        await runtime.close('exit')

    assert _EndRecorder.reasons == ['exit']
    assert process.live.runtime(runtime.session.summary.id) is None
    assert runtime.sessions.named not in process.namer.listeners
    assert runtime.tasks not in process.tasks.views


async def test_reload_takes_no_arguments(tmp_path: Path) -> None:
    runtime, _ = runtime_over(PaxProcess.open(SettingsStore(tmp_path / 'config.db')), tmp_path / 'project')
    with pytest.raises(ValueError, match='Usage: /reload'):
        runtime.request_reload(['now'])


async def test_every_run_binds_the_same_terminal_plan_approval(tmp_path: Path) -> None:
    runtime, _ = runtime_over(PaxProcess.open(SettingsStore(tmp_path / 'config.db')), tmp_path / 'project')
    runtime.console = Console(file=io.StringIO(), force_terminal=True)
    runtime.plan_mode.set_active(True)
    handlers: list[HandleDeferredToolCalls[None]] = [
        capability for capability in runtime.run_plugins() if isinstance(capability, HandleDeferredToolCalls)
    ]
    assert len(handlers) == 1
    [handler] = handlers
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run')
    # An unrelated approval is left for later handlers without asking, which pins this handler
    # without reaching for its identity.
    requests = DeferredToolRequests(approvals=[ToolCallPart('other', {}, tool_call_id='x')])
    results = await handler.handle_deferred_tool_calls(ctx, requests=requests)
    assert results is not None and results.approvals == {} and results.calls == {}
    second_handlers: list[HandleDeferredToolCalls[None]] = [
        capability for capability in runtime.run_plugins() if isinstance(capability, HandleDeferredToolCalls)
    ]
    assert len(second_handlers) == 1
    assert id(second_handlers[0]) == id(handler)


async def test_wake_reaches_the_editor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime, _ = runtime_over(PaxProcess.open(SettingsStore(tmp_path / 'config.db')), tmp_path / 'project')
    woken: list[bool] = []
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        editor = LivePrompt(
            console=Console(file=io.StringIO()),
            commands=Commands(),
            history=InMemoryHistory(),
            images=ImageInput(),
            interrupts=Interrupts(),
            toolbar=lambda: [('', 'ready')],
        )
    monkeypatch.setattr(editor, 'wake', lambda: woken.append(True))
    runtime.editor = editor
    assert runtime.wake() and woken == [True]


async def test_fork_without_saved_conversations_has_no_repl_states(tmp_path: Path) -> None:
    runtime, _ = runtime_over(PaxProcess.open(SettingsStore(tmp_path / 'config.db')), tmp_path / 'project')
    runtime.session.conversations = None
    assert (await runtime.fork_session(None, [])).repl_states is None


async def test_run_returns_the_exit_reason(tmp_path: Path) -> None:
    runtime, _ = runtime_over(PaxProcess.open(SettingsStore(tmp_path / 'config.db')), tmp_path / 'project')
    runtime.send_input('/exit')
    assert await runtime.run() == 'exit'


async def test_an_answer_to_a_question_not_waited_on_ends_no_wait(tmp_path: Path) -> None:
    runtime, _ = runtime_over(PaxProcess.open(SettingsStore(tmp_path / 'config.db')), tmp_path / 'project')
    status = QuestionStatus[None](session=runtime.live_session)
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run')
    question = Question(
        header='Pick', question='Which?', options=(QuestionOption(label='A'), QuestionOption(label='B'))
    )
    await status.on_event(ctx, event=AskUserRequestedEvent(request=AskUserRequest(id='asked', questions=(question,))))
    cancelled = AskUserResponse(cancelled=True)
    await status.on_event(ctx, event=AskUserAnsweredEvent(request_id='unknown', response=cancelled))
    assert list(status.waits['run']) == ['asked']
    await status.on_event(ctx, event=AskUserAnsweredEvent(request_id='asked', response=cancelled))
    assert status.waits['run'] == {}


async def test_a_settled_turn_keeps_no_stream_renderer(tmp_path: Path) -> None:
    """Not a VCR test: it checks what the idle session still references, which a cassette cannot show."""
    process = PaxProcess.open(SettingsStore(tmp_path / 'config.db'))
    runtime, _ = runtime_over(process, tmp_path / 'project')
    try:
        assert (await runtime.run_turn(TurnStart(text='hello'))).outcome == 'completed'
        assert runtime.session.on_stream_event is None
    finally:
        await runtime.close('exit')


async def test_context_usage_is_reported_per_response_not_per_streamed_delta() -> None:
    """Not a VCR test: it counts local observer calls per streamed delta, which a cassette cannot show."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        for word in ('one ', 'two ', 'three ', 'four ', 'five '):
            yield word

    session = Session(Agent(FunctionModel(stream_function=stream)), deps=None)
    await session.prompt('first')
    reports: list[int] = []
    session.on_context_usage = reports.append
    await session.prompt('second')
    assert len(reports) == 1


def test_a_runtime_keeps_a_preset_write_diffs_recorder(tmp_path: Path) -> None:
    """A runtime built over a session that already has a recorder keeps that instance.

    Not a VCR test: building a runtime sends no provider request.
    """
    agent: Agent[None, str] = Agent(TestModel())
    session = Session(agent, deps=None, workspace=tmp_path)
    session.track_write_diffs()
    preset = session.write_diffs
    process = PaxProcess.open(SettingsStore(tmp_path / 'config.db'))
    runtime, _ = runtime_over(process, tmp_path / 'project')
    fresh = SessionRuntime(
        process=runtime.process,
        agent=agent,
        session=session,
        plugins=(),
        loader=runtime.loader,
        commands=runtime.commands,
        console=runtime.console,
        context=runtime.context,
        status=runtime.status,
        interrupts=runtime.interrupts,
        screen=runtime.screen,
        sessions=runtime.sessions,
        speculation=runtime.speculation,
        session_settings=runtime.session_settings,
        spinners=runtime.spinners,
        updates=runtime.updates,
    )
    assert fresh.session.write_diffs is preset

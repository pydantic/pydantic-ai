"""Post-interrupt batching of consecutive plain composer follow-ups.

Not VCR tests: they drive local shell and session batching with `FunctionModel` and make no provider request.
"""

import sqlite3
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import TypeGuard

import anyio
import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel
from rich.console import Console
from rich.text import Text

from pydantic_ai import (
    Agent,
    AgentRunResult,
    AgentStreamEvent,
    DeferredToolRequests,
    RunContext,
    SkipModelRequest,
)
from pydantic_ai.capabilities import AbstractCapability, CombinedCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    BinaryContent,
    EnqueuedMessagesEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartStartEvent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import Workspace, WorkspaceRef
from pydantic_ai_harness.guardrails import GuardrailResult, InputGuardrail
from pydantic_ai_harness.peers import PeerMessagePart
from pydantic_ai_harness.step_persistence.conversations import ConversationSummary, SqliteSessionStore
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config import PluginSettings, Settings
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.plugins import Plugin, TurnEnd, TurnStart
from pydantic_ai_pax.runtime.interrupt_note import INTERRUPT_NOTE, InterruptNotePart, with_interrupt_note
from pydantic_ai_pax.runtime.pending_deferred import PAUSED_OUTCOMES, PendingDeferredStore
from pydantic_ai_pax.runtime.session import (
    UNKNOWN_OUTCOME_TOOL_RETURN,
    Session,
    latest_workspace_ref,
    local_workspace_provider,
)
from pydantic_ai_pax.runtime.session_runtime import SessionRuntime, create_shell
from pydantic_ai_pax.runtime.shell_parts import ShellOutputPart
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts
from pydantic_ai_pax.ui.prompt.live_prompt import LivePrompt
from pydantic_ai_pax.ui.prompt.prompt_queue import PromptInbox, QueuedPrompt, is_plain_followup
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.pax.test_live_prompt import editor
from tests.pax.test_tasks import task


def _shell(
    agent: Agent[None, str],
    tmp_path: Path,
    transcript: StringIO,
    *,
    headless: bool = False,
) -> SessionRuntime[None, str]:
    return create_shell(
        agent,
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=transcript, force_terminal=not headless, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=headless,
    )


def _queue(live: LivePrompt, *texts: str) -> None:
    for text in texts:
        live.buffer.replace(text)
        live.feed('enter')


@asynccontextmanager
async def _bound_editor(shell: SessionRuntime[None, str]) -> AsyncGenerator[LivePrompt]:
    """The editor bound to `shell`, whose turns save to SQLite, so a stalled runner is no hang (#19369)."""
    async with editor(key_wait_limit=READINESS_WAIT_TIMEOUT) as (live, _, _):
        live.interrupts = shell.interrupts
        live.images = shell.images
        live.commands = shell.commands
        shell.bind(live)
        try:
            yield live
        finally:
            shell.bind(None)


def _typed(part: object) -> TypeGuard[UserPromptPart]:
    """A prompt part the user typed, not the interrupt note the model is sent after Esc."""
    return isinstance(part, UserPromptPart) and INTERRUPT_NOTE not in str(part.content)


def _last_user_parts(messages: Sequence[ModelMessage]) -> list[UserPromptPart]:
    """The `UserPromptPart`s of the final `ModelRequest` in `messages`."""
    request = next(m for m in reversed(messages) if isinstance(m, ModelRequest))
    return [part for part in request.parts if _typed(part)]


def _all_user_contents(messages: Sequence[ModelMessage]) -> list[object]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if _typed(part)
    ]


async def test_three_queued_plain_prompts_after_escape_deliver_in_one_request(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    second_done = anyio.Event()
    seen_requests: list[list[UserPromptPart]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        parts = _last_user_parts(messages)
        seen_requests.append(parts)
        if len(seen_requests) == 1:
            yield 'streaming first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield 'batched reply'
        second_done.set()

    transcript = StringIO()
    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, transcript)
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'marker-one', 'marker-two', 'marker-three')
            await anyio.sleep(0)
            assert len(seen_requests) == 1, 'no subsequent request before Escape'
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await second_done.wait()
            # Give `_read_loop` a tick to return to idle read before closing with EOF.
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert len(seen_requests) == 2
    assert [part.content for part in seen_requests[1]] == ['marker-one', 'marker-two', 'marker-three']
    output = Text.from_ansi(transcript.getvalue()).plain
    assert output.count('> marker-one') == output.count('> marker-two') == output.count('> marker-three') == 1
    assert output.index('> marker-one') < output.index('> marker-two') < output.index('> marker-three')
    batched_request = next(
        m
        for m in shell.session.messages
        if isinstance(m, ModelRequest) and any(_typed(p) and p.content == 'marker-one' for p in m.parts)
    )
    assert [p.content for p in batched_request.parts if _typed(p)] == [
        'marker-one',
        'marker-two',
        'marker-three',
    ]


async def test_batched_turn_with_tool_call_does_not_duplicate_prompts(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    turn_done = anyio.Event()
    requests: list[list[ModelMessage]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        requests.append(list(messages))
        if len(requests) == 1:
            yield 'hold '
            first_streaming.set()
            await anyio.sleep_forever()
        if any(isinstance(p, ToolReturnPart) for m in messages if isinstance(m, ModelRequest) for p in m.parts):
            yield 'after tool'
            turn_done.set()
            return
        yield {0: DeltaToolCall(name='ping', json_args='{}', tool_call_id='call-1')}

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain
    async def ping() -> str:
        return 'pong'

    transcript = StringIO()
    shell = _shell(agent, tmp_path, transcript)
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'alpha', 'beta', 'gamma')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await turn_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert len(requests) == 3
    assert [p.content for p in _last_user_parts(requests[1])] == ['alpha', 'beta', 'gamma']
    final_contents = _all_user_contents(shell.session.messages)
    assert final_contents.count('alpha') == 1
    assert final_contents.count('beta') == 1
    assert final_contents.count('gamma') == 1


async def test_normal_completion_keeps_queued_prompts_as_separate_turns(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    release_first = anyio.Event()
    all_done = anyio.Event()
    seen_requests: list[list[object]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await release_first.wait()
            yield 'done'
            return
        yield f'reply {len(seen_requests)}'
        if len(seen_requests) == 4:
            all_done.set()

    transcript = StringIO()
    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, transcript)
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'one', 'two', 'three')
            release_first.set()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await all_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert seen_requests == [['start'], ['one'], ['two'], ['three']]


async def test_interrupt_batching_stops_at_commands(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    all_done = anyio.Event()
    seen_requests: list[list[object]] = []
    ran_commands: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield f'reply {len(seen_requests)}'
        if len(seen_requests) == 3:
            all_done.set()

    transcript = StringIO()
    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, transcript)
    shell.commands.register(
        Command(
            name='ping', description='Ping test command', handler=lambda args: ran_commands.append('ping') or 'pong'
        )
    )
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'alpha', 'beta', '/ping', 'gamma')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await all_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert seen_requests == [['start'], ['alpha', 'beta'], ['gamma']]
    assert ran_commands == ['ping']


async def test_interrupt_batching_stops_at_shell_passthrough(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    all_done = anyio.Event()
    seen_requests: list[list[object]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield f'reply {len(seen_requests)}'
        if len(seen_requests) == 3:
            all_done.set()

    transcript = StringIO()
    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, transcript)
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'alpha', '!echo shell-passthrough', 'beta')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await all_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert len(seen_requests) == 3
    assert seen_requests[:2] == [['start'], ['alpha']]
    assert seen_requests[2][-1] == 'beta'
    assert any(
        '<pyai:data kind="pax.shell_output" command="echo shell-passthrough"' in str(item)
        for item in seen_requests[2][:-1]
    )
    shell_parts = [
        part
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ShellOutputPart)
    ]
    assert len(shell_parts) == 1
    assert shell_parts[0].command == 'echo shell-passthrough'
    assert 'shell-passthrough' in shell_parts[0].content


async def test_command_at_head_after_interrupt_does_not_batch_later_prompts(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    all_done = anyio.Event()
    seen_requests: list[list[object]] = []
    ran_commands: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield f'reply {len(seen_requests)}'
        if len(seen_requests) == 3:
            all_done.set()

    transcript = StringIO()
    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, transcript)
    shell.commands.register(
        Command(
            name='ping', description='Ping test command', handler=lambda args: ran_commands.append('ping') or 'pong'
        )
    )
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, '/ping', 'alpha', 'beta')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await all_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert ran_commands == ['ping']
    assert seen_requests == [['start'], ['alpha'], ['beta']]


async def test_interrupt_batching_stops_at_prompt_overrides_and_keeps_literal_symbols(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    all_done = anyio.Event()
    seen_requests: list[tuple[str, list[object]]] = []

    def make_stream(label: str) -> Callable[[list[ModelMessage], AgentInfo], AsyncIterator[str]]:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            seen_requests.append((label, [part.content for part in _last_user_parts(messages)]))
            if len(seen_requests) == 1:
                yield 'first '
                first_streaming.set()
                await anyio.sleep_forever()
            yield f'reply {len(seen_requests)}'
            if len(seen_requests) == 4:
                all_done.set()

        return stream

    default_model = FunctionModel(stream_function=make_stream('default'), model_name='default')
    alt_model = FunctionModel(stream_function=make_stream('alt'), model_name='alt')

    def resolve_model(name: str) -> str | Model:
        if name == 'custom:alt':
            return alt_model
        if name == 'openai:broken':
            raise UserError('missing credentials')
        return name

    transcript = StringIO()
    shell = _shell(Agent(default_model), tmp_path, transcript)
    shell.session.resolve_model = resolve_model
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(
                live,
                'alpha',
                'cost is $5 + $10 and $foo:bar',
                '$custom:alt on alt',
                '$openai:broken nope',
                'gamma',
            )
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await all_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert seen_requests == [
        ('default', ['start']),
        ('default', ['alpha', 'cost is $5 + $10 and $foo:bar']),
        ('alt', ['on alt']),
        ('default', ['gamma']),
    ]
    assert 'missing credentials' in transcript.getvalue()


async def test_interrupt_batching_stops_at_broken_override_without_losing_earlier_prompts(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    all_done = anyio.Event()
    seen_requests: list[list[object]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield f'reply {len(seen_requests)}'
        if len(seen_requests) == 3:
            all_done.set()

    def resolve_model(name: str) -> str:
        assert name == 'openai:broken'
        raise UserError('missing credentials')

    transcript = StringIO()
    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, transcript)
    shell.session.resolve_model = resolve_model
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'alpha', 'beta', '$openai:broken nope', 'after broken')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await all_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert seen_requests == [['start'], ['alpha', 'beta'], ['after broken']]
    assert 'missing credentials' in transcript.getvalue()


async def test_override_at_head_after_interrupt_does_not_absorb_plain_followups(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    all_done = anyio.Event()
    seen_requests: list[tuple[str, list[object]]] = []

    def make_stream(label: str) -> Callable[[list[ModelMessage], AgentInfo], AsyncIterator[str]]:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            seen_requests.append((label, [part.content for part in _last_user_parts(messages)]))
            if len(seen_requests) == 1:
                yield 'first '
                first_streaming.set()
                await anyio.sleep_forever()
            yield f'reply {len(seen_requests)}'
            if len(seen_requests) == 3:
                all_done.set()

        return stream

    default_model = FunctionModel(stream_function=make_stream('default'), model_name='default')
    alt_model = FunctionModel(stream_function=make_stream('alt'), model_name='alt')

    transcript = StringIO()
    shell = _shell(Agent(default_model), tmp_path, transcript)
    shell.session.resolve_model = lambda name: alt_model if name == 'custom:alt' else name
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, '$custom:alt only me', 'stay default')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await all_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert seen_requests == [
        ('default', ['start']),
        ('alt', ['only me']),
        ('default', ['stay default']),
    ]


async def test_interrupt_batching_never_promotes_peer_data_to_user_instructions(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    second_done = anyio.Event()
    captured_second: list[ModelMessage] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        if not first_streaming.is_set():
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        captured_second.extend(messages)
        yield 'done'
        second_done.set()

    transcript = StringIO()
    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, transcript)
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'user-one', 'user-two', 'user-three')
            assert shell.send_message('peer note only', sender='worker') == 'queued'
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await second_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    # In conversation history, user follow-ups stay separate `UserPromptPart`s and peer data stays `PeerMessagePart`.
    history_user_parts = [
        part.content
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if _typed(part)
    ]
    history_peer_parts = [
        (part.sender, part.content)
        for message in shell.session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, PeerMessagePart)
    ]
    assert history_user_parts == ['start', 'user-one', 'user-two', 'user-three']
    assert history_peer_parts == [('worker', 'peer note only')]

    # On the wire (after `prepare_messages`), the three user parts stay plain and in order, while the peer
    # message is framed as peer data rather than merged into user instructions.
    wire_user_parts = [
        part.content
        for message in captured_second
        if isinstance(message, ModelRequest)
        for part in message.parts
        if _typed(part)
    ]
    assert wire_user_parts[1:4] == ['user-one', 'user-two', 'user-three']
    assert 'peer note only' not in wire_user_parts[:4]
    assert any(
        isinstance(content, str) and '<pyai:data kind="peers.message"' in content and 'not by the user' in content
        for content in wire_user_parts[4:]
    )


async def test_interrupt_batching_with_images_and_stops_at_expired_image(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    all_done = anyio.Event()
    seen_requests: list[list[object]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield f'reply {len(seen_requests)}'
        if len(seen_requests) == 3:
            all_done.set()

    image = BinaryContent(data=b'png', media_type='image/png')
    transcript = StringIO()
    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, transcript)
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            marker = shell.images.attach([image]).strip()
            _queue(live, 'first', f'second {marker}', '[image:deadbeef]', 'after expired')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await all_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert seen_requests == [
        ['start'],
        ['first', ['second', image]],
        ['after expired'],
    ]
    assert 'expired' in transcript.getvalue()


async def test_interrupt_batching_via_inbox_without_editor(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    second_done = anyio.Event()
    seen_requests: list[list[object]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield 'batched inbox'
        second_done.set()

    transcript = StringIO()
    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, transcript, headless=True)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(shell.loop)
        shell.send_input('start')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await first_streaming.wait()
        shell.send_input('inbox-1')
        shell.send_input('inbox-2')
        shell.send_input('inbox-3')
        assert shell.interrupts.cancel(exit_on_repeat=False)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await second_done.wait()
        await anyio.sleep(0)
        tasks.cancel_scope.cancel()
    await shell.close('exit')

    assert seen_requests == [['start'], ['inbox-1', 'inbox-2', 'inbox-3']]


async def test_interrupt_batching_stops_if_candidate_vanishes_during_override_check(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    second_done = anyio.Event()
    seen_requests: list[list[object]] = []
    vanished = False

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield 'alpha reply'
        second_done.set()

    transcript = StringIO()
    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, transcript, headless=True)

    def vanish(name: str) -> str:
        nonlocal vanished
        assert not vanished and name == 'unknown:not-a-model'
        vanished = True
        target = next(item for item in shell.queue if 'still plain' in item.text)
        shell.remove_queued(target.id)
        return name

    shell.session.resolve_model = vanish
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(shell.loop)
        shell.send_input('start')
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await first_streaming.wait()
        shell.send_input('alpha')
        shell.send_input('$unknown:not-a-model still plain')
        assert shell.interrupts.cancel(exit_on_repeat=False)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await second_done.wait()
        await anyio.lowlevel.checkpoint()
        tasks.cancel_scope.cancel()
    await shell.close('exit')

    assert vanished is True
    assert seen_requests == [['start'], ['alpha']]
    assert shell.queue == []


async def test_queue_helpers_respect_held_edits_control_signals_and_explicit_steering() -> None:
    assert not is_plain_followup(QueuedPrompt('   '))
    assert not is_plain_followup(QueuedPrompt('/help'))
    assert not is_plain_followup(QueuedPrompt('clear'))
    assert not is_plain_followup(QueuedPrompt('!ls'))
    assert not is_plain_followup(KeyboardInterrupt())
    assert is_plain_followup(QueuedPrompt('plain'))

    inbox = PromptInbox()
    assert inbox.peek_plain_followup() is None
    e1, e2, cmd = QueuedPrompt('one'), QueuedPrompt('two'), QueuedPrompt('/help')
    inbox.put(e1)
    inbox.put(e2)
    inbox.put(cmd)
    assert inbox.peek_plain_followup() is e1
    assert not inbox.pop_followup(e2)
    assert inbox.pop_followup(e1)
    inbox.wake()
    assert inbox.pop_followup(e2)
    assert inbox.peek_plain_followup() is None

    # Explicit steering and held-edit boundaries on LivePrompt.
    steered: list[str] = []

    def accept_steer(text: str) -> bool:
        steered.append(text)
        return True

    async with editor() as (live, _, _):
        live.steer = accept_steer
        _queue(live, 'a', 'b', 'c')
        # Ctrl+N promotes only the single oldest entry.
        live.feed('ctrl-n')
        assert steered == ['a']
        assert live.queued_messages == ('b', 'c')

        # Re-queue three and recall the middle one for editing: batching stops before the held edit.
        assert await live.read() == 'b'
        assert await live.read() == 'c'
        _queue(live, 'first', 'middle', 'last')
        live.feed('up')
        live.feed('up')
        head = live.peek_plain_followup()
        assert head is not None and head.text == 'first'
        assert not live.pop_followup(QueuedPrompt('other'))
        assert live.pop_followup(head)
        # `middle` is being edited right ahead of `last`, so `last` is not popped ahead of it.
        assert live.peek_plain_followup() is None
        live.feed('escape')
        assert live.queued_messages == ('middle', 'last')
        # Pop remaining two, checking both wake-pending and empty clear paths.
        mid = live.peek_plain_followup()
        assert mid is not None and mid.text == 'middle'
        assert live.pop_followup(mid)
        last = live.peek_plain_followup()
        assert last is not None and last.text == 'last'
        assert live.pop_followup(last)
        assert live.peek_plain_followup() is None
        # Control signal at head stops batching.
        live.submit(KeyboardInterrupt())
        assert live.peek_plain_followup() is None


@pytest.mark.parametrize('use_editor', [False, True])
async def test_interrupt_batching_does_not_batch_entry_edited_in_place_during_override_await(
    tmp_path: Path, use_editor: bool
) -> None:
    first_streaming = anyio.Event()
    all_done = anyio.Event()
    seen_requests: list[list[object]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield f'reply {len(seen_requests)}'
        if len(seen_requests) == 3:
            all_done.set()

    transcript = StringIO()
    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, transcript, headless=not use_editor)
    edited = False

    def edit_during_resolve(name: str) -> str:
        nonlocal edited
        assert not edited and name == 'unknown:probe'
        edited = True
        target = next(item for item in shell.queue if 'original' in item.text)
        shell.edit_queued(target.id, 'edited in place')
        return name

    shell.session.resolve_model = edit_during_resolve

    if use_editor:
        async with _bound_editor(shell) as live:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(shell.loop)
                _queue(live, 'start')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await first_streaming.wait()
                _queue(live, 'alpha', '$unknown:probe original')
                live.feed('escape')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await all_done.wait()
                await anyio.sleep(0)
                live.submit(EOFError())
    else:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            shell.send_input('start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            shell.send_input('alpha')
            shell.send_input('$unknown:probe original')
            assert shell.interrupts.cancel(exit_on_repeat=False)
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await all_done.wait()
            await anyio.sleep(0)
            tasks.cancel_scope.cancel()
    await shell.close('eof' if use_editor else 'exit')

    assert edited is True
    assert seen_requests == [['start'], ['alpha'], ['edited in place']]


class _TurnHookSettings(BaseModel):
    action: str = 'cancel'
    target: str = 'first'


_TURN_HOOK_STARTS: list[str] = []
_TURN_HOOK_ENDS: list[tuple[str, str]] = []
_TURN_HOOK_PAUSE: list[tuple[anyio.Event, anyio.Event]] = []


async def _turn_settled(shell: SessionRuntime[None, str]) -> None:
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        while shell.turning:  # pragma: lax no cover
            await anyio.lowlevel.checkpoint()


class _TurnHookPlugin(Plugin[_TurnHookSettings]):
    async def on_turn_start(self, event: TurnStart) -> None:
        _TURN_HOOK_STARTS.append(event.text)
        if event.text != self.settings.target:
            return
        if self.settings.action == 'cancel':
            event.cancel('blocked by policy')
        elif self.settings.action == 'cancel_once':
            if _TURN_HOOK_STARTS.count(self.settings.target) == 1:
                event.cancel('blocked once')
        elif self.settings.action == 'error':
            raise RuntimeError('hook failed')
        elif self.settings.action == 'blank':
            event.text = '   '
        elif self.settings.action == 'override':
            event.text = f'$custom:alt rewritten {self.settings.target}'
        elif self.settings.action == 'pause':
            entered, release = _TURN_HOOK_PAUSE[0]
            entered.set()
            await release.wait()
        else:
            event.text = f'rewritten {self.settings.target}'

    async def on_turn_end(self, event: TurnEnd) -> None:
        _TURN_HOOK_ENDS.append((event.outcome, event.text))


@pytest.mark.parametrize('action', ['cancel', 'error', 'blank'])
async def test_turn_start_cancel_or_blank_rewrite_preserves_batched_followups(tmp_path: Path, action: str) -> None:
    first_streaming = anyio.Event()
    all_done = anyio.Event()
    seen_requests: list[list[object]] = []
    expected_requests = 4 if action == 'blank' else 3

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield f'reply {len(seen_requests)}'
        if len(seen_requests) == expected_requests:
            all_done.set()

    transcript = StringIO()
    shell = create_shell(
        Agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=transcript, force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(
            PluginSettings(
                id='turn-hook',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': action},
            ),
        ),
        project=ProjectSettings(),
        headless=False,
    )
    await shell.loader.load_all()
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'first', 'second', 'third')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await all_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    if action == 'blank':
        assert seen_requests == [['start'], ['   '], ['second'], ['third']]
    else:
        assert seen_requests == [['start'], ['second'], ['third']]


async def test_turn_start_non_empty_rewrite_still_batches_followups(tmp_path: Path) -> None:
    first_streaming = anyio.Event()
    second_done = anyio.Event()
    seen_requests: list[list[object]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield 'batched rewritten'
        second_done.set()

    transcript = StringIO()
    shell = create_shell(
        Agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=transcript, force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(
            PluginSettings(
                id='turn-hook',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': 'rewrite'},
            ),
        ),
        project=ProjectSettings(),
        headless=False,
    )
    await shell.loader.load_all()
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'first', 'second', 'third')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await second_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert seen_requests == [['start'], ['rewritten first', 'second', 'third']]


async def test_session_prompt_with_none_text_and_image_submits_image() -> None:
    seen_parts: list[list[object]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_parts.append([part.content for part in _last_user_parts(messages)])
        yield 'saw image'

    image = BinaryContent(data=b'png-bytes', media_type='image/png')
    session = Session(Agent(FunctionModel(stream_function=stream)), deps=None)
    result = await session.prompt(None, images=[image])
    assert result.output == 'saw image'
    assert seen_parts == [[[image]]]
    assert _all_user_contents(session.messages) == [[image]]


@pytest.mark.parametrize('parallel', [False, True])
async def test_input_guardrail_screens_second_batched_followup(tmp_path: Path, parallel: bool) -> None:
    first_streaming = anyio.Event()
    first_screened = anyio.Event()
    second_started = anyio.Event()
    screened: list[str] = []
    model_calls: list[list[object]] = []

    async def block_secret(prompt: str) -> GuardrailResult:
        screened.append(prompt)
        if 'FORBIDDEN_SECOND' in prompt:
            if parallel:
                await second_started.wait()
            return GuardrailResult.block('blocked batched secret')
        first_screened.set()
        return GuardrailResult.allow()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        model_calls.append([part.content for part in _last_user_parts(messages)])
        if len(model_calls) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        second_started.set()
        await anyio.sleep_forever()
        yield 'model should not answer blocked batch'  # pragma: no cover

    agent = Agent(
        FunctionModel(stream_function=stream),
        capabilities=[InputGuardrail(guard=block_secret, parallel=parallel)],
    )
    transcript = StringIO()
    shell = _shell(agent, tmp_path, transcript)
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
                await first_screened.wait()
            _queue(live, 'first ok', 'second FORBIDDEN_SECOND', 'third ok')
            live.feed('escape')
            live.submit(EOFError())
    await shell.close('eof')

    assert len(screened) == 2
    assert 'first ok' in screened[1]
    assert 'FORBIDDEN_SECOND' in screened[1]
    assert 'third ok' in screened[1]
    if not parallel:
        assert model_calls == [['start']]
    plain = Text.from_ansi(transcript.getvalue()).plain
    assert 'blocked batched secret' in plain
    assert 'model should not answer blocked batch' not in plain


async def test_session_prompt_with_extra_prompts_on_clean_history_screens_all_parts() -> None:
    screened: list[str] = []
    seen_parts: list[list[object]] = []

    def guard(prompt: str) -> GuardrailResult:
        screened.append(prompt)
        if 'BLOCK_EXTRA' in prompt:
            return GuardrailResult.block('blocked extra')
        return GuardrailResult.allow()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_parts.append([part.content for part in _last_user_parts(messages)])
        yield 'ok'

    session = Session(
        Agent(FunctionModel(stream_function=stream), capabilities=[InputGuardrail(guard=guard)]), deps=None
    )
    allowed = await session.prompt('clean first', extra_prompts=[('clean second', ())])
    assert allowed.output == 'ok'
    assert seen_parts == [['clean first', 'clean second']]

    blocked = await session.prompt('clean third', extra_prompts=[('fourth BLOCK_EXTRA', ())])
    assert blocked.output == 'blocked extra'
    assert len(screened) == 2
    assert 'clean third' in screened[1]
    assert 'fourth BLOCK_EXTRA' in screened[1]
    assert len(seen_parts) == 1


async def _session_with_pending_deferred(tmp_path: Path, agent: Agent[None, str]) -> Session[None, str]:
    db_path = tmp_path / 'sessions.db'
    store = SqliteSessionStore(database=db_path)
    workspace = str(tmp_path)
    paused_call = ToolCallPart('danger', {'cmd': 'rm -rf tmp'}, tool_call_id='call-deferred-1')
    paused_messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('initial')]),
        ModelResponse(parts=[paused_call]),
    ]
    summary = ConversationSummary(workspace=workspace, title='paused', outcome='running', run_id='run-1')
    await store.save(summary=summary, messages=paused_messages)
    await PendingDeferredStore(database=db_path).save(
        summary.id,
        run_id='run-1',
        requests=DeferredToolRequests(approvals=[paused_call]),
        messages=paused_messages,
    )
    session = Session(agent, deps=None, conversations=store, workspace=tmp_path)
    await session.resume(summary.id, unattended=True)
    assert session.pending_deferred is not None
    return session


async def test_batched_prompt_over_pending_deferred_requests_delivers_and_persists_all_entries(
    tmp_path: Path,
) -> None:
    seen_requests: list[ModelRequest] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        seen_requests.append(last)
        yield 'after deferred batch'

    agent = Agent(FunctionModel(stream_function=stream), deps_type=type(None))

    @agent.tool_plain
    def danger(cmd: str) -> str:
        return cmd  # pragma: no cover

    session = await _session_with_pending_deferred(tmp_path, agent)
    result = await session.prompt('first', extra_prompts=[('second', ()), ('third', ())])

    assert result.output == 'after deferred batch'
    assert len(seen_requests) == 1
    assert any(
        isinstance(part, ToolReturnPart) and part.tool_call_id == 'call-deferred-1' for part in seen_requests[0].parts
    )
    assert [part.content for part in seen_requests[0].parts if _typed(part)] == [
        'first',
        'second',
        'third',
    ]
    persisted_request = next(
        m
        for m in session.messages
        if isinstance(m, ModelRequest) and any(_typed(p) and p.content == 'first' for p in m.parts)
    )
    assert [part.content for part in persisted_request.parts if _typed(part)] == [
        'first',
        'second',
        'third',
    ]


async def test_held_steering_waits_out_the_turns_that_resume_a_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Held steering is sent ahead of the first typed prompt that starts a turn of its own (#19689).

    A turn without a typed prompt leaves it held, and so does a prompt that resumes a pause for deferred tool calls,
    whose first request carries the calls' results.
    """
    seen_requests: list[ModelRequest] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        last = messages[-1]
        assert isinstance(last, ModelRequest)
        seen_requests.append(last)
        yield 'answered'

    agent = Agent(FunctionModel(stream_function=stream), deps_type=type(None))

    @agent.tool_plain
    def danger(cmd: str) -> str:
        return cmd  # pragma: no cover

    session = await _session_with_pending_deferred(tmp_path, agent)
    store = session.pending_deferred_store
    assert store is not None
    real_delete = store.delete
    held_during: list[list[str]] = []
    steered: list[bool] = []

    async def locked_delete(conversation_id: str) -> None:
        # The turn without a typed prompt stops at the pause's pre-run delete, keeping the pause.
        if not steered:
            steered.append(session.steer('unread'))
            raise sqlite3.OperationalError('database is locked')
        if not held_during:
            held_during.append(list(session.unread_steering))
            raise sqlite3.OperationalError('database is locked')
        await real_delete(conversation_id)

    monkeypatch.setattr(store, 'delete', locked_delete)
    with pytest.raises(sqlite3.OperationalError, match='database is locked'):
        await session.prompt(None)
    assert steered == [True]
    assert session.unread_steering == ['unread'], 'the run never read it, so it is held'
    assert session.pending_deferred is not None

    # Another turn without a typed prompt doesn't take it.
    with pytest.raises(sqlite3.OperationalError, match='database is locked'):
        await session.prompt(None)
    assert held_during == [['unread']]
    assert session.unread_steering == ['unread']

    # The prompt resuming the pause sends the calls' results with it, but not the steering.
    await session.prompt('decline it')
    assert session.pending_deferred is None
    assert await store.get(session.summary.id) is None
    assert any(
        isinstance(part, ToolReturnPart) and part.tool_call_id == 'call-deferred-1' for part in seen_requests[0].parts
    )
    assert [part.content for part in seen_requests[0].parts if _typed(part)] == ['decline it']
    assert session.unread_steering == ['unread']

    # The next typed prompt sends it first.
    await session.prompt('next')
    assert [part.content for part in seen_requests[-1].parts if _typed(part)] == ['unread', 'next']
    assert session.unread_steering == []


@pytest.mark.parametrize('sibling', [False, True], ids=['alone', 'with-completed-sibling'])
async def test_resuming_a_saved_deferred_pause_sends_the_steering_recorded_at_it(tmp_path: Path, sibling: bool) -> None:
    """Steering recorded at a deferred-tool pause reaches the model when a new session resumes the saved pause (#19972).

    Not a VCR test: a `FunctionModel` drives both the pause and the resume and a `SqliteSessionStore` in `tmp_path`
    tracks the `pending_deferred` row, so no provider request is made and there is nothing for a cassette to record.

    Core drains the steering the run took as it paused into history *after* `PendingCheckpoint.observe` wrote the row
    on `DeferredToolRequestsEvent`, so the saved row lacks that steering. A new session that resumes the pause takes
    the row's messages (`_restore_messages`), so the steering must still reach the model exactly once, never twice.
    """
    started, release, drained = anyio.Event(), anyio.Event(), anyio.Event()
    seen_typed: list[list[object]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        seen_typed.append(
            [part.content for m in messages if isinstance(m, ModelRequest) for part in m.parts if _typed(part)]
        )
        if any(isinstance(p, ToolReturnPart) for m in messages if isinstance(m, ModelRequest) for p in m.parts):
            # The resumed run answers the declined approval instead of pausing again.
            yield 'answered'
            return
        started.set()
        await release.wait()
        yield {0: DeltaToolCall(name='need_approval', json_args='{}', tool_call_id='a1')}
        if sibling:
            yield {1: DeltaToolCall(name='read', json_args='{}', tool_call_id='r1')}

    agent = Agent(FunctionModel(stream_function=stream), output_type=[str, DeferredToolRequests], deps_type=type(None))
    reads: list[str] = []

    @agent.tool_plain
    def read() -> str:
        reads.append('read')
        return 'contents'

    @agent.tool_plain(requires_approval=True)
    def need_approval() -> str:
        return 'approved'  # pragma: no cover

    store = SqliteSessionStore(database=tmp_path / 'sessions.db')

    async def hold_at_drain(event: AgentStreamEvent) -> None:
        # Hold the paused run once the steering has been drained into history, so closing the session here leaves the
        # row (written before the drain) resumable without settling it, as a crash or close mid-wait would.
        if isinstance(event, EnqueuedMessagesEvent):
            drained.set()
            await anyio.sleep_forever()

    session = Session(agent, deps=None, conversations=store, workspace=tmp_path, on_stream_event=hold_at_drain)

    async def run_until_closed() -> None:
        await session.prompt('go')

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(run_until_closed)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await started.wait()
        # The run takes the steering while it streams the response that pauses it.
        assert session.steer('mid')
        release.set()
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await drained.wait()
        # Close the session mid-wait: the turn is cancelled, so its outcome stays resumable and the row is not settled.
        tasks.cancel_scope.cancel()

    summary_id = session.summary.id
    assert session.summary.outcome in PAUSED_OUTCOMES
    pending_row = await PendingDeferredStore(database=tmp_path / 'sessions.db').get(summary_id)
    assert pending_row is not None and not pending_row.cancelled

    # A new session resumes the saved pause and answers it; the steering recorded at the pause reaches the model once.
    resumed = Session(agent, deps=None, conversations=store, workspace=tmp_path)
    await resumed.resume(summary_id, unattended=True)
    assert resumed.pending_deferred is not None
    result: AgentRunResult[str | DeferredToolRequests] = await resumed.prompt('decline it')

    assert result.output == 'answered'
    assert resumed.pending_deferred is None
    assert len(seen_typed) == 2
    assert seen_typed[0] == ['go']
    assert seen_typed[-1].count('mid') == 1
    assert 'decline it' in seen_typed[-1]
    assert len(reads) == int(sibling)


@pytest.mark.parametrize('parallel', [False, True])
async def test_batched_prompt_over_pending_deferred_requests_screened_by_input_guardrail(
    tmp_path: Path, parallel: bool
) -> None:
    screened: list[str] = []
    model_started = anyio.Event()
    model_called = False

    async def guard(prompt: str) -> GuardrailResult:
        screened.append(prompt)
        if parallel:
            await model_started.wait()
        assert 'FORBIDDEN_DEFERRED' in prompt
        return GuardrailResult.block('blocked deferred batch')

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal model_called
        model_called = True
        model_started.set()
        await anyio.sleep_forever()
        yield 'should not answer'  # pragma: no cover

    agent = Agent(
        FunctionModel(stream_function=stream),
        deps_type=type(None),
        capabilities=[InputGuardrail(guard=guard, parallel=parallel)],
    )

    @agent.tool_plain
    def danger(cmd: str) -> str:
        return cmd  # pragma: no cover

    session = await _session_with_pending_deferred(tmp_path, agent)
    result = await session.prompt('first ok', extra_prompts=[('second FORBIDDEN_DEFERRED', ()), ('third ok', ())])

    assert result.output == 'blocked deferred batch'
    assert len(screened) == 1
    assert 'first ok' in screened[0]
    assert 'FORBIDDEN_DEFERRED' in screened[0]
    assert 'third ok' in screened[0]
    assert model_called is parallel


def _blocks_after_the_stream() -> Agent[None, str]:
    """An agent whose parallel input guard blocks only once its stream handler has received the whole response.

    The run then raises the guard's refusal instead of ending with it, as the handler may have acted on the
    response. The end of the event stream releases the guard, so the order is fixed rather than raced.
    """
    received = anyio.Event()

    @dataclass
    class ReleaseAtStreamEnd(AbstractCapability[None]):
        async def wrap_run_event_stream(
            self, ctx: RunContext[None], *, stream: AsyncIterable[AgentStreamEvent]
        ) -> AsyncIterable[AgentStreamEvent]:
            streamed = False
            async for event in stream:
                streamed = streamed or isinstance(event, PartStartEvent)
                yield event
            # Not after the stream of the deferred tool results a resumed run handles first.
            if streamed:
                received.set()

    async def guard(prompt: str) -> GuardrailResult:
        await received.wait()
        return GuardrailResult.block('blocked after the stream')

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'should not answer'

    agent = Agent(
        FunctionModel(stream_function=stream),
        deps_type=type(None),
        capabilities=[InputGuardrail(guard=guard, parallel=True), ReleaseAtStreamEnd()],
    )

    @agent.tool_plain
    def danger(cmd: str) -> str:
        return cmd  # pragma: no cover

    return agent


@pytest.mark.parametrize('pending', [False, True], ids=['plain', 'over-pending-deferred'])
async def test_a_parallel_input_guardrail_block_after_the_response_streamed_keeps_its_refusal(
    tmp_path: Path, pending: bool
) -> None:
    """The turn fails with the refusal, and its history ends with it, as when the block comes first.

    The refusal names the workspace the history last worked in, so the next turn continues there.
    """
    agent = _blocks_after_the_stream()
    if pending:
        session = await _session_with_pending_deferred(tmp_path, agent)
    else:
        store = SqliteSessionStore(database=tmp_path / 'sessions.db')
        workspace = WorkspaceRef(provider=local_workspace_provider(), id=str(tmp_path))
        earlier: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart('earlier')]),
            ModelResponse(parts=[TextPart('ready')], workspace_ref=workspace),
        ]
        summary = ConversationSummary(workspace=str(tmp_path), title='earlier', outcome='completed', run_id='run-0')
        await store.save(summary=summary, messages=earlier)
        session = Session(agent, deps=None, conversations=store, workspace=tmp_path)
        await session.resume(summary.id, unattended=True)

    with anyio.fail_after(READINESS_WAIT_TIMEOUT), pytest.raises(SkipModelRequest):
        await session.prompt('FORBIDDEN')

    request, last = session.messages[-2:]
    assert isinstance(request, ModelRequest)
    assert 'FORBIDDEN' in repr(request.parts)
    assert isinstance(last, ModelResponse)
    assert last.text == 'blocked after the stream'
    # The latest response before it: the saved one, or the paused one the resumed run records its workspace on.
    worked_in = latest_workspace_ref(session.messages[:-1])
    assert worked_in is not None
    assert last.workspace_ref == worked_in
    assert last.model_id is not None
    assert 'should not answer' not in repr(session.messages)
    assert session.summary.outcome == 'failed'
    assert session.conversations is not None
    saved = await session.conversations.get(conversation_id=session.summary.id)
    assert isinstance(saved_last := saved.messages[-1], ModelResponse)
    assert saved_last.text == 'blocked after the stream'


async def test_a_skip_a_tool_raises_fails_the_turn_without_keeping_its_response(tmp_path: Path) -> None:
    """A skip that didn't end the request, like a sub-agent's refusal a tool lets through, isn't this turn's answer.

    The turn fails as with any other error: the history ends on the tool call's result, not on the skip's response,
    and the shell reports the error instead of a refusal.
    """

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        yield {0: DeltaToolCall(name='delegate', json_args='{}', tool_call_id='call-1')}

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.tool_plain
    def delegate() -> str:
        raise SkipModelRequest(ModelResponse(parts=[TextPart('a sub-agent refused')]))

    transcript = StringIO()
    shell = _shell(agent, tmp_path, transcript)

    async with shell.process:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            ended = await shell.run_turn(TurnStart(text='go'))

    assert ended.outcome == 'failed'
    assert isinstance(ended.error, SkipModelRequest)
    assert 'a sub-agent refused' not in repr(shell.session.messages)
    output = transcript.getvalue()
    assert 'SkipModelRequest: ' in output
    assert 'Refused:' not in output


async def test_a_parallel_input_guardrail_block_after_the_response_streamed_shows_its_refusal(tmp_path: Path) -> None:
    """The shell replaces the answer it streamed with the refusal the history keeps, not a bare exception name."""
    transcript = StringIO()
    shell = _shell(_blocks_after_the_stream(), tmp_path, transcript)

    async with shell.process:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            ended = await shell.run_turn(TurnStart(text='FORBIDDEN'))

    assert ended.outcome == 'failed'
    assert isinstance(ended.error, SkipModelRequest)
    output = transcript.getvalue()
    assert 'Refused: blocked after the stream' in output
    assert 'The streamed response above was discarded; the conversation keeps this refusal instead.' in output
    assert 'GuardedInputRefusal' not in output
    last = shell.session.messages[-1]
    assert isinstance(last, ModelResponse)
    assert last.text == 'blocked after the stream'


async def test_session_prompt_with_none_text_and_extra_prompts_delivers_and_screens_all_entries() -> None:
    screened: list[str] = []
    seen_parts: list[list[object]] = []

    def guard(prompt: str) -> GuardrailResult:
        screened.append(prompt)
        return GuardrailResult.allow()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_parts.append([part.content for part in _last_user_parts(messages)])
        yield 'received extras'

    agent = Agent(FunctionModel(stream_function=stream), capabilities=[InputGuardrail(guard=guard)])
    session = Session(agent, deps=None)
    result = await session.prompt(None, extra_prompts=[('extra-one', ()), ('extra-two', ())])

    assert result.output == 'received extras'
    assert seen_parts == [['extra-one', 'extra-two']]
    assert _all_user_contents(session.messages) == ['extra-one', 'extra-two']
    assert len(screened) == 1
    assert 'extra-one' in screened[0]
    assert 'extra-two' in screened[0]


async def test_batched_prompt_with_sole_combined_capability_preserves_entries_without_flattening() -> None:
    class _SoleGroup(CombinedCapability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None = None) -> Workspace | None:
            return None

    screened: list[str] = []
    seen_parts: list[list[object]] = []

    def guard(prompt: str) -> GuardrailResult:
        screened.append(prompt)
        return GuardrailResult.allow()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_parts.append([part.content for part in _last_user_parts(messages)])
        yield 'sole ok'

    agent = Agent(
        FunctionModel(stream_function=stream), deps_type=type(None), capabilities=[InputGuardrail(guard=guard)]
    )
    session = Session(agent, deps=None, plugins=[_SoleGroup(capabilities=[])])
    result = await session.prompt('first', extra_prompts=[('second', ())])

    assert result.output == 'sole ok'
    assert session.reads_peer_input is False
    assert seen_parts == [[['first', 'second']]]
    assert len(screened) == 1
    assert 'first' in screened[0]
    assert 'second' in screened[0]


async def test_batched_second_entry_runs_turn_start_rewrite_and_updates_turn_end(tmp_path: Path) -> None:
    _TURN_HOOK_STARTS.clear()
    _TURN_HOOK_ENDS.clear()
    first_streaming = anyio.Event()
    second_done = anyio.Event()
    seen_requests: list[list[object]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield 'batched rewritten second'
        second_done.set()

    transcript = StringIO()
    shell = create_shell(
        Agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=transcript, force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(
            PluginSettings(
                id='turn-hook',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': 'rewrite', 'target': 'second'},
            ),
        ),
        project=ProjectSettings(),
        headless=False,
    )
    await shell.loader.load_all()
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'first', 'second', 'third')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await second_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert seen_requests == [['start'], ['first', 'rewritten second', 'third']]
    assert _TURN_HOOK_STARTS == ['start', 'first', 'second', 'third']
    assert _TURN_HOOK_ENDS == [('cancelled', 'start'), ('completed', 'first\nrewritten second\nthird')]


@pytest.mark.parametrize('action', ['cancel', 'error', 'blank', 'override'])
async def test_batched_second_entry_hook_stop_runs_later_entries_in_order(tmp_path: Path, action: str) -> None:
    """Stopping batching on the second entry still runs later entries in order; cancel/error drops the second entry on its own turn."""
    _TURN_HOOK_STARTS.clear()
    _TURN_HOOK_ENDS.clear()
    first_streaming = anyio.Event()
    all_done = anyio.Event()
    seen_requests: list[tuple[str, list[object]]] = []
    expected_requests = 4 if action in ('blank', 'override') else 3

    def make_stream(label: str) -> Callable[[list[ModelMessage], AgentInfo], AsyncIterator[str]]:
        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            seen_requests.append((label, [part.content for part in _last_user_parts(messages)]))
            if len(seen_requests) == 1:
                yield 'first '
                first_streaming.set()
                await anyio.sleep_forever()
            yield f'reply {len(seen_requests)}'
            if len(seen_requests) == expected_requests:
                all_done.set()

        return stream

    default_model = FunctionModel(stream_function=make_stream('default'), model_name='default')
    alt_model = FunctionModel(stream_function=make_stream('alt'), model_name='alt')

    transcript = StringIO()
    shell = create_shell(
        Agent(default_model),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=transcript, force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(
            PluginSettings(
                id='turn-hook',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': action, 'target': 'second'},
            ),
        ),
        project=ProjectSettings(),
        headless=False,
    )
    shell.session.resolve_model = lambda name: alt_model if name == 'custom:alt' else name
    await shell.loader.load_all()
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'first', 'second', 'third')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await all_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert _TURN_HOOK_STARTS == ['start', 'first', 'second', 'second', 'third']
    if action == 'blank':
        assert seen_requests == [
            ('default', ['start']),
            ('default', ['first']),
            ('default', ['   ']),
            ('default', ['third']),
        ]
        assert _TURN_HOOK_ENDS == [
            ('cancelled', 'start'),
            ('cancelled', '   '),
            ('completed', 'first'),
            ('completed', '   '),
            ('completed', 'third'),
        ]
    elif action == 'override':
        assert seen_requests == [
            ('default', ['start']),
            ('default', ['first']),
            ('alt', ['rewritten second']),
            ('default', ['third']),
        ]
        assert _TURN_HOOK_ENDS == [
            ('cancelled', 'start'),
            ('cancelled', '$custom:alt rewritten second'),
            ('completed', 'first'),
            ('completed', '$custom:alt rewritten second'),
            ('completed', 'third'),
        ]
    else:
        assert seen_requests == [
            ('default', ['start']),
            ('default', ['first']),
            ('default', ['third']),
        ]
        second_own_outcome = 'cancelled' if action == 'cancel' else 'failed'
        assert _TURN_HOOK_ENDS == [
            ('cancelled', 'start'),
            ('cancelled', 'second'),
            ('completed', 'first'),
            (second_own_outcome, 'second'),
            ('completed', 'third'),
        ]


async def test_batched_turn_start_end_contract_for_n_entries_and_cancelled_extra(tmp_path: Path) -> None:
    # 1. Batch of 3 plain prompts fires 3 TurnStart events and 1 TurnEnd whose text joins all 3 with '\n'.
    _TURN_HOOK_STARTS.clear()
    _TURN_HOOK_ENDS.clear()
    first_streaming = anyio.Event()
    batch_done = anyio.Event()
    seen_requests: list[list[object]] = []

    async def stream_batch(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield 'batched'
        batch_done.set()

    shell = create_shell(
        Agent(FunctionModel(stream_function=stream_batch)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'batch.db'),
        builtin_plugins=(
            PluginSettings(
                id='turn-hook',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': 'observe', 'target': ''},
            ),
        ),
        project=ProjectSettings(),
        headless=False,
    )
    await shell.loader.load_all()
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'one', 'two', 'three')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await batch_done.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell.close('eof')

    assert seen_requests == [['start'], ['one', 'two', 'three']]
    assert _TURN_HOOK_STARTS == ['start', 'one', 'two', 'three']
    assert _TURN_HOOK_ENDS == [('cancelled', 'start'), ('completed', 'one\ntwo\nthree')]

    # 2. A cancelled extra entry gets a matching cancelled TurnEnd in turn 1, stays queued, then runs on its own turn.
    _TURN_HOOK_STARTS.clear()
    _TURN_HOOK_ENDS.clear()
    first_streaming2 = anyio.Event()
    all_done2 = anyio.Event()
    seen_requests2: list[list[object]] = []

    async def stream_cancel_once(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests2.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests2) == 1:
            yield 'first '
            first_streaming2.set()
            await anyio.sleep_forever()
        yield f'reply {len(seen_requests2)}'
        if len(seen_requests2) == 4:
            all_done2.set()

    shell2 = create_shell(
        Agent(FunctionModel(stream_function=stream_cancel_once)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'cancel_once.db'),
        builtin_plugins=(
            PluginSettings(
                id='turn-hook',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': 'cancel_once', 'target': 'two'},
            ),
        ),
        project=ProjectSettings(),
        headless=False,
    )
    await shell2.loader.load_all()
    async with _bound_editor(shell2) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell2.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming2.wait()
            _queue(live, 'one', 'two', 'three')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await all_done2.wait()
            await anyio.sleep(0)
            live.submit(EOFError())
    await shell2.close('eof')

    assert seen_requests2 == [['start'], ['one'], ['two'], ['three']]
    assert _TURN_HOOK_STARTS == ['start', 'one', 'two', 'two', 'three']
    assert _TURN_HOOK_ENDS == [
        ('cancelled', 'start'),
        ('cancelled', 'two'),
        ('completed', 'one'),
        ('completed', 'two'),
        ('completed', 'three'),
    ]


@pytest.mark.parametrize('mutation', ['edit', 'remove'])
async def test_batched_entry_mutated_while_turn_start_awaits_emits_cancelled_turn_end(
    tmp_path: Path, mutation: str
) -> None:
    _TURN_HOOK_STARTS.clear()
    _TURN_HOOK_ENDS.clear()
    _TURN_HOOK_PAUSE.clear()
    first_streaming = anyio.Event()
    hook_waiting = anyio.Event()
    hook_release = anyio.Event()
    all_done = anyio.Event()
    seen_requests: list[list[object]] = []
    expected_requests = 4 if mutation == 'edit' else 3

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield f'reply {len(seen_requests)}'
        if len(seen_requests) == expected_requests:
            all_done.set()

    shell = create_shell(
        Agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / f'{mutation}.db'),
        builtin_plugins=(
            PluginSettings(
                id='turn-hook',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': 'pause', 'target': 'second'},
            ),
        ),
        project=ProjectSettings(),
        headless=False,
    )
    await shell.loader.load_all()
    _TURN_HOOK_PAUSE.append((hook_waiting, hook_release))
    try:
        async with _bound_editor(shell) as live:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(shell.loop)
                _queue(live, 'start')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await first_streaming.wait()
                _queue(live, 'first', 'second', 'third')
                live.feed('escape')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await hook_waiting.wait()
                target = next(item for item in shell.queue if item.text == 'second')
                if mutation == 'edit':
                    shell.edit_queued(target.id, 'edited second')
                else:
                    shell.remove_queued(target.id)
                hook_release.set()
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await all_done.wait()
                await anyio.lowlevel.checkpoint()
                live.submit(EOFError())
    finally:
        _TURN_HOOK_PAUSE.clear()
    await shell.close('eof')

    assert shell.queue == []
    if mutation == 'edit':
        assert seen_requests == [['start'], ['first'], ['edited second'], ['third']]
        assert _TURN_HOOK_STARTS == ['start', 'first', 'second', 'edited second', 'third']
        assert _TURN_HOOK_ENDS == [
            ('cancelled', 'start'),
            ('cancelled', 'second'),
            ('completed', 'first'),
            ('completed', 'edited second'),
            ('completed', 'third'),
        ]
    else:
        assert seen_requests == [['start'], ['first'], ['third']]
        assert _TURN_HOOK_STARTS == ['start', 'first', 'second', 'third']
        assert _TURN_HOOK_ENDS == [
            ('cancelled', 'start'),
            ('cancelled', 'second'),
            ('completed', 'first'),
            ('completed', 'third'),
        ]


def _message_summary(messages: Sequence[ModelMessage]) -> list[tuple[str, str | None, list[object]]]:
    """`(kind, state, user_prompt_contents)` per message for exact history assertions; `NOTE` is Pax's interrupt note."""
    return [
        (
            message.kind,
            message.state,
            [
                'NOTE' if isinstance(part, InterruptNotePart) else part.content
                for part in message.parts
                if isinstance(part, (UserPromptPart, InterruptNotePart))
            ],
        )
        for message in messages
    ]


async def test_cancel_before_model_request_appends_preserves_submitted_prompts(tmp_path: Path) -> None:
    """Cancelling after `UserPromptNode` populates `previous` but before the new request lands keeps `submitted`."""
    in_prompt_hook = anyio.Event()
    calls = 0

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        yield f'reply {calls}'

    agent = Agent(FunctionModel(stream_function=stream))

    @agent.system_prompt(dynamic=True)
    async def dynamic_prompt() -> str:
        if calls >= 1:
            in_prompt_hook.set()
            await anyio.sleep_forever()
        return 'system'

    transcript = StringIO()
    shell = _shell(agent, tmp_path, transcript)
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'turn-one')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while calls == 0:  # pragma: lax no cover
                    await anyio.lowlevel.checkpoint()
            await _turn_settled(shell)
            _queue(live, 'queued-one')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await in_prompt_hook.wait()
            assert shell.interrupts.cancel(exit_on_repeat=False)
            await _turn_settled(shell)
            live.submit(EOFError())
    await shell.close('eof')

    expected = snapshot(
        [
            ('request', 'complete', ['turn-one']),
            ('response', 'complete', []),
            ('request', 'interrupted', ['queued-one', 'NOTE']),
        ]
    )
    assert _message_summary(shell.session.messages) == expected
    assert shell.session.conversations is not None
    reopened = await shell.session.conversations.get(conversation_id=shell.session.summary.id)
    assert _message_summary(reopened.messages) == expected


async def test_cancel_during_turn_start_hook_preserves_popped_prompt(tmp_path: Path) -> None:
    """Cancelling while `TurnStart` awaits before `Session.prompt` does not drop the popped prompt."""
    first_streaming = anyio.Event()
    hook_waiting = anyio.Event()
    hook_release = anyio.Event()
    seen_requests: list[list[object]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        yield 'first '
        first_streaming.set()
        await anyio.sleep_forever()

    shell = create_shell(
        Agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(
            PluginSettings(
                id='turn-hook',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': 'pause', 'target': 'queued-head'},
            ),
        ),
        project=ProjectSettings(),
        headless=False,
    )
    await shell.loader.load_all()
    _TURN_HOOK_PAUSE.append((hook_waiting, hook_release))
    try:
        async with _bound_editor(shell) as live:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(shell.loop)
                _queue(live, 'start')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await first_streaming.wait()
                _queue(live, 'queued-head')
                live.feed('escape')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await hook_waiting.wait()
                assert shell.interrupts.cancel(exit_on_repeat=False)
                await _turn_settled(shell)
                live.submit(EOFError())
    finally:
        _TURN_HOOK_PAUSE.clear()
    await shell.close('eof')

    assert _message_summary(shell.session.messages) == snapshot(
        [
            ('request', 'complete', ['start']),
            ('response', 'interrupted', []),
            ('request', 'interrupted', ['NOTE']),
            ('request', 'interrupted', ['queued-head', 'NOTE']),
        ]
    )
    # Cut off before any answer, the prompt and the note share a request, so the note speaks of the turn above.
    note = shell.session.messages[-1].parts[-1]
    assert isinstance(note, InterruptNotePart) and note.content == INTERRUPT_NOTE
    assert INTERRUPT_NOTE.startswith('The user interrupted the turn above')


async def test_cancel_after_turn_start_rewrite_saves_rewritten_prompt(tmp_path: Path) -> None:
    """Cancelling while a later batched entry pauses saves the rewritten head and the follow-up already accepted."""
    first_streaming = anyio.Event()
    hook_waiting = anyio.Event()
    hook_release = anyio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'first '
        first_streaming.set()
        await anyio.sleep_forever()

    shell = create_shell(
        Agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(
            PluginSettings(
                id='rewrite-head',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': 'rewrite', 'target': 'secret-head'},
            ),
            PluginSettings(
                id='pause-third',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': 'pause', 'target': 'third'},
            ),
        ),
        project=ProjectSettings(),
        headless=False,
    )
    await shell.loader.load_all()
    _TURN_HOOK_PAUSE.append((hook_waiting, hook_release))
    try:
        async with _bound_editor(shell) as live:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(shell.loop)
                _queue(live, 'start')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await first_streaming.wait()
                _queue(live, 'secret-head', 'second', 'third')
                live.feed('escape')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await hook_waiting.wait()
                assert shell.interrupts.cancel(exit_on_repeat=False)
                for item in list(shell.queue):
                    shell.remove_queued(item.id)
                await _turn_settled(shell)
                live.submit(EOFError())
    finally:
        _TURN_HOOK_PAUSE.clear()
    await shell.close('eof')

    expected: list[tuple[str, str | None, list[object]]] = [
        ('request', 'complete', ['start']),
        ('response', 'interrupted', []),
        ('request', 'interrupted', ['NOTE']),
        ('request', 'interrupted', ['rewritten secret-head', 'second', 'NOTE']),
    ]
    assert _message_summary(shell.session.messages) == expected
    assert shell.session.conversations is not None
    reopened = await shell.session.conversations.get(conversation_id=shell.session.summary.id)
    assert _message_summary(reopened.messages) == expected


async def test_cancel_while_model_override_resolves_keeps_prompt(tmp_path: Path) -> None:
    """Cancelling while a `$MODEL` word resolves keeps the popped prompt, also in the reopened store."""
    first_streaming = anyio.Event()
    resolving = anyio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'first '
        first_streaming.set()
        await anyio.sleep_forever()

    async def resolve_model(name: str) -> str:
        resolving.set()
        await anyio.sleep_forever()
        raise AssertionError  # pragma: no cover

    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, StringIO())
    shell.session.resolve_model = resolve_model
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, '$custom:alt hi')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await resolving.wait()
            assert shell.interrupts.cancel(exit_on_repeat=False)
            await _turn_settled(shell)
            live.submit(EOFError())
    await shell.close('eof')

    expected: list[tuple[str, str | None, list[object]]] = [
        ('request', 'complete', ['start']),
        ('response', 'interrupted', []),
        ('request', 'interrupted', ['NOTE']),
        ('request', 'interrupted', ['$custom:alt hi', 'NOTE']),
    ]
    assert _message_summary(shell.session.messages) == expected
    assert shell.session.conversations is not None
    reopened = await shell.session.conversations.get(conversation_id=shell.session.summary.id)
    assert _message_summary(reopened.messages) == expected


@pytest.mark.parametrize(
    ('action', 'paused_text', 'saved'),
    [('rewrite', 'rewritten secret-head', ['rewritten secret-head']), ('cancel', 'secret-head', [])],
)
async def test_cancel_during_later_turn_start_hook_keeps_earlier_hook_outcome(
    tmp_path: Path, action: str, paused_text: str, saved: list[str]
) -> None:
    """Cancelling while a later `TurnStart` hook awaits saves an earlier hook's rewrite, or nothing after its cancel."""
    first_streaming = anyio.Event()
    hook_waiting = anyio.Event()
    hook_release = anyio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'first '
        first_streaming.set()
        await anyio.sleep_forever()

    shell = create_shell(
        Agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(
            PluginSettings(
                id='screen-head',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': action, 'target': 'secret-head'},
            ),
            PluginSettings(
                id='pause-head',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': 'pause', 'target': paused_text},
            ),
        ),
        project=ProjectSettings(),
        headless=False,
    )
    await shell.loader.load_all()
    _TURN_HOOK_PAUSE.append((hook_waiting, hook_release))
    try:
        async with _bound_editor(shell) as live:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(shell.loop)
                _queue(live, 'start')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await first_streaming.wait()
                _queue(live, 'secret-head')
                live.feed('escape')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await hook_waiting.wait()
                assert shell.interrupts.cancel(exit_on_repeat=False)
                await _turn_settled(shell)
                live.submit(EOFError())
    finally:
        _TURN_HOOK_PAUSE.clear()
    await shell.close('eof')

    expected: list[tuple[str, str | None, list[object]]] = [
        ('request', 'complete', ['start']),
        ('response', 'interrupted', []),
        ('request', 'interrupted', ['NOTE']),
        *([('request', 'interrupted', [*saved, 'NOTE'])] if saved else []),
    ]
    assert _message_summary(shell.session.messages) == expected
    assert shell.session.conversations is not None
    reopened = await shell.session.conversations.get(conversation_id=shell.session.summary.id)
    assert _message_summary(reopened.messages) == expected


async def test_save_cancelled_prompts_keeps_history_when_store_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store error while saving a pre-`Session.prompt` cancel keeps the prompt in memory and does not crash."""
    first_streaming = anyio.Event()
    hook_waiting = anyio.Event()
    hook_release = anyio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'first '
        first_streaming.set()
        await anyio.sleep_forever()

    shell = create_shell(
        Agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(
            PluginSettings(
                id='turn-hook',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': 'pause', 'target': 'locked-prompt'},
            ),
        ),
        project=ProjectSettings(),
        headless=False,
    )
    await shell.loader.load_all()
    assert shell.session.conversations is not None
    original_save = shell.session.conversations.save
    fail_save = False

    async def flaky_save(**kwargs: object) -> ConversationSummary:
        if fail_save:
            raise sqlite3.OperationalError('database is locked')
        return await original_save(**kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(shell.session.conversations, 'save', flaky_save)
    _TURN_HOOK_PAUSE.append((hook_waiting, hook_release))
    try:
        async with _bound_editor(shell) as live:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(shell.loop)
                _queue(live, 'start')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await first_streaming.wait()
                _queue(live, 'locked-prompt')
                live.feed('escape')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await hook_waiting.wait()
                fail_save = True
                assert shell.interrupts.cancel(exit_on_repeat=False)
                await _turn_settled(shell)
                live.submit(EOFError())
    finally:
        _TURN_HOOK_PAUSE.clear()
    await shell.close('eof')

    assert _message_summary(shell.session.messages) == snapshot(
        [
            ('request', 'complete', ['start']),
            ('response', 'interrupted', []),
            ('request', 'interrupted', ['NOTE']),
            ('request', 'interrupted', ['locked-prompt', 'NOTE']),
        ]
    )


async def test_second_escape_right_after_interrupt_shows_handover_and_protects_queued_turn(tmp_path: Path) -> None:
    """A stray Esc right after a post-interrupt queued turn starts warns instead of cancelling, so the turn completes."""
    first_streaming = anyio.Event()
    second_streaming = anyio.Event()
    release_second = anyio.Event()
    second_done = anyio.Event()
    seen_requests: list[list[object]] = []
    now = [100.0]

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield 'second '
        second_streaming.set()
        await release_second.wait()
        yield 'done'
        second_done.set()

    transcript = StringIO()
    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, transcript)
    async with _bound_editor(shell) as live:
        live.clock = lambda: now[0]
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'follow-one', 'follow-two')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await second_streaming.wait()
            # Stray Esc 0.5s after the queued turn started warns without cancelling it.
            now[0] += 0.5
            live.feed('escape')
            assert live.notice == 'Sending queued messages. Press Esc again to cancel.'
            assert shell.turning
            release_second.set()
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await second_done.wait()
            await anyio.lowlevel.checkpoint()
            live.submit(EOFError())
    await shell.close('eof')

    output = Text.from_ansi(transcript.getvalue()).plain
    assert 'Interrupted. Sending 2 queued messages...' in output
    assert 'Interrupted. Type what to do instead.' not in output
    assert seen_requests == [['start'], ['follow-one', 'follow-two']]


async def test_second_escape_after_warning_or_grace_cancels_queued_turn_and_keeps_prompt(tmp_path: Path) -> None:
    """Pressing Esc a second time after the grace notice cancels the queued turn and retains its prompt."""
    first_streaming = anyio.Event()
    second_streaming = anyio.Event()
    seen_requests: list[list[object]] = []
    now = [100.0]

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_requests.append([part.content for part in _last_user_parts(messages)])
        if len(seen_requests) == 1:
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield 'second '
        second_streaming.set()
        await anyio.sleep_forever()

    transcript = StringIO()
    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, transcript)
    async with _bound_editor(shell) as live:
        live.clock = lambda: now[0]
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'only-one')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await second_streaming.wait()
            now[0] += 0.3
            live.feed('escape')
            assert live.notice == 'Sending queued message. Press Esc again to cancel.'
            assert shell.turning
            # Pressing Esc again cancels it cleanly and preserves the prompt.
            live.feed('escape')
            await _turn_settled(shell)
            live.submit(EOFError())
    await shell.close('eof')

    output = Text.from_ansi(transcript.getvalue()).plain
    assert 'Interrupted. Sending 1 queued message...' in output
    assert _message_summary(shell.session.messages) == snapshot(
        [
            ('request', 'complete', ['start']),
            ('response', 'interrupted', []),
            ('request', 'interrupted', ['NOTE']),
            ('request', 'complete', ['only-one']),
            ('response', 'interrupted', []),
            ('request', 'interrupted', ['NOTE']),
        ]
    )


async def test_escape_after_grace_deadline_cancels_on_first_press(tmp_path: Path) -> None:
    """Once the grace window passes, the first Esc cancels the queued turn immediately and keeps its prompt."""
    first_streaming = anyio.Event()
    second_streaming = anyio.Event()
    now = [100.0]

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        if not first_streaming.is_set():
            yield 'first '
            first_streaming.set()
            await anyio.sleep_forever()
        yield 'second '
        second_streaming.set()
        await anyio.sleep_forever()

    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, StringIO())
    async with _bound_editor(shell) as live:
        live.clock = lambda: now[0]
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await first_streaming.wait()
            _queue(live, 'after-grace')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await second_streaming.wait()
            # Past the grace deadline: a single Esc cancels immediately with no warning notice.
            now[0] += 5.0
            live.feed('escape')
            assert live.notice == ''
            await _turn_settled(shell)
            live.submit(EOFError())
    await shell.close('eof')

    assert _message_summary(shell.session.messages) == snapshot(
        [
            ('request', 'complete', ['start']),
            ('response', 'interrupted', []),
            ('request', 'interrupted', ['NOTE']),
            ('request', 'complete', ['after-grace']),
            ('response', 'interrupted', []),
            ('request', 'interrupted', ['NOTE']),
        ]
    )


async def test_cancel_while_saving_running_turn_head_keeps_submitted_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling while `_begin_turn` saves the running turn head still preserves the submitted prompt."""
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    session = Session(
        Agent(FunctionModel(lambda messages, info: ModelResponse(parts=[]))),
        deps=None,
        conversations=store,
        workspace=tmp_path,
    )
    in_running_save = anyio.Event()
    original_save = store.save

    async def slow_running_save(**kwargs: object) -> ConversationSummary:
        summary = kwargs['summary']
        assert isinstance(summary, ConversationSummary)
        if summary.outcome == 'running':
            in_running_save.set()
            await anyio.sleep_forever()
        return await original_save(**kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(store, 'save', slow_running_save)
    with anyio.CancelScope() as scope:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(session.prompt, 'in-begin-turn')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await in_running_save.wait()
            scope.cancel()

    expected = snapshot([('request', 'interrupted', ['in-begin-turn', 'NOTE'])])
    assert _message_summary(session.messages) == expected
    reopened = await store.get(conversation_id=session.summary.id)
    assert _message_summary(reopened.messages) == expected


async def test_detaching_the_editor_drops_its_queued_turn_escape_guard(tmp_path: Path) -> None:
    """A queued-turn Esc guard one session set doesn't swallow the first Esc of the next session the terminal shows."""
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    first = _shell(Agent(TestModel()), tmp_path / 'a', StringIO())
    second = _shell(Agent(TestModel()), tmp_path / 'b', StringIO())
    started = anyio.Event()

    async def turn() -> None:
        started.set()
        await anyio.sleep_forever()

    async with editor() as (live, _, _):
        for shell in (first, second):
            live.interrupts, live.images, live.commands = shell.interrupts, shell.images, shell.commands
            shell.bind(live)
            if shell is first:
                live.guard_queued_escape(count=1)
                first.bind(None)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(second.interrupts.run, turn())
                await started.wait()
                live.feed('escape')
        assert 'Sending queued' not in live.notice
        second.bind(None)
    await first.close('eof')
    await second.close('eof')


async def test_cleanup_after_the_run_still_shows_interrupting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """While the cancelled turn saves its popped prompt after the run, the rule, status and a repeat Esc say it stops."""
    first_streaming = anyio.Event()
    hook_waiting = anyio.Event()
    hook_release = anyio.Event()
    saving = anyio.Event()
    release_save = anyio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'first '
        first_streaming.set()
        await anyio.sleep_forever()

    shell = create_shell(
        Agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(
            PluginSettings(
                id='turn-hook',
                factory=f'{__name__}:{_TurnHookPlugin.__name__}',
                settings={'action': 'pause', 'target': 'slow-save'},
            ),
        ),
        project=ProjectSettings(),
        headless=False,
    )
    await shell.loader.load_all()
    assert shell.session.conversations is not None
    original_save = shell.session.conversations.save
    hold_save = False

    async def slow_save(**kwargs: object) -> ConversationSummary:
        if hold_save:
            saving.set()
            await release_save.wait()
        return await original_save(**kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(shell.session.conversations, 'save', slow_save)
    _TURN_HOOK_PAUSE.append((hook_waiting, hook_release))
    try:
        async with _bound_editor(shell) as live:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(shell.loop)
                _queue(live, 'start')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await first_streaming.wait()
                _queue(live, 'slow-save')
                live.feed('escape')
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await hook_waiting.wait()
                hold_save = True
                assert shell.interrupts.cancel(exit_on_repeat=False)
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    await saving.wait()
                assert shell.interrupts.interrupting
                assert shell.status.activity == 'interrupting: saving turn'
                assert any('Interrupting' in Text.from_ansi(row).plain for row in live.frame())
                # The first press is the queued turn's grace warning; the next reaches the stopping turn.
                live.feed('escape')
                live.feed('escape')
                assert live.notice == 'Still interrupting (saving turn)...'
                release_save.set()
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    while shell.interrupts.interrupting:  # pragma: lax no cover
                        await anyio.lowlevel.checkpoint()
                assert shell.status.activity == 'ready'
                await _turn_settled(shell)
                live.submit(EOFError())
    finally:
        _TURN_HOOK_PAUSE.clear()
    await shell.close('eof')


async def test_stopping_foreground_tasks_shows_their_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """While an interrupted turn waits on a foreground task's cancellation, the status and a repeat Esc name the stage.

    Not a VCR test: a local `FunctionModel` turn, with the task record and its slow cancel set up in place.
    """
    streaming = anyio.Event()
    stopping = anyio.Event()
    release = anyio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'first '
        streaming.set()
        await anyio.sleep_forever()

    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, StringIO())

    async def slow_cancel(task_id: str, *, user: bool = True) -> None:
        stopping.set()
        await release.wait()

    monkeypatch.setattr(shell.tasks.owner, 'cancel', slow_cancel)
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await streaming.wait()
            child = task(task_id='c' * 32, conversation_id=shell.session.summary.id)
            child.outcome = 'cancelled'
            shell.tasks.owner.records[child.id] = child
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await stopping.wait()
            try:
                assert shell.status.activity == 'interrupting: stopping tasks'
                live.feed('escape')
                assert live.notice == 'Still interrupting (stopping tasks)...'
            finally:
                release.set()  # The cancel is shielded: a failed check must still let it end.
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while shell.interrupts.interrupting:  # pragma: lax no cover
                    await anyio.lowlevel.checkpoint()
            await _turn_settled(shell)
            live.submit(EOFError())
    await shell.close('eof')


async def test_foreground_tasks_stop_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An interrupted turn starts stopping its second foreground task while the first still cleans up, and a failure stays its own.

    Not a VCR test: a local `FunctionModel` turn, with the task records and their cancels set up in place.
    """
    streaming = anyio.Event()
    children = [task(task_id=letter * 32) for letter in 'cde']
    started = {child.id: anyio.Event() for child in children}
    release = anyio.Event()
    stopped: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'first '
        streaming.set()
        await anyio.sleep_forever()

    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, StringIO())

    async def slow_cancel(task_id: str, *, user: bool = True) -> None:
        assert user
        started[task_id].set()
        if task_id == children[1].id:
            raise RuntimeError('stuck')
        await release.wait()
        stopped.append(task_id)

    monkeypatch.setattr(shell.tasks.owner, 'cancel', slow_cancel)
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await streaming.wait()
            for child in children:
                child.conversation_id = shell.session.summary.id
                child.outcome = 'cancelled'
                shell.tasks.owner.records[child.id] = child
            live.feed('escape')
            try:
                with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                    for event in started.values():
                        await event.wait()
                assert stopped == []
            finally:
                release.set()  # The cancel is shielded: a failed check must still let it end.
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while shell.interrupts.interrupting:  # pragma: lax no cover
                    await anyio.lowlevel.checkpoint()
            await _turn_settled(shell)
            live.submit(EOFError())
    await shell.close('eof')
    assert sorted(stopped) == [children[0].id, children[2].id]
    assert f'Delegated task {children[1].id} did not cancel cleanly' in caplog.text


def _notes(messages: Sequence[ModelMessage]) -> list[int]:
    """Where the interrupt note sits among the request parts the model is sent, as it renders them."""
    parts = [part for message in messages if isinstance(message, ModelRequest) for part in message.parts]
    return [i for i, part in enumerate(parts) if isinstance(part, UserPromptPart) and not _typed(part)]


@pytest.mark.parametrize('tool_call', [False, True])
async def test_user_interrupt_tells_the_model_on_the_next_request(tmp_path: Path, tool_call: bool) -> None:
    """After Esc, the history the next run sends holds one note that the user stopped the turn, before the new prompt."""
    streaming = anyio.Event()
    done = anyio.Event()
    seen: list[list[ModelMessage]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        seen.append(list(messages))
        if len(seen) == 1:
            yield 'working '
            streaming.set()
            await anyio.sleep_forever()
        if tool_call and len(seen) == 2:
            yield {0: DeltaToolCall(name='missing_tool', json_args='{}')}
            return
        yield 'ok'
        done.set()

    shell = _shell(Agent(FunctionModel(stream_function=stream)), tmp_path, StringIO())
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await streaming.wait()
            _queue(live, 'next')
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await done.wait()
            live.submit(EOFError())
    await shell.close('eof')

    assert len(seen) == (3 if tool_call else 2)
    assert _notes(seen[0]) == []
    assert all(len(_notes(request)) == 1 for request in seen[1:])
    parts = [part for message in seen[1] if isinstance(message, ModelRequest) for part in message.parts]
    typed = [i for i, part in enumerate(parts) if _typed(part) and part.content == 'next']
    assert _notes(seen[1])[0] < typed[0]


async def test_interrupt_note_follows_the_stored_history_after_a_restart(tmp_path: Path) -> None:
    """A turn cancelled in one Pax is still announced, in the set wording, by the next prompt after resuming it."""
    streaming = anyio.Event()
    seen: list[list[ModelMessage]] = []

    async def hang(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'working '
        streaming.set()
        await anyio.sleep_forever()

    async def answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(list(messages))
        yield 'ok'

    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    first = Session(Agent(FunctionModel(stream_function=hang)), deps=None, conversations=store, workspace=tmp_path)
    first.interrupt_note = 'Stopped on purpose.'
    interrupts = Interrupts(signals=False)

    async def start() -> None:
        await first.prompt('start')

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(interrupts.run, start())
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await streaming.wait()
        assert interrupts.cancel(exit_on_repeat=False)

    second = Session(Agent(FunctionModel(stream_function=answer)), deps=None, conversations=store, workspace=tmp_path)
    await second.resume(first.summary.id, unattended=True)
    await second.prompt('next')
    await second.prompt('again')

    def texts(messages: Sequence[ModelMessage]) -> list[str]:
        return [
            str(p.content)
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, UserPromptPart)
        ]

    first_run = texts(seen[0])
    note = next(i for i, text in enumerate(first_run) if 'Stopped on purpose.' in text)
    assert note < first_run.index('next')
    assert sum('Stopped on purpose.' in text for text in texts(seen[1])) == 1


async def test_interrupt_note_survives_a_shell_line_before_the_next_prompt(tmp_path: Path) -> None:
    """Esc, then a `!` line, then a prompt: the model still hears of the interrupt, in the saved `run.interrupt_note`."""
    streaming = anyio.Event()
    done = anyio.Event()
    seen: list[list[ModelMessage]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(list(messages))
        if len(seen) == 1:
            yield 'working '
            streaming.set()
            await anyio.sleep_forever()
        yield 'ok'
        done.set()

    shell = create_shell(
        Agent(FunctionModel(stream_function=stream)),
        deps=None,
        plugins=(),
        usage_limits=None,
        console=Console(file=StringIO(), force_terminal=True, width=120),
        settings=Settings(model=None, permissions='full', interrupt_note='Stopped on purpose.'),
        store=SettingsStore(tmp_path / 'config.db'),
        builtin_plugins=(),
        project=ProjectSettings(),
    )
    async with _bound_editor(shell) as live:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(shell.loop)
            _queue(live, 'start')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await streaming.wait()
            live.feed('escape')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while shell.turning or shell.interrupts.active:  # pragma: lax no cover
                    await anyio.lowlevel.checkpoint()
            _queue(live, '!true')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                while not any(isinstance(part, ShellOutputPart) for m in shell.session.messages for part in m.parts):
                    await anyio.lowlevel.checkpoint()  # pragma: lax no cover
            _queue(live, 'next')
            with anyio.fail_after(READINESS_WAIT_TIMEOUT):
                await done.wait()
            live.submit(EOFError())
    await shell.close('eof')

    sent = [p for m in seen[1] if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, UserPromptPart)]
    assert sum('Stopped on purpose.' in str(p.content) for p in sent) == 1


async def test_resuming_a_turn_cut_off_while_a_tool_call_streamed_reports_no_unknown_outcome(tmp_path: Path) -> None:
    """A call that never started gets core's neutral return after a restart, not an unknown outcome, beside the note."""
    streaming = anyio.Event()
    seen: list[list[ModelMessage]] = []

    async def hang(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        yield {0: DeltaToolCall(name='write_file', json_args='{"path": "a.txt", ')}
        streaming.set()
        await anyio.sleep_forever()

    async def answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(list(messages))
        yield 'ok'

    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    first = Session(Agent(FunctionModel(stream_function=hang)), deps=None, conversations=store, workspace=tmp_path)
    interrupts = Interrupts(signals=False)

    async def start() -> None:
        await first.prompt('start')

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(interrupts.run, start())
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await streaming.wait()
        assert interrupts.cancel(exit_on_repeat=False)

    second = Session(Agent(FunctionModel(stream_function=answer)), deps=None, conversations=store, workspace=tmp_path)
    await second.resume(first.summary.id, unattended=True)
    await second.prompt('next')

    assert second.unknown_outcome_calls == ()
    results = [
        str(part.content)
        for message in seen[0]
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert results and not any(UNKNOWN_OUTCOME_TOOL_RETURN in result for result in results)
    assert len(_notes(seen[0])) == 1


def test_interrupt_note_leaves_the_history_before_a_cut_off_response_alone() -> None:
    """Closing a cut-off response's calls touches only that response: earlier requests keep their run and metadata.

    Not a VCR test: it builds the history directly and makes no model request.
    """
    earlier: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('start')], run_id='run-1'),
        ModelResponse(parts=[ToolCallPart('read_file', {'path': 'a'}, tool_call_id='c1')], run_id='run-1'),
        ModelRequest(parts=[ToolReturnPart('read_file', 'a', tool_call_id='c1')], run_id='run-1'),
        ModelRequest(parts=[UserPromptPart('steer')], run_id='run-1', metadata={'steering': True}),
    ]
    cut_off = ModelResponse(parts=[ToolCallPart('write_file', {'path': 'b'}, tool_call_id='c2')], run_id='run-1')
    noted = with_interrupt_note([*earlier, cut_off], '')
    assert noted[: len(earlier) + 1] == [*earlier, cut_off]
    closing = noted[-1]
    assert isinstance(closing, ModelRequest)
    assert [type(part) for part in closing.parts] == [ToolReturnPart, InterruptNotePart]

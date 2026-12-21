"""Interrupted requests remain available to the next clarification."""

import signal
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar
from unittest.mock import patch

import anyio
import pytest

from pydantic_ai import Agent, AgentStreamEvent, ModelRequestContext, PartDeltaEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability, CombinedCapability, NativeCompaction
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.code_mode import RunCodeCallPart
from pydantic_ai_pax import Session
from pydantic_ai_pax.runtime.session import (
    UNKNOWN_OUTCOME_TOOL_RETURN,
    ClampOversizedParts,
    stopped_tool_calls,
    unknown_outcome_notice,
)
from pydantic_ai_pax.ui.prompt.interrupts import Interrupts


@pytest.mark.parametrize('stage', ['before_run', 'before_model', 'stream'])
async def test_sigint_retains_request_and_partial_response(stage: str) -> None:
    class Pause(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            if stage == 'before_run':
                signal.raise_signal(signal.SIGINT)
                await anyio.sleep_forever()

    async def instructions(ctx: RunContext[None]) -> str:
        if stage == 'before_model':
            signal.raise_signal(signal.SIGINT)
            await anyio.sleep_forever()
        return ''

    async def observe(event: AgentStreamEvent) -> None:
        if stage == 'stream' and isinstance(event, PartDeltaEvent):
            signal.raise_signal(signal.SIGINT)
            await anyio.sleep_forever()

    agent = Agent(TestModel(custom_output_text='partial answer'), deps_type=type(None), instructions=instructions)
    prior = [ModelRequest(parts=[UserPromptPart('earlier')]), ModelResponse(parts=[TextPart('hello')])]
    session = Session(agent, deps=None, plugins=[Pause()], message_history=prior, on_stream_event=observe)

    async def turn() -> None:
        await session.prompt('make a personality plugin')

    assert not await Interrupts().run(turn())
    assert session.messages[:2] == prior
    assert any(
        isinstance(part, UserPromptPart) and part.content == 'make a personality plugin'
        for message in session.messages
        for part in message.parts
    )
    if stage == 'stream':
        response = next(
            message for message in reversed(session.messages) if isinstance(message, ModelResponse)
        )  # Pax's interrupt note follows it.
        assert response.state == 'interrupted'
        assert any(isinstance(part, TextPart) and part.content for part in response.parts)

    session.plugins = []
    session.on_stream_event = None
    with agent.override(instructions=''):
        result = await session.prompt('use playful plus pedantic')
    assert [
        part.content for message in result.all_messages() for part in message.parts if isinstance(part, UserPromptPart)
    ] == ['earlier', 'make a personality plugin', 'use playful plus pedantic']


async def test_failed_turn_does_not_replace_history() -> None:
    class Fail(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            raise ValueError('failed')

    session = Session(Agent(TestModel()), deps=None)
    await session.prompt('earlier')
    prior = session.messages
    session.plugins = [Fail()]
    with pytest.raises(ValueError, match='failed'):
        await session.prompt('failure')
    assert session.messages == prior
    session.plugins = []
    await session.prompt('retry')


async def test_a_failed_turn_keeps_its_tool_results_without_a_store() -> None:
    """A 429 after a tool ran keeps the call and its result, so the next prompt does not run the tool again.

    Not a VCR test: the failure is a scripted rate limit, which a recording cannot replay on demand.
    """
    calls: list[str] = []
    rate_limited = [True]

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            yield {0: DeltaToolCall(name='push', json_args='{}', tool_call_id='push-1')}
        elif rate_limited:
            rate_limited.clear()
            raise ModelHTTPError(429, 'test', {'message': 'rate limited'})
        else:
            yield 'done'

    agent = Agent(FunctionModel(stream_function=model))

    @agent.tool_plain
    def push() -> str:
        calls.append('push')
        return 'pushed'

    session = Session(agent, deps=None)
    with pytest.raises(ModelHTTPError):
        await session.prompt('push it')
    assert [(type(m).__name__, m.state, [type(p).__name__ for p in m.parts]) for m in session.messages] == [
        ('ModelRequest', 'complete', ['UserPromptPart']),
        ('ModelResponse', 'complete', ['ToolCallPart']),
        ('ModelRequest', 'complete', ['ToolReturnPart']),
        ('ModelResponse', 'interrupted', []),
    ]
    result = await session.prompt('continue')
    assert result.output == 'done'
    assert calls == ['push']


def _two_tool_agent(
    calls: list[str], seen: list[list[tuple[str, object, str]]], *, stop: Callable[[], Awaitable[None]]
) -> Agent[None, str]:
    """An agent whose model calls `push` then `send` once, and records the tool results it is sent."""

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        results: list[tuple[str, object, str]] = [
            (part.tool_name, part.content, part.outcome)
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        if not results:
            yield {0: DeltaToolCall(name='push', json_args='{}', tool_call_id='push-1')}
            yield {1: DeltaToolCall(name='send', json_args='{}', tool_call_id='send-1')}
        else:
            seen.append(results)
            yield 'done'

    agent = Agent(FunctionModel(stream_function=model))

    @agent.tool_plain(sequential=True)
    def push() -> str:
        calls.append('push')
        return 'pushed'

    @agent.tool_plain(sequential=True)
    async def send() -> str:
        calls.append('send')
        await stop()
        # The turn always stops while `send` runs.
        return 'sent'  # pragma: no cover

    return agent


def _turn_shape(messages: list[ModelMessage]) -> list[tuple[str, str, list[str]]]:
    """Each message's type and state, with its parts' tool names, or their types when they belong to no tool."""
    return [
        (
            type(message).__name__,
            message.state,
            [
                part.tool_name if isinstance(part, ToolCallPart | ToolReturnPart) else type(part).__name__
                for part in message.parts
            ],
        )
        for message in messages
    ]


async def test_a_failed_turn_marks_the_tool_it_left_running_unknown_and_never_runs_it_again() -> None:
    """A turn that fails while `send` runs gives `send` an unknown-outcome result, so a retry doesn't run it again.

    Not a VCR test: the failure is a scripted dropped connection inside the tool, which a recording cannot replay.
    """
    calls: list[str] = []
    seen: list[list[tuple[str, object, str]]] = []

    async def drop() -> None:
        raise ConnectionError('connection dropped')

    session = Session(_two_tool_agent(calls, seen, stop=drop), deps=None)
    with pytest.raises(ConnectionError):
        await session.prompt('push and send')
    assert _turn_shape(session.messages) == [
        ('ModelRequest', 'complete', ['UserPromptPart']),
        ('ModelResponse', 'complete', ['push', 'send']),
        ('ModelRequest', 'interrupted', ['push', 'send']),
    ]
    assert session.unknown_outcome_calls == ('send',)

    # Retrying the turn sends the kept results instead of running either tool again.
    result = await session.prompt(None)
    assert result.output == 'done'
    assert calls == ['push', 'send']
    assert seen == [[('push', 'pushed', 'success'), ('send', UNKNOWN_OUTCOME_TOOL_RETURN, 'interrupted')]]
    assert session.unknown_outcome_calls == ()


async def test_a_cancelled_turn_marks_the_tool_it_left_running_unknown_and_never_runs_it_again() -> None:
    calls: list[str] = []
    seen: list[list[tuple[str, object, str]]] = []

    async def interrupt() -> None:
        signal.raise_signal(signal.SIGINT)
        await anyio.sleep_forever()

    session = Session(_two_tool_agent(calls, seen, stop=interrupt), deps=None)

    async def turn() -> None:
        await session.prompt('push and send')

    assert not await Interrupts().run(turn())
    assert session.unknown_outcome_calls == ('send',)
    result = await session.prompt('continue')
    assert result.output == 'done'
    assert calls == ['push', 'send']
    assert seen == [[('push', 'pushed', 'success'), ('send', UNKNOWN_OUTCOME_TOOL_RETURN, 'interrupted')]]


def test_a_result_answers_only_one_of_the_calls_sharing_its_id() -> None:
    """A model that repeats a call ID leaves unanswered each call no result of the same tool answered.

    Not a VCR test: a provider doesn't repeat a call ID on demand, so the history is built by hand.
    """
    first = ToolCallPart('send', {}, tool_call_id='same')
    second = ToolCallPart('send', {'again': True}, tool_call_id='same')
    other = ToolCallPart('push', {}, tool_call_id='same')
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('send twice')]),
        ModelResponse(parts=[other, first, second]),
        ModelRequest(parts=[ToolReturnPart('send', 'sent', tool_call_id='same')], state='interrupted'),
    ]
    assert stopped_tool_calls(messages, response_ran=False) == [other, second]


def test_the_unknown_outcome_notice_makes_tool_names_inert() -> None:
    """The model names the tools, so a control sequence in a name never reaches the terminal raw.

    Not a VCR test: no recorded model names a tool with a terminal control sequence, so the name is hand-built.
    """
    notice = unknown_outcome_notice(['send', 'x\x1b]52;c;cGF4\x07'])
    assert notice == (
        'Outcome unknown, not run again: send, x\\x1b]52;c;cGF4\\x07. Check their effects before continuing.'
    )


DepsT = TypeVar('DepsT')

LIMIT = 10_000
"""The provider's per-string limit, scaled down from OpenAI's 1,048,576 so the tests stay cheap."""


@dataclass
class _SmallClamp(ClampOversizedParts[DepsT]):
    max_part_chars: int | None = LIMIT


@pytest.fixture
def small_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai_pax.runtime.session.ClampOversizedParts', _SmallClamp)


def test_clamps_at_openai_limit() -> None:
    """Not a VCR test: it pins the configured 1 MiB limit, and no request is sent."""
    assert ClampOversizedParts[None]().max_part_chars == 1_048_576


async def _openai_codex(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    """Reject an overlong arguments string the way the OpenAI Responses API does."""
    for index, message in enumerate(messages):
        for part in message.parts:
            if isinstance(part, ToolCallPart) and len(arguments := part.args_as_json_str()) > LIMIT:
                raise ModelHTTPError(
                    400,
                    'gpt-6.3-astra',
                    {
                        'message': f"Invalid 'input[{index}].arguments': string too long. Expected a string with "
                        f'maximum length {LIMIT}, but got a string with length {len(arguments)} instead.',
                        'type': 'invalid_request_error',
                        'param': f'input[{index}].arguments',
                        'code': 'string_above_max_length',
                    },
                )
    yield 'continuing'


def _history(*, interrupted: bool) -> list[ModelMessage]:
    call = RunCodeCallPart('run_code', {'code': 'x' * 15_000}, tool_call_id='call_1')
    prompt = ModelRequest(parts=[UserPromptPart('run it')])
    if interrupted:
        # The stream died mid-call: the partial response is kept, its arguments a cut-off JSON string.
        partial = RunCodeCallPart('run_code', '{"code": "' + 'x' * 15_000, tool_call_id='call_1')
        return [prompt, ModelResponse(parts=[partial], state='interrupted')]
    return [
        prompt,
        ModelResponse(parts=[call]),
        ModelRequest(parts=[ToolReturnPart('run_code', 'done', tool_call_id='call_1')]),
        ModelResponse(parts=[TextPart('ran it')]),
    ]


async def test_oversized_tool_call_arguments_are_rejected_without_the_clamp() -> None:
    """Not a VCR test: `_openai_codex` replays OpenAI's 400 body, the failure the session's clamp prevents."""
    agent = Agent(FunctionModel(stream_function=_openai_codex))
    with pytest.raises(ModelHTTPError, match='string_above_max_length'):
        async with agent.run_stream('continue', message_history=_history(interrupted=False)):
            pass


@pytest.mark.usefixtures('small_limit')
@pytest.mark.parametrize('interrupted', [False, True])
async def test_continue_after_oversized_tool_call_arguments(interrupted: bool) -> None:
    """Not a VCR test: an oversized call would make an unwieldy cassette; `_openai_codex` replays OpenAI's 400 body."""
    seen: list[int] = []

    class AgentHook(AbstractCapability[None]):
        """Stands in for the agent's own hooks, such as compaction's, which must see the clamped history."""

        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            seen.extend(
                len(part.args_as_json_str())
                for message in request_context.messages
                for part in message.parts
                if isinstance(part, ToolCallPart)
            )
            return request_context

    agent = Agent(FunctionModel(stream_function=_openai_codex), deps_type=type(None), capabilities=[AgentHook()])
    session = Session(agent, deps=None, message_history=_history(interrupted=interrupted))

    result = await session.prompt('continue')

    assert result.output == 'continuing'
    assert seen and max(seen) <= LIMIT
    calls = [part for message in session.messages for part in message.parts if isinstance(part, ToolCallPart)]
    assert calls and all(isinstance(call, RunCodeCallPart) and len(call.args_as_json_str()) <= LIMIT for call in calls)


@pytest.mark.usefixtures('small_limit')
async def test_compact_after_oversized_tool_call_arguments() -> None:
    """Not a VCR test: it pins the history `/compact` hands the provider's compaction, which no cassette records."""
    sent: list[int] = []

    class NativeCompacting(TestModel):
        def __init__(self) -> None:
            super().__init__(profile=ModelProfile(supports_compaction_on_demand=True))

        async def compact_messages(
            self, request_context: ModelRequestContext, *, instructions: str | None = None
        ) -> ModelResponse:
            sent.extend(
                len(part.args_as_json_str())
                for message in request_context.messages
                for part in message.parts
                if isinstance(part, ToolCallPart)
            )
            return ModelResponse(parts=[CompactionPart(content='gist', provider_name='test')])

    session = Session(Agent(NativeCompacting()), deps=None, message_history=_history(interrupted=False))

    await session.compact_history(capabilities=[NativeCompaction()])

    assert sent and max(sent) <= LIMIT


async def test_compact_beside_a_sole_group_adds_no_clamp(tmp_path: Path) -> None:
    """Not a VCR test: it pins the capabilities `/compact` hands core, and no request is sent.

    Beside a sole group, an append makes core flatten it (#16708), so compaction there runs without the clamp,
    as a turn does.
    """

    class SandboxGroup(CombinedCapability[None]):
        def get_workspace(self, ctx: RunContext[None], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            return LocalWorkspaceBackend(tmp_path)

    agent = Agent(TestModel(), deps_type=type(None))
    group = SandboxGroup([AbstractCapability[None]()])
    session = Session(
        agent, deps=None, workspace=tmp_path, plugins=[group], message_history=_history(interrupted=False)
    )
    with patch.object(agent, 'compact_history', wraps=agent.compact_history) as compact, pytest.warns(UserWarning):
        await session.compact_history()

    assert compact.call_args is not None
    assert compact.call_args.kwargs['capabilities'] == [group]

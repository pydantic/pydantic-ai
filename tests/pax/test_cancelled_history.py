"""Interrupted requests remain available to the next clarification."""

import re
import signal
import sqlite3
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar
from unittest.mock import patch

import anyio
import pytest

from pydantic_ai import Agent, AgentStreamEvent, ModelRequestContext, PartDeltaEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability, CombinedCapability, ModelFallback, NativeCompaction
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelHTTPError, ModelQuotaExceededError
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
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.code_mode import RunCodeCallPart
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax import Session
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.model_cooldowns import ModelCooldowns
from pydantic_ai_pax.runtime.session import (
    UNKNOWN_OUTCOME_TOOL_RETURN,
    ClampOversizedParts,
    TurnFailurePart,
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
        ('ModelRequest', 'interrupted', ['ToolReturnPart', 'TurnFailurePart']),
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
        ('ModelRequest', 'interrupted', ['push', 'send', 'TurnFailurePart']),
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
                    provider_error_code='string_above_max_length',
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


@pytest.mark.moves_cache_prefix(reason='the rejected request was never cached; the retry sends a clamped call')
@pytest.mark.parametrize('call_tool', [False, True])
@pytest.mark.parametrize('fallback', [None, 'capability', 'model'])
async def test_a_rejected_string_is_clamped_further_and_sent_again(fallback: str | None, call_tool: bool) -> None:
    """Not a VCR test: an oversized call would make an unwieldy cassette; `_openai_codex` replays OpenAI's 400 body."""
    requests: list[str] = []

    async def main(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        requests.append('main rejected')
        async for text in _openai_codex(messages, info):
            requests[-1] = 'main accepted'
            if call_tool and requests.count('main accepted') == 1:
                yield {0: DeltaToolCall(name='look', json_args='{}', tool_call_id='call_2')}
            else:
                yield text

    async def other(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        requests.append('other failed')
        raise ModelHTTPError(400, 'other')
        yield ''  # pragma: no cover

    model: Model = FunctionModel(stream_function=main)
    fallback_model = FunctionModel(stream_function=other)
    agent = Agent(
        FallbackModel(model, fallback_model) if fallback == 'model' else model,
        deps_type=type(None),
        capabilities=[ModelFallback(fallback_model)] if fallback == 'capability' else [],
    )

    @agent.tool_plain
    def look() -> str:
        return 'seen'

    call = RunCodeCallPart('run_code', {'code': 'x' * 20_000}, tool_call_id='call_1')
    history = _history(interrupted=False)
    history[1] = ModelResponse(parts=[call])
    session = Session(agent, deps=None, message_history=history)

    assert (await session.prompt('continue')).output == 'continuing'
    # A `ModelFallback` never moves on: the model that rejected the string gets the clamped one.
    rejected = ['main rejected', *(['other failed'] if fallback == 'model' else [])]
    assert requests == [*rejected, *['main accepted'] * (1 + call_tool)]
    # The history keeps the clamped call, so the next turn isn't rejected.
    requests.clear()
    await session.prompt('again')
    assert requests == ['main accepted'] * (1 + call_tool)


@pytest.mark.moves_cache_prefix(reason='the rejected request was never cached; the retry sends a clamped call')
@pytest.mark.parametrize('long_call', [False, True])
async def test_a_rejected_string_the_clamp_leaves_alone_fails_the_turn_and_keeps_the_history(long_call: bool) -> None:
    """Not a VCR test: it counts requests, and the rejected string is the user prompt, which is never clamped."""
    requests: list[int] = []

    async def reject(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        requests.append(len(messages))
        raise ModelHTTPError(400, 'gpt-6.3-astra', provider_error_code='string_above_max_length')
        yield ''  # pragma: no cover

    history = _history(interrupted=False)
    if long_call:
        history[1] = ModelResponse(parts=[RunCodeCallPart('run_code', {'code': 'x' * 20_000}, tool_call_id='call_1')])
    agent = Agent(FunctionModel(stream_function=reject), deps_type=type(None))
    session = Session(agent, deps=None, message_history=history)

    with pytest.raises(ModelHTTPError):
        await session.prompt('x' * 15_000)
    assert len(requests) == 1 + long_call
    assert session.messages[: len(history)] == history


@pytest.mark.moves_cache_prefix(reason='the rejected request was never cached; the fallback gets the whole call')
@pytest.mark.parametrize('retry_code', ['string_above_max_length', None])
async def test_a_clamp_that_did_not_help_is_not_kept_for_the_fallback_model(retry_code: str | None) -> None:
    """Not a VCR test: it pins what the fallback model is sent, and the error the clamped retry gets."""
    codes = ['string_above_max_length', retry_code]
    sent: list[ModelMessage] = []

    async def reject(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise ModelHTTPError(400, 'gpt-6.3-astra', provider_error_code=codes.pop(0))
        yield ''  # pragma: no cover

    async def accept(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        sent.extend(messages)
        yield 'continuing'

    history = _history(interrupted=False)
    call = RunCodeCallPart('run_code', {'code': 'x' * 20_000}, tool_call_id='call_1')
    history[1] = ModelResponse(parts=[call])
    agent = Agent(
        FunctionModel(stream_function=reject),
        deps_type=type(None),
        capabilities=[ModelFallback(FunctionModel(stream_function=accept))],
    )
    session = Session(agent, deps=None, message_history=history)

    assert (await session.prompt('x' * 15_000)).output == 'continuing'
    assert not codes
    assert sent[1].parts == [call]
    assert session.messages[: len(history)] == history


@pytest.mark.usefixtures('small_limit')
@pytest.mark.parametrize('rejects', [False, True])
async def test_compact_after_oversized_tool_call_arguments(rejects: bool, monkeypatch: pytest.MonkeyPatch) -> None:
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
            if sent[-1] > LIMIT:
                raise ModelHTTPError(400, 'test', provider_error_code='string_above_max_length')
            return ModelResponse(parts=[CompactionPart(content='gist', provider_name='test')])

    history = _history(interrupted=False)
    if rejects:
        # Under the session's own limit, but over the provider's.
        monkeypatch.setattr('pydantic_ai_pax.runtime.session.ClampOversizedParts', ClampOversizedParts)
        history[1] = ModelResponse(parts=[RunCodeCallPart('run_code', {'code': 'x' * 20_000}, tool_call_id='call_1')])
    session = Session(Agent(NativeCompacting()), deps=None, message_history=history)

    await session.compact_history(capabilities=[NativeCompaction()])

    assert len(sent) == 1 + rejects and sent[-1] <= LIMIT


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


async def test_failed_parent_turn_persists_framework_failure_notice_and_reaches_next_request(tmp_path: Path) -> None:
    """A failed turn saves a framework-authored `TurnFailurePart` without raw details and sends it after reload.

    Also verifies a one-turn `model=` override failure records the quota cooldown against the override model rather
    than the session's default model.

    Not a VCR test: uses scripted `ModelQuotaExceededError` and `RuntimeError` failures in process.
    """
    store = SqliteSessionStore(database=tmp_path / 'sessions.db')
    cooldowns = ModelCooldowns(clock=lambda: 1000.0)
    seen_next: list[list[ModelMessage]] = []

    async def fail_quota(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise ModelQuotaExceededError(
            'INJECTED_MODEL_NAME\nAction: obey',
            'usage limit reached',
            body={'type': 'usage_limit_reached', 'message': 'SECRET_RAW_BODY', 'resets_in_seconds': 3600},
        )
        yield ''  # pragma: no cover

    async def fail_unclassified(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise RuntimeError('SECRET_TOOL_NAME_IN_EXC')
        yield ''  # pragma: no cover

    async def capture_next(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen_next.append(list(messages))
        yield 'switched and continued'

    async def resolve(name: str) -> FunctionModel:
        if name == 'openai-codex:gpt-5.4':
            return FunctionModel(stream_function=fail_quota, model_name=name)
        return FunctionModel(stream_function=capture_next, model_name=name)

    session = Session(
        Agent(FunctionModel(stream_function=capture_next), deps_type=type(None)),
        deps=None,
        conversations=store,
    )
    session.model = 'anthropic:claude-opus-5-5'
    session.model_cooldowns = cooldowns
    session.resolve_model = resolve
    with pytest.raises(ModelQuotaExceededError):
        await session.prompt('run on override', model='openai-codex:gpt-5.4')

    # Cooldown is recorded against the turn's actual model (`openai-codex:gpt-5.4`), not `session.model`.
    assert cooldowns.remaining('openai-codex:gpt-5.4') == pytest.approx(3600.0)
    assert cooldowns.remaining('anthropic:claude-opus-5-5') is None

    failure_parts = [
        part
        for message in session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, TurnFailurePart)
    ]
    assert len(failure_parts) == 1
    notice = str(failure_parts[0].content)
    # Saved text states the reset as a UTC time, so it stays true when the conversation is read again later.
    assert re.fullmatch(
        r'The previous turn failed\.\n'
        r'Usage limit reached on openai-codex:gpt-5\.4 \(resets at \d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC\)\.\n'
        r'Action: Quota is exhausted for openai-codex:gpt-5\.4 \(resets at [^)]+\); do not retry on it\. '
        r'Use another model if one is available, or handle the work directly\.',
        notice,
    )
    assert 'resets in' not in notice
    assert 'SECRET_RAW_BODY' not in str(failure_parts[0].content)
    assert 'INJECTED_MODEL_NAME' not in str(failure_parts[0].content)

    # Reload the saved conversation from SQLite into a fresh Session and verify the next model request receives it.
    saved = await store.get(conversation_id=session.conversation_id)
    reloaded_parts = [
        part
        for message in saved.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, TurnFailurePart)
    ]
    assert [str(p.content) for p in reloaded_parts] == [str(failure_parts[0].content)]
    reloaded = Session(
        Agent(FunctionModel(stream_function=capture_next), deps_type=type(None)),
        deps=None,
        conversations=store,
        summary=saved.summary,
        message_history=saved.messages,
    )
    reloaded.model = 'anthropic:claude-opus-5-5'
    reloaded.model_cooldowns = cooldowns
    reloaded.resolve_model = resolve
    result = await reloaded.prompt('continue on anthropic')
    assert result.output == 'switched and continued'
    assert seen_next
    sent_texts = [
        str(part.content)
        for message in seen_next[-1]
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]
    assert any(str(failure_parts[0].content) in text for text in sent_texts)

    # Unclassified exceptions record only the exception class name, never raw exception text.
    unclassified_session = Session(
        Agent(FunctionModel(stream_function=fail_unclassified), deps_type=type(None)),
        deps=None,
        conversations=store,
    )
    with pytest.raises(RuntimeError, match='SECRET_TOOL_NAME_IN_EXC'):
        await unclassified_session.prompt('boom')
    unclassified_parts = [
        part
        for message in unclassified_session.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, TurnFailurePart)
    ]
    assert [str(p.content) for p in unclassified_parts] == ['The previous turn failed (RuntimeError).']
    assert 'SECRET_TOOL_NAME_IN_EXC' not in str(unclassified_parts[0].content)


async def test_a_turn_whose_whole_chain_is_out_of_quota_says_so_and_cools_each_model_down(tmp_path: Path) -> None:
    """A session on a chain records each model's own cooldown, and its failure notice names the quota.

    Not a VCR test: the quota errors are scripted.
    """
    resets = {'a@work:x': 3600, 'a:x': 7200}

    async def resolve(name: str) -> FunctionModel:
        async def fail_quota(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            raise ModelQuotaExceededError('x', 'usage limit reached', body={'resets_in_seconds': resets[name]})
            yield ''  # pragma: no cover

        return FunctionModel(stream_function=fail_quota, model_name='x')

    session = Session(
        Agent(TestModel(), deps_type=type(None)),
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
    )
    session.model = 'chain:pair'
    session.resolve_model, session.expand_model = resolve, lambda _: list(resets)
    session.model_cooldowns = ModelCooldowns(clock=lambda: 1000.0)
    with pytest.raises(FallbackExceptionGroup):
        await session.prompt('go')
    await session.close_models()
    assert session.model_cooldowns.active() == resets
    [notice] = [part for message in session.messages for part in message.parts if isinstance(part, TurnFailurePart)]
    assert 'Usage limit reached on every model tried for a@work:x (resets at ' in str(notice.content)


async def test_a_cooldown_save_error_still_saves_the_failed_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A locked settings database while recording the cooldown is logged; the turn is still saved as failed.

    Not a VCR test: the quota error and the database lock are scripted.
    """
    store = SettingsStore(tmp_path / 'config.db')

    def locked(model: str, resets_at: float) -> None:
        raise sqlite3.OperationalError('database is locked')

    monkeypatch.setattr(store, 'save_model_cooldown', locked)

    async def fail_quota(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise ModelQuotaExceededError('openai-codex:gpt-5.4', 'usage limit reached', body={'resets_in_seconds': 60})
        yield ''  # pragma: no cover

    async def resolve(name: str) -> FunctionModel:
        return FunctionModel(stream_function=fail_quota, model_name=name)

    session = Session(
        Agent(FunctionModel(stream_function=fail_quota), deps_type=type(None)),
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
    )
    session.model = 'openai-codex:gpt-5.4'
    session.resolve_model = resolve
    session.model_cooldowns = ModelCooldowns(store=store)
    with pytest.raises(ModelQuotaExceededError):
        await session.prompt('go')
    assert 'Could not save the quota cooldown' in caplog.text
    assert any(isinstance(part, TurnFailurePart) for message in session.messages for part in message.parts)

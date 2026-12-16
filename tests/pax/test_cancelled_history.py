"""Interrupted requests remain available to the next clarification."""

import signal
from collections.abc import AsyncIterator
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
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef
from pydantic_ai_harness.code_mode import RunCodeCallPart
from pydantic_ai_pax import Session
from pydantic_ai_pax.runtime.session import ClampOversizedParts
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
        response = session.messages[-1]
        assert isinstance(response, ModelResponse)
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


@pytest.mark.parametrize('system', ['openai', 'openai-codex'])
async def test_rejects_new_oversized_openai_tool_call_before_execution(system: str) -> None:
    """Not a VCR test: exact boundary-sized calls are impractical to record and no request is sent."""
    oversized = 3_489_079
    limit = 1_048_576

    def arguments(size: int) -> str:
        return '{"code":"' + 'x' * (size - 11) + '"}'

    requests: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        requests.append(messages)
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart('run_code', arguments(oversized), tool_call_id='call_oversized')])
        if returns[-1].outcome == 'retried':
            return ModelResponse(parts=[ToolCallPart('run_code', arguments(limit), tool_call_id='call_limit')])
        return ModelResponse(parts=[TextPart('done')])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        for index, part in enumerate(respond(messages, info).parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {
                    index: DeltaToolCall(
                        name=part.tool_name,
                        json_args=part.args_as_json_str(),
                        tool_call_id=part.tool_call_id,
                    )
                }

    class OpenAIFunctionModel(FunctionModel):
        @property
        def system(self) -> str:
            return system

    agent = Agent(OpenAIFunctionModel(respond, stream_function=stream))
    executed: list[int] = []

    @agent.tool_plain
    def run_code(code: str) -> str:
        executed.append(len(code) + 11)
        return 'ran'

    result = await Session(agent, deps=None).prompt('run it')

    assert result.output == 'done'
    assert executed == [limit]
    retry = next(
        part
        for message in requests[1]
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
    )
    assert retry.tool_call_id == 'call_oversized'
    assert retry.content == 'Tool arguments exceed the 1,048,576-character OpenAI limit. Retry with smaller chunks.'
    assert (
        max(
            len(part.args_as_json_str())
            for messages in requests[1:]
            for message in messages
            for part in message.parts
            if isinstance(part, ToolCallPart)
        )
        <= limit
    )


class _FallbackTestModel(TestModel):
    def __init__(self, system: str, *, fail: bool = False) -> None:
        super().__init__()
        self._system = system
        self._fail = fail
        self._argument_sizes = iter((LIMIT + 1, LIMIT))

    def _request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        if self._fail:
            raise ModelHTTPError(429, self.model_name, {'message': 'rate limited'})
        return super()._request(messages, model_settings, model_request_parameters)

    def gen_tool_args(self, tool_def: ToolDefinition) -> dict[str, str]:
        del tool_def
        size = next(self._argument_sizes)
        return {'code': 'x' * (size - 11)}


@pytest.mark.usefixtures('small_limit')
@pytest.mark.parametrize(
    ('systems', 'expected_size'),
    [
        pytest.param(('anthropic', 'openai-codex'), LIMIT, id='fallback-to-codex'),
        pytest.param(('openai', 'anthropic'), LIMIT + 1, id='fallback-from-openai'),
    ],
)
async def test_selection_fallback_uses_the_serving_system(systems: tuple[str, str], expected_size: int) -> None:
    """Not a VCR test: it exercises Pax's in-process selection and the synthetic limit stays cheap."""
    names = tuple(f'{system}:test' for system in systems)
    models = {
        names[0]: _FallbackTestModel(systems[0], fail=True),
        names[1]: _FallbackTestModel(systems[1]),
    }
    agent = Agent(TestModel())
    session = Session(agent, deps=None)
    session.model = 'chain:test'
    session.expand_model = lambda _name: names
    session.resolve_model = models.__getitem__
    executed: list[int] = []

    @agent.tool_plain
    def run_code(code: str) -> str:
        executed.append(len(code) + 11)
        return 'ran'

    result = await session.prompt('run it')

    assert result.output == '{"run_code":"ran"}'
    assert executed == [expected_size]
    responses = [message for message in session.messages if isinstance(message, ModelResponse)]
    assert responses and {response.provider_name for response in responses} == {systems[1]}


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

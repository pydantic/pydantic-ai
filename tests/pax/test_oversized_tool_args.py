"""A tool call whose arguments exceed the provider's per-string limit must not wedge the session."""

import io
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from typing import TypeVar

import pytest
from pydantic import JsonValue
from rich.console import Console

from pydantic_ai import Agent, ModelRequestContext, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.code_mode import RunCodeCallPart
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.sub_agents import SubAgents
from pydantic_ai_pax import Session
from pydantic_ai_pax.builtin_plugins.coder import CoderPlugin
from pydantic_ai_pax.plugins import PluginHost
from pydantic_ai_pax.runtime.session import ClampOversizedParts

DepsT = TypeVar('DepsT')

LIMIT = 10_000
"""The provider's per-string limit, scaled down from OpenAI's 1,048,576 so the tests stay cheap."""


@dataclass
class _SmallClamp(ClampOversizedParts[DepsT]):
    max_part_chars: int | None = LIMIT


@pytest.fixture(autouse=True)
def small_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai_pax.runtime.session.ClampOversizedParts', _SmallClamp)


def test_clamps_at_openai_limit() -> None:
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


@pytest.mark.parametrize('interrupted', [False, True])
async def test_continue_after_oversized_tool_call_arguments(interrupted: bool) -> None:
    """Not a VCR test: an oversized call would make an unwieldy cassette; `_openai_codex` replays OpenAI's 400 body."""
    session = Session(
        Agent(FunctionModel(stream_function=_openai_codex)),
        deps=None,
        message_history=_history(interrupted=interrupted),
    )

    result = await session.prompt('continue')

    assert result.output == 'continuing'
    calls = [part for message in session.messages for part in message.parts if isinstance(part, ToolCallPart)]
    assert calls and all(isinstance(call, RunCodeCallPart) and len(call.args_as_json_str()) <= LIMIT for call in calls)


async def test_clamping_keeps_what_earlier_hooks_did_to_the_request() -> None:
    """Not a VCR test: what is pinned is how many messages reach the model, not a wire exchange."""

    class LatestOnly(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            return replace(request_context, messages=request_context.messages[-1:])

    sent: list[int] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        sent.append(len(messages))
        yield 'ok'

    agent = Agent(FunctionModel(stream_function=model), deps_type=type(None), capabilities=[LatestOnly()])
    session = Session(agent, deps=None, message_history=_history(interrupted=False))

    await session.prompt('continue')

    assert sent == [1]


@pytest.mark.parametrize('cache_notices', [True, False])
def test_delegates_clamp_oversized_parts(cache_notices: bool) -> None:
    """Not a VCR test: it pins the capabilities delegates share, and no request is sent."""
    settings: dict[str, JsonValue] = {
        'repo_context': False,
        'skill_folders': [],
        'sub_agents': True,
        'cache_notices': cache_notices,
    }
    host = PluginHost[None](name='coder', console=Console(file=io.StringIO()), settings=settings)
    capabilities = [cap for cap in CoderPlugin[None].from_host(host).get_capabilities() if not callable(cap)]
    (coder,) = [cap for cap in capabilities if isinstance(cap, Coder)]
    (delegation,) = [cap for cap in coder.capabilities if isinstance(cap, SubAgents)]
    assert any(isinstance(cap, ClampOversizedParts) for cap in delegation.shared_capabilities)

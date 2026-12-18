"""Tests for `OutputCutoffRecovery`, driven through `Agent(..., capabilities=[OutputCutoffRecovery(...)])`."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from pydantic import BaseModel

from pydantic_ai import Agent
from pydantic_ai.exceptions import IncompleteToolCall, OutputTokenLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness import DEFAULT_OUTPUT_CUTOFF_FALLBACK, OutputCutoffRecovery

ModelFunc = Callable[[list[ModelMessage], AgentInfo], ModelResponse]


def thinking_cutoff(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ThinkingPart('hmm')], finish_reason='length')


def blank_cutoff(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('')], finish_reason='length')


def truncated_call(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(
        parts=[ToolCallPart('look_up', args='{"topic": "abc', tool_call_id='c1')], finish_reason='length'
    )


def text_cutoff(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('cut')], finish_reason='length')


def build_agent(
    model: ModelFunc, *, retries: int = 1, fallback_text: str | None = DEFAULT_OUTPUT_CUTOFF_FALLBACK
) -> Agent[None, str]:
    return Agent(
        FunctionModel(model), capabilities=[OutputCutoffRecovery(retries=retries, fallback_text=fallback_text)]
    )


async def test_a_thinking_only_cutoff_raises_without_the_capability() -> None:
    agent: Agent[None, str] = Agent(FunctionModel(thinking_cutoff))

    with pytest.raises(OutputTokenLimitExceeded, match='token limit'):
        await agent.run('go')


async def test_a_thinking_only_cutoff_is_answered_with_the_fallback() -> None:
    result = await build_agent(thinking_cutoff, retries=0).run('go')

    assert result.output == DEFAULT_OUTPUT_CUTOFF_FALLBACK
    # The replacement keeps the cutoff's finish reason, so a reader of the saved messages sees the stop.
    last_message = result.new_messages()[-1]
    assert isinstance(last_message, ModelResponse)
    assert last_message.finish_reason == 'length'


async def test_a_blank_cutoff_is_answered_with_the_fallback() -> None:
    result = await build_agent(blank_cutoff, retries=0).run('go')

    assert result.output == DEFAULT_OUTPUT_CUTOFF_FALLBACK


async def test_a_truncated_tool_call_is_answered_without_running_the_tool() -> None:
    agent = build_agent(truncated_call, retries=0)
    ran: list[str] = []

    @agent.tool_plain
    def look_up(topic: str) -> str:
        ran.append(topic)
        return 'nothing'

    result = await agent.run('go')

    assert result.output == DEFAULT_OUTPUT_CUTOFF_FALLBACK
    assert ran == []


async def test_a_truncated_tool_call_raises_without_the_capability() -> None:
    agent: Agent[None, str] = Agent(FunctionModel(truncated_call))

    @agent.tool_plain
    def look_up(topic: str) -> str:
        return 'nothing'

    # Core retries the invalid arguments once, then raises the cutoff's own error.
    with pytest.raises(IncompleteToolCall, match='incomplete arguments'):
        await agent.run('go')


async def test_the_retry_gets_more_room_and_no_function_tools() -> None:
    settings_seen: list[ModelSettings | None] = []

    def cut_off_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        settings_seen.append(info.model_settings)
        if len(settings_seen) == 1:
            return ModelResponse(parts=[ThinkingPart('hmm')], finish_reason='length')
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(cut_off_once),
        model_settings=ModelSettings(max_tokens=100),
        capabilities=[OutputCutoffRecovery(retries=1)],
    )

    result = await agent.run('go')

    assert result.output == 'done'
    assert len(settings_seen) == 2
    assert settings_seen[0] is not None and settings_seen[0].get('max_tokens') == 100
    retry_settings = settings_seen[1]
    assert retry_settings is not None
    assert retry_settings.get('max_tokens') == 200
    assert retry_settings.get('tool_choice') == 'none'


async def test_the_error_propagates_without_a_fallback() -> None:
    with pytest.raises(OutputTokenLimitExceeded, match='token limit'):
        await build_agent(thinking_cutoff, retries=0, fallback_text=None).run('go')


async def test_usable_text_cut_off_is_the_runs_output() -> None:
    result = await build_agent(text_cutoff, retries=0).run('go')

    assert result.output == 'cut'
    last_message = result.new_messages()[-1]
    assert isinstance(last_message, ModelResponse)
    assert last_message.finish_reason == 'length'


async def test_an_uncut_response_is_left_alone() -> None:
    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('ok')])

    result = await build_agent(answer).run('go')

    assert result.output == 'ok'


class _Report(BaseModel):
    summary: str


async def test_the_fallback_does_not_apply_to_tool_output() -> None:
    agent: Agent[None, _Report] = Agent(
        FunctionModel(thinking_cutoff), output_type=_Report, capabilities=[OutputCutoffRecovery(retries=0)]
    )

    # Tool output allows no text answer, so the cutoff still raises instead of answering invalid output.
    with pytest.raises(OutputTokenLimitExceeded, match='token limit'):
        await agent.run('go')

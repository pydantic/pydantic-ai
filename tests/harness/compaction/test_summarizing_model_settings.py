"""`SummarizingCompaction` inherits run-level model settings when sharing the run's model."""

from __future__ import annotations

from typing import Any

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness.compaction import SummarizingCompaction


def _history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('Turn 1: investigate the storage opt-out flag.')]),
        ModelResponse(parts=[TextPart('Investigating the storage opt-out flag now.')]),
        ModelRequest(parts=[UserPromptPart('Turn 2: summarize everything so far.')]),
        ModelResponse(parts=[TextPart('Ready to summarize.')]),
    ]


async def test_summarizing_compaction_inherits_run_model_settings_when_sharing_model() -> None:
    seen_settings: list[ModelSettings | None] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_settings.append(info.model_settings)
        return ModelResponse(parts=[TextPart('Concise summary.')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[SummarizingCompaction(max_tokens=1, keep_messages=1)],
    )
    run_settings: dict[str, Any] = {'openai_store': False, 'temperature': 0.3}
    await agent.run('next question', message_history=_history(), model_settings=run_settings)  # type: ignore[arg-type]

    # First call is the summary request, second call is the main agent request.
    assert len(seen_settings) == 2
    assert seen_settings[0] is not None
    assert seen_settings[0].get('openai_store') is False
    assert seen_settings[0].get('temperature') == 0.3


async def test_summarizing_compaction_explicit_model_settings_override_parent() -> None:
    seen_settings: list[ModelSettings | None] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_settings.append(info.model_settings)
        return ModelResponse(parts=[TextPart('Concise summary.')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            SummarizingCompaction(
                max_tokens=1,
                keep_messages=1,
                model_settings={'temperature': 0.1},
            )
        ],
    )
    run_settings: dict[str, Any] = {'openai_store': False, 'temperature': 0.8}
    await agent.run('next question', message_history=_history(), model_settings=run_settings)  # type: ignore[arg-type]

    assert len(seen_settings) == 2
    assert seen_settings[0] is not None
    assert seen_settings[0].get('openai_store') is False
    assert seen_settings[0].get('temperature') == 0.1


async def test_summarizing_compaction_with_explicit_model_does_not_inherit_parent_settings() -> None:
    summary_settings: list[ModelSettings | None] = []

    def summarizer_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        summary_settings.append(info.model_settings)
        return ModelResponse(parts=[TextPart('Concise summary.')])

    def main_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('Main answer.')])

    agent = Agent(
        FunctionModel(main_fn),
        capabilities=[
            SummarizingCompaction(
                model=FunctionModel(summarizer_fn),
                max_tokens=1,
                keep_messages=1,
            )
        ],
    )
    run_settings: dict[str, Any] = {'openai_store': False}
    await agent.run('next question', message_history=_history(), model_settings=run_settings)  # type: ignore[arg-type]

    assert summary_settings == [None]

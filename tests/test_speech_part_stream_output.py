"""`run_stream()` preserves `SpeechPart` transcripts following `TextPart`, matching `run()`."""

from __future__ import annotations

from collections.abc import AsyncIterator

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    SpeechPart,
    TextPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.result import _output_text  # pyright: ignore[reportPrivateUsage]


def test_output_text_includes_speech_part_following_text() -> None:
    response = ModelResponse(
        parts=[
            TextPart(content='Hello '),
            SpeechPart(speaker='assistant', transcript='world!'),
        ]
    )
    assert response.text == 'Hello world!'
    assert _output_text(response) == 'Hello world!'


async def test_run_stream_keeps_speech_part_transcript_after_text() -> None:
    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'Hello '

    def sync_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                TextPart(content='Hello '),
                SpeechPart(speaker='assistant', transcript='world!'),
            ]
        )

    agent = Agent(FunctionModel(sync_fn, stream_function=stream_fn))
    run_res = await agent.run('hi')
    assert run_res.output == 'Hello world!'

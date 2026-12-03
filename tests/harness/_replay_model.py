"""Shared `ReplayModel` test double for streaming and non-streaming runs with preset `ModelResponse`s."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, ModelResponseStreamEvent, TextPart, ToolCallPart
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings


@dataclass
class _PresetStream(StreamedResponse):
    """Stream one preset `ModelResponse` with exact usage and model/provider identity."""

    response: ModelResponse
    fallback_model_name: str = 'replay'

    def __post_init__(self) -> None:
        self._usage = self.response.usage

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        for index, part in enumerate(self.response.parts):
            if isinstance(part, TextPart):
                for event in self._parts_manager.handle_text_delta(vendor_part_id=index, content=part.content):
                    yield event
            else:
                assert isinstance(part, ToolCallPart)
                maybe = self._parts_manager.handle_tool_call_delta(
                    vendor_part_id=index,
                    tool_name=part.tool_name,
                    args=part.args_as_json_str(),
                    tool_call_id=part.tool_call_id,
                )
                assert maybe is not None
                yield maybe

    @property
    def model_name(self) -> str:
        return self.response.model_name or self.fallback_model_name

    @property
    def provider_name(self) -> str | None:
        return self.response.provider_name

    @property
    def provider_url(self) -> str | None:
        return self.response.provider_url

    @property
    def timestamp(self) -> datetime:
        return self.response.timestamp


class ReplayModel(Model):
    """Model replaying preset `ModelResponse`s for both `request` and `request_stream` paths."""

    def __init__(
        self,
        responses: Sequence[ModelResponse],
        *,
        profile: ModelProfile | None = None,
        model_name: str = 'replay',
        system: str = 'test',
    ) -> None:
        super().__init__(profile=profile)
        self._responses = list(responses)
        self._model_name = model_name
        self._system = system

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def system(self) -> str:
        return self._system

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        return self._responses.pop(0)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        yield _PresetStream(
            model_request_parameters=model_request_parameters,
            response=self._responses.pop(0),
            fallback_model_name=self._model_name,
        )

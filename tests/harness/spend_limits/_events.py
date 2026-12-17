"""Observe `SpendRecordedEvent`s the way an application does: through a `Hooks` listener."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from pydantic_ai.capabilities import Hooks
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import CompletedStreamedResponse, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.spend_limits import SpendRecordedEvent


class EventFunctionModel(FunctionModel):
    """A `FunctionModel` that also serves the streamed request an event listener makes the run use."""

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse, None]:
        response = await self.request(messages, model_settings, model_request_parameters)
        yield CompletedStreamedResponse(response, model_request_parameters=model_request_parameters, replay_events=True)


def spend_recorder(events: list[SpendRecordedEvent]) -> Hooks[object]:
    """A `Hooks` capability that appends each `SpendRecordedEvent` to `events`."""
    hooks = Hooks[object]()

    @hooks.on.event(SpendRecordedEvent)
    async def record(ctx: RunContext[object], event: SpendRecordedEvent) -> None:
        events.append(event)

    return hooks

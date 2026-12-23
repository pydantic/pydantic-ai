"""A model whose response the provider finishes in the background, shared by the durable engines' sleep tests."""

from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from pydantic_ai.messages import ModelMessage, ModelResponse, ModelResponseStreamEvent, TextPart
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RequestUsage

_TIMESTAMP = datetime(2024, 1, 1, tzinfo=UTC)


class BackgroundJobModel(FunctionModel):
    """Leaves its response to the provider, which has it ready after `checks` checks, each `delay` seconds after the last.

    Records how often it was requested live and which jobs were cancelled, so a test can tell a request replayed from a
    checkpoint from a live one, and a job left running from a cancelled one.
    """

    def __init__(self, delay: float, *, checks: int) -> None:
        super().__init__(self._respond, model_name='background')
        self.delay = delay
        self.checks = checks
        self.requests = 0
        self.cancelled: list[str | None] = []

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.requests += 1
        if self.requests > self.checks:
            return ModelResponse(parts=[TextPart('ready')], provider_response_id='job')
        return ModelResponse(parts=[], provider_response_id='job', state='suspended')

    def continuation_delay(self, response: ModelResponse) -> float | None:
        return self.delay

    # Only reached if a regression cancels the job, which these tests check is left running for the woken run.
    async def cancel_suspended_response(self, response: ModelResponse) -> None:  # pragma: no cover
        self.cancelled.append(response.provider_response_id)


@dataclass
class _StreamedBackgroundJobResponse(StreamedResponse):
    """One streamed segment of `StreamedBackgroundJobModel`: its text, state and scripted usage."""

    _text: str = ''
    _segment_state: Literal['suspended', 'complete'] = 'complete'
    _model_name: str = 'background-streamed'
    _provider_name: str = 'background'
    _timestamp: datetime = _TIMESTAMP

    def __post_init__(self) -> None:
        self.provider_response_id = 'job'
        self.state = self._segment_state
        self._usage = RequestUsage(input_tokens=1, output_tokens=1)

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        # An empty delta opens the part (`PartStartEvent`); the content follows (`PartDeltaEvent`).
        for event in self._parts_manager.handle_text_delta(vendor_part_id=0, content=''):
            yield event
        for event in self._parts_manager.handle_text_delta(vendor_part_id=0, content=self._text):
            yield event

    async def close_stream(self) -> None:
        pass

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def provider_url(self) -> str:
        return 'background'

    @property
    def timestamp(self) -> datetime:
        return self._timestamp


class StreamedBackgroundJobModel(Model):
    """Streams a suspended segment, then a complete one; the engine waits `delay` between polls.

    The streamed counterpart of `BackgroundJobModel`, for tests of a suspension that lands mid-stream.
    """

    def __init__(self, delay: float) -> None:
        super().__init__()
        self.provider_name = 'background'
        self.delay = delay
        self._segments: list[tuple[str, Literal['suspended', 'complete']]] = [
            ('part ', 'suspended'),
            ('done', 'complete'),
        ]
        self.cancelled: list[ModelResponse] = []

    @property
    def model_name(self) -> str:
        return 'background-streamed'

    @property
    def system(self) -> str:
        return self.provider_name

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')], provider_response_id='job')  # pragma: no cover

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[object] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        text, state = self._segments.pop(0)
        yield _StreamedBackgroundJobResponse(
            model_request_parameters, _text=text, _segment_state=state, _model_name=self.model_name
        )

    def continuation_delay(self, response: ModelResponse) -> float | None:
        return self.delay

    async def cancel_suspended_response(self, response: ModelResponse) -> None:  # pragma: no cover
        self.cancelled.append(response)

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Generator, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from time import perf_counter
from typing import Any

from opentelemetry.util.types import AttributeValue

from pydantic_ai._genai_prices import best_effort_price
from pydantic_ai._instrumentation import (
    GEN_AI_PROVIDER_NAME_ATTRIBUTE,
    GEN_AI_REQUEST_MODEL_ATTRIBUTE,
    record_uncaught_errors,
    serialize_any,
    server_attributes,
)
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.usage import RequestUsage

from ._audio import pcm_duration_seconds
from .base import SpeechModel
from .result import SpeechAudioChunk, SpeechResult, SpeechStreamEvent, StreamedSpeechResponse
from .settings import SpeechSettings
from .wrapper import WrapperSpeechModel

__all__ = 'InstrumentedSpeechModel', 'instrument_speech_model'

# Follows `transcription/instrumented.py` (`_OPERATIONAL_SETTING_ATTRIBUTES` + `_UNRECORDED_SETTINGS`).
_OPERATIONAL_SETTING_ATTRIBUTES: dict[str, str] = {
    'timeout': 'pydantic_ai.request.timeout',
    'voice': 'pydantic_ai.request.voice',
    'output_format': 'pydantic_ai.request.output_format',
    'sample_rate': 'pydantic_ai.request.sample_rate',
    'speed': 'pydantic_ai.request.speed',
    'language': 'pydantic_ai.request.language',
    'timestamps': 'pydantic_ai.request.timestamps',
}
_CODE_VALUED_SETTINGS = frozenset({'voice', 'output_format', 'language'})
_UNRECORDED_SETTINGS = frozenset({'extra_headers', 'extra_body'})


def _operational_setting_attributes(settings: Mapping[str, object] | None) -> dict[str, AttributeValue]:
    """The operational settings recorded on every speech span, with or without `include_content`."""
    attributes: dict[str, AttributeValue] = {}
    for key, name in _OPERATIONAL_SETTING_ATTRIBUTES.items():
        value = (settings or {}).get(key)
        if isinstance(value, bool | int | float):
            attributes[name] = value
        elif key in _CODE_VALUED_SETTINGS and isinstance(value, str):
            attributes[name] = value
    return attributes


def _recorded_settings(
    settings: Mapping[str, object] | None, instrumentation: InstrumentationSettings
) -> dict[str, object]:
    """The settings recorded as `speech_settings`: none without `include_content`, never `_UNRECORDED_SETTINGS`."""
    if not instrumentation.include_content or not settings:
        return {}
    return {key: value for key, value in settings.items() if key not in _UNRECORDED_SETTINGS}


def instrument_speech_model(model: SpeechModel, instrument: InstrumentationSettings | bool) -> SpeechModel:
    """Instrument a speech model with OpenTelemetry/logfire."""
    if instrument and not isinstance(model, InstrumentedSpeechModel):
        if instrument is True:
            instrument = InstrumentationSettings()
        model = InstrumentedSpeechModel(model, options=instrument)
    return model


@dataclass(init=False)
class InstrumentedSpeechModel(WrapperSpeechModel):
    """Speech model wrapping another model so requests are instrumented with OpenTelemetry."""

    instrumentation_settings: InstrumentationSettings
    """Instrumentation settings for this model."""

    def __init__(
        self,
        wrapped: SpeechModel | str,
        *,
        options: InstrumentationSettings | None = None,
    ) -> None:
        super().__init__(wrapped)
        self.instrumentation_settings = options or InstrumentationSettings()

    async def generate(self, text: str, *, settings: SpeechSettings | None = None) -> SpeechResult:
        """Synthesize speech while recording OpenTelemetry spans and metrics."""
        text, settings = self.prepare_generate(text, settings)
        with self._instrument(text, settings) as finish:
            result = await super().generate(text, settings=settings)
            finish(result)
            return result

    @asynccontextmanager
    async def generate_stream(
        self, text: str, *, settings: SpeechSettings | None = None
    ) -> AsyncGenerator[StreamedSpeechResponse]:
        """Stream speech while keeping an OpenTelemetry span open and recording TTFC/usage metrics."""
        text, settings = self.prepare_generate(text, settings)
        request_start = perf_counter()
        with self._instrument(text, settings) as finish_result:
            async with super().generate_stream(text, settings=settings) as response:
                audio_bytes = 0
                finalized = False

                def finalize_stream() -> None:
                    nonlocal finalized
                    if finalized:
                        return
                    finalized = True
                    duration_seconds = (
                        pcm_duration_seconds(audio_bytes, response.sample_rate)
                        if response.output_format == 'pcm' and response.sample_rate is not None
                        else None
                    )
                    finish_result(
                        _StreamSummary(
                            model_name=response.model_name,
                            provider_name=response.provider_name,
                            provider_url=response.provider_url,
                            provider_response_id=response.provider_response_id,
                            provider_details=response.provider_details,
                            timestamp=response.timestamp,
                            usage=response.usage,
                            output_format=response.output_format,
                            media_type=response.media_type,
                            sample_rate=response.sample_rate,
                            duration_seconds=duration_seconds,
                            audio_bytes=audio_bytes,
                            timestamp_count=len(response.timestamps),
                            time_to_first_chunk=response.time_to_first_chunk(request_start),
                        )
                    )

                async def traced_events() -> AsyncIterator[SpeechStreamEvent]:
                    nonlocal audio_bytes
                    try:
                        async for event in response.stream_events():
                            if isinstance(event, SpeechAudioChunk):
                                audio_bytes += len(event.data)
                            yield event
                    finally:
                        finalize_stream()

                try:
                    yield StreamedSpeechResponse(
                        text=response.text,
                        media_type=response.media_type,
                        output_format=response.output_format,
                        model_name=response.model_name,
                        provider_name=response.provider_name,
                        event_stream=traced_events(),
                        sample_rate=response.sample_rate,
                        provider_url=response.provider_url,
                        provider_response_id=response.provider_response_id,
                        provider_details=response.provider_details,
                        timestamp=response.timestamp,
                        usage=response.usage,
                    )
                finally:
                    finalize_stream()

    @contextmanager
    def _instrument(
        self, text: str, settings: SpeechSettings
    ) -> Generator[Callable[[SpeechResult | _StreamSummary], None]]:
        operation = 'speech_generation'
        span_name = f'{operation} {self.model_name}'

        attributes: dict[str, AttributeValue] = {
            # Not in `opentelemetry-semantic-conventions` 0.66b2 `GenAiOperationNameValues`; mirrors
            # `images/instrumented.py` (`'image_generation'`) and `transcription/instrumented.py` (`'transcription'`).
            'gen_ai.operation.name': operation,
            # `GenAiOutputTypeValues.SPEECH` in `opentelemetry-semantic-conventions` 0.66b2 (matches `realtime/_instrumentation.py`).
            'gen_ai.output.type': 'speech',
            **self.model_attributes(self.wrapped),
            **_operational_setting_attributes(settings),
        }

        include_content = self.instrumentation_settings.include_content
        if include_content:
            attributes['pydantic_ai.speech.input_text'] = text

        settings_to_record = (
            _recorded_settings(settings, self.instrumentation_settings)
            if self.instrumentation_settings.include_model_request_parameters
            else {}
        )
        if settings_to_record:
            attributes['pydantic_ai.speech.settings'] = json.dumps(serialize_any(settings_to_record))

        attributes['logfire.json_schema'] = json.dumps(
            {
                'type': 'object',
                'properties': {
                    **({'pydantic_ai.speech.input_text': {'type': 'string'}} if include_content else {}),
                    **({'pydantic_ai.speech.settings': {'type': 'object'}} if settings_to_record else {}),
                    'pydantic_ai.speech.audio_bytes': {'type': 'integer'},
                    'pydantic_ai.speech.timestamp_count': {'type': 'integer'},
                },
            }
        )

        record_metrics: Callable[[], None] | None = None
        try:
            with (
                self.instrumentation_settings.tracer.start_as_current_span(
                    span_name, attributes=attributes, record_exception=False, set_status_on_exception=False
                ) as span,
                record_uncaught_errors(span, include_content=include_content),
            ):

                def finish(outcome: SpeechResult | _StreamSummary) -> None:
                    summary = _StreamSummary.from_result(outcome) if isinstance(outcome, SpeechResult) else outcome
                    provider_name = str(attributes[GEN_AI_PROVIDER_NAME_ATTRIBUTE])
                    request_model = str(attributes[GEN_AI_REQUEST_MODEL_ATTRIBUTE])
                    response_model = summary.model_name or request_model
                    cost = _speech_cost(summary)
                    nonlocal record_metrics
                    record_metrics = self._metric_recorder(
                        operation, provider_name, request_model, response_model, summary, cost
                    )

                    if not span.is_recording():
                        return  # pragma: lax no cover

                    span.set_attributes(_response_attributes(summary, response_model, cost))

                yield finish
        finally:
            if record_metrics:  # pragma: no branch
                record_metrics()

    def _metric_recorder(
        self,
        operation: str,
        provider_name: str,
        request_model: str,
        response_model: str,
        summary: _StreamSummary,
        cost: Decimal | None,
    ) -> Callable[[], None]:
        def record_metrics() -> None:
            metric_attributes = {
                GEN_AI_PROVIDER_NAME_ATTRIBUTE: provider_name,
                'gen_ai.operation.name': operation,
                GEN_AI_REQUEST_MODEL_ATTRIBUTE: request_model,
                'gen_ai.response.model': response_model,
            }
            if summary.usage.input_tokens:
                self.instrumentation_settings.tokens_histogram.record(
                    summary.usage.input_tokens,
                    {**metric_attributes, 'gen_ai.token.type': 'input'},
                )
            if summary.usage.output_tokens:
                self.instrumentation_settings.tokens_histogram.record(
                    summary.usage.output_tokens,
                    {**metric_attributes, 'gen_ai.token.type': 'output'},
                )
            if cost is not None:
                self.instrumentation_settings.cost_histogram.record(
                    float(cost),
                    metric_attributes,
                )
            if summary.time_to_first_chunk is not None:
                self.instrumentation_settings.time_to_first_chunk_histogram.record(
                    summary.time_to_first_chunk,
                    metric_attributes,
                )

        return record_metrics

    @staticmethod
    def model_attributes(model: SpeechModel) -> dict[str, AttributeValue]:
        """Return OpenTelemetry span attributes identifying the speech model and server."""
        return {
            GEN_AI_PROVIDER_NAME_ATTRIBUTE: model.system,
            GEN_AI_REQUEST_MODEL_ATTRIBUTE: model.model_name,
            **server_attributes(model.base_url),
        }


@dataclass(frozen=True)
class _StreamSummary:
    model_name: str
    provider_name: str
    provider_url: str | None
    provider_response_id: str | None
    provider_details: dict[str, Any] | None
    timestamp: datetime
    usage: RequestUsage
    output_format: str
    media_type: str
    sample_rate: int | None
    duration_seconds: float | None
    audio_bytes: int
    timestamp_count: int
    time_to_first_chunk: float | None = None

    @classmethod
    def from_result(cls, result: SpeechResult) -> _StreamSummary:
        return cls(
            model_name=result.model_name,
            provider_name=result.provider_name,
            provider_url=result.provider_url,
            provider_response_id=result.provider_response_id,
            provider_details=result.provider_details,
            timestamp=result.timestamp,
            usage=result.usage,
            output_format=result.output_format,
            media_type=result.audio.media_type,
            sample_rate=result.sample_rate,
            duration_seconds=result.duration_seconds,
            audio_bytes=len(result.audio.data),
            timestamp_count=len(result.timestamps),
        )


def _speech_cost(summary: _StreamSummary) -> Decimal | None:
    """Prefer gateway-reported `usage.cost`, falling back to `genai-prices`."""
    if summary.usage.cost is not None:
        return summary.usage.cost
    price_calculation = best_effort_price(
        summary.usage,
        model_name=summary.model_name,
        provider_api_url=summary.provider_url,
        provider_name=summary.provider_name,
        genai_request_timestamp=summary.timestamp,
        price_context=summary.provider_details,
    )
    return price_calculation.total_price if price_calculation is not None else None


def _response_attributes(
    summary: _StreamSummary, response_model: str, cost: Decimal | None
) -> dict[str, AttributeValue]:
    attributes: dict[str, AttributeValue] = {
        **summary.usage.opentelemetry_attributes(),
        'gen_ai.response.model': response_model,
        'pydantic_ai.speech.output_format': summary.output_format,
        'pydantic_ai.speech.media_type': summary.media_type,
        'pydantic_ai.speech.audio_bytes': summary.audio_bytes,
        'pydantic_ai.speech.timestamp_count': summary.timestamp_count,
    }
    if summary.usage.input_characters:
        attributes['gen_ai.usage.details.input_characters'] = summary.usage.input_characters
    if summary.sample_rate is not None:
        attributes['pydantic_ai.speech.sample_rate'] = summary.sample_rate
    if summary.duration_seconds is not None:
        attributes['pydantic_ai.speech.duration_seconds'] = summary.duration_seconds
    if summary.time_to_first_chunk is not None:
        attributes['gen_ai.response.time_to_first_chunk'] = summary.time_to_first_chunk
        attributes['gen_ai.client.operation.time_to_first_chunk'] = summary.time_to_first_chunk
    if cost is not None:
        attributes['operation.cost'] = float(cost)
    if summary.provider_response_id is not None:
        attributes['gen_ai.response.id'] = summary.provider_response_id
    return attributes

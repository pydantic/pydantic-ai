from __future__ import annotations

import json
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from typing import cast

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

from .base import TranscriptionInput, TranscriptionModel
from .result import TranscriptionResult
from .settings import TranscriptionSettings
from .wrapper import WrapperTranscriptionModel

__all__ = 'InstrumentedTranscriptionModel', 'instrument_transcription_model'

# Matches the shared operational/unrecorded setting helpers in `_instrumentation.py` (see PR #16774);
# reuse them directly once that PR merges.
_OPERATIONAL_SETTING_ATTRIBUTES: dict[str, str] = {
    'timeout': 'pydantic_ai.request.timeout',
    'languages': 'pydantic_ai.request.languages',
    'timestamps': 'pydantic_ai.request.timestamps',
    'diarize': 'pydantic_ai.request.diarize',
}
_CODE_VALUED_SETTINGS = frozenset({'languages', 'timestamps'})
_UNRECORDED_SETTINGS = frozenset({'extra_headers', 'extra_body', 'extra_query'})


def _operational_setting_attributes(settings: Mapping[str, object] | None) -> dict[str, AttributeValue]:
    """The operational settings recorded on every transcription span, with or without `include_content`."""
    attributes: dict[str, AttributeValue] = {}
    for key, name in _OPERATIONAL_SETTING_ATTRIBUTES.items():
        value = (settings or {}).get(key)
        if isinstance(value, bool | int | float):
            attributes[name] = value
        elif key in _CODE_VALUED_SETTINGS and isinstance(value, str):
            attributes[name] = value
        elif key in _CODE_VALUED_SETTINGS and isinstance(value, list | tuple):
            codes = [item for item in cast(Sequence[object], value) if isinstance(item, str)]
            if len(codes) == len(cast(Sequence[object], value)):
                attributes[name] = codes
    return attributes


def _recorded_settings(
    settings: Mapping[str, object] | None, instrumentation: InstrumentationSettings
) -> dict[str, object]:
    """The settings recorded as `transcription_settings`: none without `include_content`, never `_UNRECORDED_SETTINGS`."""
    if not instrumentation.include_content or not settings:
        return {}
    return {key: value for key, value in settings.items() if key not in _UNRECORDED_SETTINGS}


def instrument_transcription_model(
    model: TranscriptionModel, instrument: InstrumentationSettings | bool
) -> TranscriptionModel:
    """Instrument a transcription model with OpenTelemetry/logfire."""
    if instrument and not isinstance(model, InstrumentedTranscriptionModel):
        if instrument is True:
            instrument = InstrumentationSettings()

        model = InstrumentedTranscriptionModel(model, options=instrument)

    return model


@dataclass(init=False)
class InstrumentedTranscriptionModel(WrapperTranscriptionModel):
    """Transcription model which wraps another model so that requests are instrumented with OpenTelemetry.

    See the [Debugging and Monitoring guide](https://pydantic.dev/docs/ai/integrations/logfire/) for more info.
    """

    instrumentation_settings: InstrumentationSettings
    """Instrumentation settings for this model."""

    def __init__(
        self,
        wrapped: TranscriptionModel | str,
        *,
        options: InstrumentationSettings | None = None,
    ) -> None:
        super().__init__(wrapped)
        self.instrumentation_settings = options or InstrumentationSettings()

    async def transcribe(
        self, audio: TranscriptionInput, *, settings: TranscriptionSettings | None = None
    ) -> TranscriptionResult:
        """Transcribe the given audio while recording OpenTelemetry spans and metrics."""
        settings = self.prepare_transcribe(audio, settings)
        with self._instrument(settings) as finish:
            result = await super().transcribe(audio, settings=settings)
            finish(result)
            return result

    @contextmanager
    def _instrument(self, settings: TranscriptionSettings) -> Generator[Callable[[TranscriptionResult], None]]:
        operation = 'transcription'
        span_name = f'{operation} {self.model_name}'

        attributes: dict[str, AttributeValue] = {
            'gen_ai.operation.name': operation,
            'gen_ai.output.type': 'text',
            **self.model_attributes(self.wrapped),
            **_operational_setting_attributes(settings),
        }

        include_content = self.instrumentation_settings.include_content
        settings_to_record = (
            _recorded_settings(settings, self.instrumentation_settings)
            if self.instrumentation_settings.include_model_request_parameters
            else {}
        )
        if settings_to_record:
            attributes['transcription_settings'] = json.dumps(serialize_any(settings_to_record))

        attributes['logfire.json_schema'] = json.dumps(
            {
                'type': 'object',
                'properties': {
                    **({'transcription_settings': {'type': 'object'}} if settings_to_record else {}),
                    'timestamp_count': {'type': 'integer'},
                    **({'transcript': {'type': 'string'}} if include_content else {}),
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

                def finish(result: TranscriptionResult):
                    provider_name = str(attributes[GEN_AI_PROVIDER_NAME_ATTRIBUTE])
                    request_model = str(attributes[GEN_AI_REQUEST_MODEL_ATTRIBUTE])
                    response_model = result.model_name or request_model
                    cost = result.usage.cost
                    if cost is None:
                        price_calculation = best_effort_price(
                            result.usage,
                            model_name=result.model_name,
                            provider_api_url=result.provider_url,
                            provider_name=result.provider_name,
                            genai_request_timestamp=result.timestamp,
                            price_context=result.provider_details,
                        )
                        cost = price_calculation.total_price if price_calculation is not None else None
                    nonlocal record_metrics
                    record_metrics = self._metric_recorder(
                        operation, provider_name, request_model, response_model, result, cost
                    )

                    if not span.is_recording():
                        return  # pragma: lax no cover

                    response_attributes = self._response_attributes(result, response_model, cost)
                    if include_content:
                        response_attributes['transcript'] = result.text
                    span.set_attributes(response_attributes)

                yield finish
        finally:
            # Exiting `_instrument` normally without calling `finish` is unreachable through `transcribe()`.
            if record_metrics:  # pragma: no branch
                record_metrics()

    def _metric_recorder(
        self,
        operation: str,
        provider_name: str,
        request_model: str,
        response_model: str,
        result: TranscriptionResult,
        cost: Decimal | None,
    ) -> Callable[[], None]:
        def record_metrics() -> None:
            metric_attributes = {
                GEN_AI_PROVIDER_NAME_ATTRIBUTE: provider_name,
                'gen_ai.operation.name': operation,
                GEN_AI_REQUEST_MODEL_ATTRIBUTE: request_model,
                'gen_ai.response.model': response_model,
            }
            if result.usage.input_tokens:
                self.instrumentation_settings.tokens_histogram.record(
                    result.usage.input_tokens,
                    {**metric_attributes, 'gen_ai.token.type': 'input'},
                )
            if result.usage.output_tokens:
                self.instrumentation_settings.tokens_histogram.record(
                    result.usage.output_tokens,
                    {**metric_attributes, 'gen_ai.token.type': 'output'},
                )
            if cost is not None:
                self.instrumentation_settings.cost_histogram.record(
                    float(cost),
                    metric_attributes,
                )

        return record_metrics

    @staticmethod
    def _response_attributes(
        result: TranscriptionResult, response_model: str, cost: Decimal | None
    ) -> dict[str, AttributeValue]:
        attributes: dict[str, AttributeValue] = {
            **result.usage.opentelemetry_attributes(),
            'gen_ai.response.model': response_model,
            'timestamp_count': len(result.timestamps),
        }

        if result.usage.audio_seconds:
            attributes['gen_ai.usage.details.audio_seconds'] = result.usage.audio_seconds

        if cost is not None:
            attributes['operation.cost'] = float(cost)

        if result.provider_response_id is not None:
            attributes['gen_ai.response.id'] = result.provider_response_id

        return attributes

    @staticmethod
    def model_attributes(model: TranscriptionModel) -> dict[str, AttributeValue]:
        """Return OpenTelemetry span attributes identifying the transcription model and server."""
        return {
            GEN_AI_PROVIDER_NAME_ATTRIBUTE: model.system,
            GEN_AI_REQUEST_MODEL_ATTRIBUTE: model.model_name,
            **server_attributes(model.base_url),
        }

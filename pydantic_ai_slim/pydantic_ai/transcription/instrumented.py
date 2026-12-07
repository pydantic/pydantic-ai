from __future__ import annotations

import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal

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

_SHARED_NON_CONTENT_SETTINGS = frozenset({'languages', 'timestamps', 'diarize', 'timeout'})
"""Shared `TranscriptionSettings` keys known to carry no user/transcript content."""

_SHARED_SECRET_SETTINGS = frozenset(
    {
        'extra_headers',
        'extra_body',
        'extra_query',
        'assemblyai_webhook_url',
        'assemblyai_webhook_auth_header_name',
        'assemblyai_webhook_auth_header_value',
    }
)
"""Shared `TranscriptionSettings` keys that may carry credentials or tokens and are always stripped."""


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
        }

        include_content = self.instrumentation_settings.include_content
        profile = self.profile
        recorded_settings = (
            _recorded_settings(
                settings,
                include_content=include_content,
                non_content_keys=_SHARED_NON_CONTENT_SETTINGS | profile.get('non_content_settings', frozenset()),
                secret_keys=_SHARED_SECRET_SETTINGS | profile.get('secret_settings', frozenset()),
            )
            if self.instrumentation_settings.include_model_request_parameters
            else None
        )
        if recorded_settings:
            attributes['transcription_settings'] = json.dumps(serialize_any(recorded_settings))

        attributes['logfire.json_schema'] = json.dumps(
            {
                'type': 'object',
                'properties': {
                    **({'transcription_settings': {'type': 'object'}} if recorded_settings else {}),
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


def _recorded_settings(
    settings: TranscriptionSettings,
    *,
    include_content: bool,
    non_content_keys: frozenset[str],
    secret_keys: frozenset[str],
) -> dict[str, object]:
    """Filter transcription settings for span recording, excluding credentials and (when disabled) content."""
    if include_content:
        return {key: value for key, value in settings.items() if key not in secret_keys}
    # When `include_content=False`, allowlist only known content-free settings so prompts, keyterms,
    # or custom provider vocabulary hints are never leaked.
    return {key: value for key, value in settings.items() if key in non_content_keys and key not in secret_keys}

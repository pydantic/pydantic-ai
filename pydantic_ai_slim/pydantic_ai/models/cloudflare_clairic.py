from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from math import isfinite
from typing import Any, Literal, TypeGuard, assert_never

import httpx2
from pydantic import BaseModel, ConfigDict, GetJsonSchemaHandler, JsonValue, TypeAdapter, ValidationError
from pydantic.config import JsonDict
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import core_schema

from .._json_schema import InlineDefsJsonSchemaTransformer
from .._run_context import RunContext
from .._ssrf import DownloadTooLargeError
from ..exceptions import ModelRequestRejectedError, UnexpectedModelBehavior, UserError
from ..messages import (
    BinaryContent,
    CachePoint,
    DocumentUrl,
    FilePart,
    ImageUrl,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionPart,
    LoadCapabilityCallPart,
    LoadCapabilityReturnPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    NativeToolCallPart,
    NativeToolReturnPart,
    NativeToolSearchCallPart,
    NativeToolSearchReturnPart,
    SpeechPart,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    ToolSearchCallPart,
    ToolSearchReturnPart,
    UserContent,
    UserPromptPart,
)
from ..output import OutputObjectDefinition
from ..profiles import ModelProfile, ModelProfileSpec
from ..profiles.cloudflare import cloudflare_clairic_model_profile
from ..providers import Provider
from ..providers._cloudflare_http import (
    IMAGE_MEDIA_TYPES,
    build_request,
    model_selector,
    send_request,
    validate_extra_body,
)
from ..providers.cloudflare import CloudflareProvider
from ..settings import ModelSettings
from ..usage import RequestUsage
from . import (
    CompletedStreamedResponse,
    Model,
    ModelRequestParameters,
    StreamedResponse,
    _download_item,  # pyright: ignore[reportPrivateUsage]
    _DownloadBudgetExceededError,  # pyright: ignore[reportPrivateUsage]
    _unconverted_speech_part_error,  # pyright: ignore[reportPrivateUsage]
    _unprepared_part_error,  # pyright: ignore[reportPrivateUsage]
    _UnpreparedPart,  # pyright: ignore[reportPrivateUsage]
    _unprojected_instruction_delta_error,  # pyright: ignore[reportPrivateUsage]
    check_allow_model_requests,
)

__all__ = (
    'CloudflareClairicModel',
    'CloudflareClairicModelName',
    'CloudflareClairicModelSettings',
    'ClairicField',
    'ClairicNumberEstimate',
    'ClairicDateEstimate',
    'ClairicForecast',
)

# Cloudflare's limits, the same for Clairic and Clairic Flash, from the `images` and `documents` entries of
# https://developers.cloudflare.com/workers-ai/models/clairic/schema-input.json and the model page
# https://developers.cloudflare.com/workers-ai/models/clairic/: 16 MiB request body.
_MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024

_CLAIRIC_FIELD_KEY = 'x-cloudflare-clairic'
_CLAIRIC_RESULT_KEY = 'x-cloudflare-clairic-result'


def _result_schema(result_type: str) -> Callable[[JsonDict, type[BaseModel]], None]:
    """Mark a result type's JSON schema with how to request it."""

    def extra(schema: JsonDict, model: type[BaseModel]) -> None:
        schema[_CLAIRIC_RESULT_KEY] = result_type
        # A field's description becomes its instructions, and these docstrings document the Python API rather than
        # the task. A subclass keeps its own docstring.
        if model.__module__ == __name__:
            schema.pop('description', None)

    return extra


@dataclass(frozen=True, kw_only=True)
class ClairicField:
    """Native Clairic controls for an `Annotated` output field.

    The Python type determines the native field type. Use `kind='duration'` on a number
    to retain calendar units such as months or years. Describe the task with
    `Field(description=...)`. Estimates require `min` and `max`; forecasts also require
    `horizon` and `interval`. Controls incompatible with the result type fail before HTTP.
    """

    kind: Literal['duration'] | None = None
    """Use duration semantics for a numeric result. Other native kinds follow the Python type."""
    unit: str | None = None
    """Unit label. Durations accept seconds, minutes, hours, days, weeks, months or years."""
    integer: bool | None = None
    """Integer precision for scalar numbers, numeric durations and number lists only."""
    decimals: int | None = None
    """Decimal places, from zero to six, for numbers, durations and number lists."""
    min: int | float | date | None = None
    """Lower estimate or forecast bound; dates are supported for date estimates."""
    max: int | float | date | None = None
    """Upper estimate or forecast bound, of the same type as `min`."""
    step: int | float | Literal['month', 'year'] | None = None
    """Positive grid spacing; date estimates also accept calendar months or years."""
    scale: Literal['linear', 'log'] | None = None
    """Estimate or forecast grid scale."""
    null_threshold: float | None = None
    """Null probability threshold for dates, times, datetimes and durations, greater than zero and at most one."""
    horizon: int | None = None
    """Number of forecast steps, from one to 64."""
    interval: Literal['step', 'minute', 'hour', 'day', 'week', 'month', 'quarter', 'year'] | None = None
    """Forecast step interval."""

    def __get_pydantic_json_schema__(
        self, schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        json_schema = handler(schema)
        if _CLAIRIC_FIELD_KEY in json_schema:
            raise UserError('Use one `ClairicField` marker per field.')
        return {
            **json_schema,
            _CLAIRIC_FIELD_KEY: _clairic_field_adapter.dump_python(self, mode='json', exclude_none=True),
        }


_clairic_field_adapter = TypeAdapter(ClairicField)


class CloudflareClairicModelSettings(ModelSettings, total=False):
    """Request-wide Clairic options, merged with ordinary model settings."""

    cloudflare_clairic_reference_date: date | str
    """ISO date anchoring dates written without a year; a datetime or ISO datetime string uses its date component."""
    cloudflare_clairic_include_quantiles: bool
    """Request 99 percentiles on estimates and each forecast step. Defaults to false."""
    cloudflare_clairic_return_state_text: bool
    """Request the native source text used by spans. Defaults to true in this adapter."""


class ClairicNumberEstimate(BaseModel):
    """Native numeric estimate, also used for each forecast step.

    `value` and `median` are independent provider predictions. Extra native fields are
    retained. Use `ClairicField(min=..., max=...)` when requesting an estimate.
    """

    model_config = ConfigDict(extra='allow', json_schema_extra=_result_schema('number-estimate'))
    value: float
    """Native point prediction, preserved independently of the median."""
    mean: float
    """Native distribution mean."""
    median: float
    """Native distribution median."""
    p10: float
    """Tenth percentile."""
    p90: float
    """Ninetieth percentile."""
    quantiles: list[float] | None = None
    """Percentiles 1 through 99, when requested."""
    p_below: float | None = None
    """Native probability below the requested lower bound, when returned."""
    p_above: float | None = None
    """Native probability above the requested upper bound, when returned."""


class ClairicDateEstimate(BaseModel):
    """Native date distribution. Configure date bounds with `ClairicField`."""

    model_config = ConfigDict(extra='allow', json_schema_extra=_result_schema('date-estimate'))
    value: date
    """Native point prediction, which can differ from `median`."""
    mean: date
    """Native mean date."""
    median: date
    """Native median date."""
    p10: date
    """Tenth percentile date."""
    p90: date
    """Ninetieth percentile date."""
    quantiles: list[date] | None = None
    """Percentiles 1 through 99, when requested."""
    p_below: float | None = None
    """Probability below the lower bound, when returned; date estimates can omit it."""
    p_above: float | None = None
    """Probability above the upper bound, when returned; date estimates can omit it."""


class ClairicForecast(BaseModel):
    """Native numeric forecast with independent point and percentile arrays.

    Configure bounds, horizon and interval with `ClairicField`. Each step retains its
    complete distribution; forecast steps need no native `type` discriminator.
    """

    model_config = ConfigDict(extra='allow', json_schema_extra=_result_schema('forecast'))
    value: list[float]
    """Native point predictions, independent of `median`."""
    median: list[float]
    """Native median for each step."""
    p10: list[float]
    """Native tenth percentile for each step."""
    p90: list[float]
    """Native ninetieth percentile for each step."""
    steps: list[ClairicNumberEstimate]
    """Full native estimate for each step, including optional quantiles and tail probabilities."""


CloudflareClairicModelName = Literal['@cf/cloudflare/clairic', '@cf/cloudflare/clairic-flash'] | str
"""The name of a Clairic model served by Cloudflare Workers AI."""


@dataclass(init=False)
class CloudflareClairicModel(Model[httpx2.AsyncClient]):
    """Extract, estimate and forecast typed values with Cloudflare Clairic.

    Use one structured output object. Python scalar and list types infer native field
    types; `ClairicField` adds native controls, and `ClairicNumberEstimate`,
    `ClairicDateEstimate` and `ClairicForecast` expose complete distributions in output.
    Native nulls remain null. Tools and free-text generation are unsupported. A streamed run yields the whole answer as one event.

    `provider_details` retains all native answers and uncertainty, `field_names` maps
    wire IDs to output aliases. Spans index `state_text`, which is stored only when Cloudflare returns it.
    A single user text is sent verbatim; multipart history uses role/content JSON.

    `timeout`, `extra_headers` and `extra_body` are forwarded. Request structure cannot
    be replaced through `extra_body`. Generic sampling settings are ignored.
    See [Cloudflare configuration](../../models/cloudflare.md) for examples and limits.
    """

    # The request carries only `timeout`, `extra_headers` and `extra_body` of the generic settings. Clairic takes no
    # tools, so `parallel_tool_calls` holds without being sent and is not listed. It never cites, so `citations` is
    # listed.
    unsupported_settings = frozenset(
        {
            'citations',
            'frequency_penalty',
            'logit_bias',
            'max_retries',
            'max_tokens',
            'presence_penalty',
            'seed',
            'service_tier',
            'stop_sequences',
            'temperature',
            'top_k',
            'top_p',
        }
    )

    _model_name: CloudflareClairicModelName = field(repr=False)
    _provider: Provider[httpx2.AsyncClient] = field(repr=False)
    _api_key: str = field(repr=False)

    def __init__(
        self,
        model_name: CloudflareClairicModelName = '@cf/cloudflare/clairic',
        *,
        provider: Literal['cloudflare', 'cloudflare-clairic'] | CloudflareProvider = 'cloudflare-clairic',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize a Cloudflare Clairic model.

        Args:
            model_name: The Workers AI model ID.
            provider: The provider owning authentication, account URL, and HTTP client: `'cloudflare'` or
                `'cloudflare-clairic'` (the default), which both create one.
            profile: The model profile to use. Defaults to Clairic's profile for the model name.
            settings: Default model settings.
        """
        self._model_name = model_name
        if isinstance(provider, str):
            provider = CloudflareProvider()
        self._provider = provider
        self._api_key = provider.api_key
        super().__init__(settings=settings, profile=profile)

    @property
    def client(self) -> httpx2.AsyncClient:
        """The underlying HTTP client."""
        return self._provider.client

    @property
    def base_url(self) -> str:
        """The account-scoped Cloudflare API base URL."""
        return self._provider.base_url

    @property
    def model_name(self) -> CloudflareClairicModelName:
        """The Workers AI model ID."""
        return self._model_name

    @property
    def system(self) -> str:
        """The system / model provider: `'cloudflare-clairic'`, whatever the provider is called.

        It makes the model ID `cloudflare-clairic:<model name>`, which resolves back to this class, and keeps a
        [`CloudflareChatModel`][pydantic_ai.models.cloudflare.CloudflareChatModel] continuing the conversation from
        taking a Clairic response for one of its own.
        """
        return 'cloudflare-clairic'

    def _provider_model_profile(self) -> ModelProfile:
        # `CloudflareProvider` profiles an unlisted model ID as a chat model, which this endpoint is not.
        return cloudflare_clairic_model_profile(self.model_name)

    def prepare_request(
        self,
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        # The profile alone is not enough: for a plain `BaseModel` output type the agent leaves `allow_text_output`
        # on, and the base check then refuses the textless profile before the request is built.
        if model_request_parameters.output_object is not None and model_request_parameters.output_mode in (
            'auto',
            'native',
        ):
            model_request_parameters = replace(
                model_request_parameters,
                output_mode='native',
                allow_text_output=False,
            )
        return super().prepare_request(model_settings, model_request_parameters)

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        check_allow_model_requests()
        if model_request_parameters.function_tools or model_request_parameters.native_tools:
            raise UserError('Cloudflare Clairic does not support function or native tools.')
        model_settings, params = self.prepare_request(model_settings, model_request_parameters)
        settings = CloudflareClairicModelSettings(**(model_settings or {}))
        if params.output_mode != 'native' or params.output_object is None:
            raise UserError('Cloudflare Clairic requires one native structured output.')
        fields, field_names = _clairic_fields(params.output_object, self._get_instruction_parts(messages, params) or [])
        state, images, documents = await _clairic_state(self.model_name, messages)
        body = _request_body(self._model_name, settings, state=state, fields=fields, images=images, documents=documents)
        http_request = self._build_request(body, settings)
        response = await send_request(self.client, http_request, model_name=self._model_name)
        return self._model_response(response, fields=fields, field_names=field_names)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        # The answers arrive in one piece, so the whole answer is the one event; a streamed run keeps working.
        response = await self.request(messages, model_settings, model_request_parameters)
        yield CompletedStreamedResponse(response, model_request_parameters=model_request_parameters, replay_events=True)

    def _build_request(self, body: dict[str, object], settings: CloudflareClairicModelSettings) -> httpx2.Request:
        http_request = build_request(self.client, self.base_url, self._api_key, self._model_name, body, settings)
        if len(http_request.content) > _MAX_REQUEST_BODY_BYTES:
            # An endpoint limit, not a mistake in the caller's code, so a `FallbackModel` can hand the request on.
            raise ModelRequestRejectedError(
                self.model_name, f'Cloudflare Clairic request body must not exceed {_MAX_REQUEST_BODY_BYTES} bytes.'
            )
        return http_request

    def _model_response(
        self,
        response: httpx2.Response,
        *,
        fields: dict[str, dict[str, JsonValue]],
        field_names: dict[str, str],
    ) -> ModelResponse:
        try:
            parsed = _clairic_response_adapter.validate_json(response.content)
        except ValidationError as e:
            raise UnexpectedModelBehavior(f'Invalid response from Cloudflare Clairic: {e}', response.text) from e
        result = parsed.result
        if result.answers.keys() != fields.keys():
            raise UnexpectedModelBehavior(
                'Cloudflare Clairic answer names do not match requested fields.', response.text
            )
        values: dict[str, JsonValue] = {}
        for wire_name, answer in result.answers.items():
            if answer.type != fields[wire_name]['type']:
                raise UnexpectedModelBehavior(
                    f'Cloudflare Clairic returned an unexpected type for {wire_name!r}.', response.text
                )
            _check_duration_unit(answer, fields[wire_name], wire_name, response.text)
            values[field_names[wire_name]] = (
                answer.model_dump(mode='json', exclude_unset=True)
                if answer.type in ('estimate', 'forecast')
                else answer.value
            )
        details = result.model_dump(mode='json', exclude_unset=True)
        details['field_names'] = field_names
        return ModelResponse(
            parts=[TextPart(json.dumps(values, ensure_ascii=False))],
            model_name=self._model_name,
            provider_name=self.system,
            provider_url=self.base_url,
            provider_response_id=response.headers.get('cf-ai-req-id'),
            provider_details=details,
            usage=RequestUsage(
                input_tokens=result.usage.input_tokens,
                output_tokens=result.usage.output_tokens,
                details={
                    key: value
                    for key, value in result.usage.model_dump().items()
                    if key not in ('input_tokens', 'output_tokens') and isinstance(value, int)
                },
            ),
            # `truncated` means a generated answer or list is invalid or incomplete
            # (https://developers.cloudflare.com/workers-ai/models/clairic/schema-output.json). That is not the
            # output-token limit `'length'` means, so the flag stays in `provider_details`. Text-only input is never
            # truncated; with media, https://developers.cloudflare.com/workers-ai/models/clairic/ also says the text
            # state is truncated to fit.
            finish_reason='stop',
        )


def _check_duration_unit(
    answer: _ClairicAnswer, spec: dict[str, JsonValue], wire_name: str, response_text: str
) -> None:
    """A duration answer must be in the unit the field asked for; Cloudflare echoes it as `unit`."""
    if spec.get('type') != 'duration':
        return
    answer_unit = answer.model_extra.get('unit') if answer.model_extra else None
    if answer_unit is not None and answer_unit != spec.get('unit'):
        raise UnexpectedModelBehavior(
            f'Cloudflare Clairic returned duration {wire_name!r} in {answer_unit!r}, '
            f'not the requested {spec.get("unit")!r}.',
            response_text,
        )


def _reference_date_text(reference_date: date | str) -> str:
    if isinstance(reference_date, datetime):
        return reference_date.date().isoformat()
    if isinstance(reference_date, date):
        return reference_date.isoformat()
    try:
        return datetime.fromisoformat(reference_date).date().isoformat()
    except ValueError as e:
        raise UserError(
            f'`cloudflare_clairic_reference_date` must be an ISO date or datetime: {reference_date!r}.'
        ) from e


def _request_body(
    model_name: str,
    settings: CloudflareClairicModelSettings,
    *,
    state: str,
    fields: dict[str, dict[str, JsonValue]],
    images: list[str],
    documents: list[str],
) -> dict[str, object]:
    body: dict[str, object] = {
        # `model` is required by the input schema (https://developers.cloudflare.com/workers-ai/models/clairic/schema-input.json),
        # which names the selector `clairic`; `clairic-flash` is not in its pattern but was accepted live on 2026-12-14.
        'model': model_selector(model_name),
        'state': state,
        'fields': fields,
        'options': {
            'return_state_text': settings.get('cloudflare_clairic_return_state_text', True),
            'include_quantiles': settings.get('cloudflare_clairic_include_quantiles', False),
        },
    }
    if images:
        body['images'] = images
    if documents:
        body['documents'] = documents
    if (reference_date := settings.get('cloudflare_clairic_reference_date')) is not None:
        body['reference_date'] = _reference_date_text(reference_date)
    if (extra_body := settings.get('extra_body')) is not None:
        try:
            overrides = validate_extra_body(extra_body)
        except ValidationError as e:
            raise UserError(f'Invalid Cloudflare Clairic `extra_body`: {e}') from e
        if overrides.keys() & {'model', 'state', 'fields', 'images', 'documents', 'options'}:
            raise UserError(
                'Cloudflare Clairic `extra_body` cannot override `model`, `state`, `fields`, `images`, `documents`, or `options`.'
            )
        body.update(overrides)
    return body


class _ClairicAnswer(BaseModel):
    model_config = ConfigDict(extra='allow', strict=True)
    type: str
    value: JsonValue


class _ClairicUsage(BaseModel):
    model_config = ConfigDict(extra='allow', strict=True)
    input_tokens: int
    output_tokens: int


class _ClairicResult(BaseModel):
    model_config = ConfigDict(extra='allow', strict=True)
    model: str
    answers: dict[str, _ClairicAnswer]
    truncated: bool
    usage: _ClairicUsage
    state_text: str = ''


class _ClairicResponse(BaseModel):
    result: _ClairicResult


_clairic_response_adapter = TypeAdapter(_ClairicResponse)

# Per the same schema: at most 32 images and rendered PDF pages combined, and 4 MiB per image or PDF.
_MAX_MEDIA_BYTES = 4 * 1024 * 1024
_MAX_MEDIA_COUNT = 32
# `documents` takes `application/pdf` data URLs.
_PDF_MEDIA_TYPE = 'application/pdf'


def _base64_size(size: int) -> int:
    """The length of `size` bytes once base64-encoded, which is how the request body carries them."""
    return 4 * ((size + 2) // 3)


def _media_limit_message(*, per_body: bool) -> str:
    if per_body:
        return f'Cloudflare Clairic images and PDFs together must not exceed {_MAX_REQUEST_BODY_BYTES} bytes.'
    return f'Cloudflare Clairic images and PDFs must not exceed {_MAX_MEDIA_BYTES} bytes each.'


async def _clairic_media(
    model_name: str, item: BinaryContent | ImageUrl | DocumentUrl, *, used_bytes: int
) -> BinaryContent:
    """The image or PDF to send, downloaded within the per-file limit and what the request body has left.

    `used_bytes` is the encoded size of the files so far. The body limit bounds the files together, so a request over
    it fails before it downloads and encodes more.
    """
    remaining = _MAX_REQUEST_BODY_BYTES - used_bytes
    if isinstance(item, BinaryContent):
        media = item
    else:
        # The largest file whose base64 form still fits in what the body has left.
        body_cap = 3 * (max(remaining, 0) // 4)
        try:
            downloaded = await _download_item(item, data_format='bytes', max_bytes=min(_MAX_MEDIA_BYTES, body_cap))
        except DownloadTooLargeError as e:
            raise ModelRequestRejectedError(
                model_name, _media_limit_message(per_body=body_cap < _MAX_MEDIA_BYTES)
            ) from e
        except _DownloadBudgetExceededError as e:
            raise ModelRequestRejectedError(model_name, _media_limit_message(per_body=True)) from e
        media = BinaryContent(data=downloaded['data'], media_type=downloaded['data_type'])
    if media.media_type not in (*IMAGE_MEDIA_TYPES, _PDF_MEDIA_TYPE):
        raise UserError('Cloudflare Clairic supports only PNG, JPEG, and WebP images and PDF documents.')
    if len(media.data) > _MAX_MEDIA_BYTES:
        raise ModelRequestRejectedError(model_name, _media_limit_message(per_body=False))
    if _base64_size(len(media.data)) > remaining:
        raise ModelRequestRejectedError(model_name, _media_limit_message(per_body=True))
    return media


@dataclass
class _ClairicState:
    """What `_clairic_state` has collected from the history so far."""

    model_name: str
    history: list[dict[str, str]] = field(default_factory=list[dict[str, str]])
    text_present: bool = False
    images: list[str] = field(default_factory=list[str])
    documents: list[str] = field(default_factory=list[str])
    media_bytes: int = 0

    @property
    def has_media(self) -> bool:
        return bool(self.images or self.documents)


def _media_count(messages: list[ModelMessage]) -> int:
    return sum(
        isinstance(item, (BinaryContent, ImageUrl, DocumentUrl))
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
        for item in ([part.content] if isinstance(part.content, str) else part.content)
    )


def _add_text(state: _ClairicState, role: str, text: str) -> None:
    state.text_present = state.text_present or bool(text.strip())
    state.history.append({'role': role, 'content': text})


async def _add_user_content(state: _ClairicState, item: UserContent) -> None:
    if isinstance(item, str):
        _add_text(state, 'user', item)
    elif isinstance(item, TextContent):
        _add_text(state, 'user', item.content)
    elif isinstance(item, CachePoint):
        # Clairic has no prompt caching, so the marker is dropped, as the `CachePoint` docstring promises.
        pass
    elif isinstance(item, (BinaryContent, ImageUrl, DocumentUrl)):
        media = await _clairic_media(state.model_name, item, used_bytes=state.media_bytes)
        state.media_bytes += _base64_size(len(media.data))
        if media.media_type == _PDF_MEDIA_TYPE:
            state.documents.append(media.data_uri)
            state.history.append({'role': 'user', 'content': f'<document {len(state.documents)}>'})
        else:
            state.images.append(media.data_uri)
            state.history.append({'role': 'user', 'content': f'<image {len(state.images)}>'})
    else:
        raise UserError(f'Cloudflare Clairic does not support prompt content {type(item).__name__!r}.')


async def _add_part(state: _ClairicState, part: ModelRequestPart | ModelResponsePart) -> None:
    if isinstance(part, SystemPromptPart):
        _add_text(state, 'system', part.content)
    elif isinstance(part, UserPromptPart):
        for item in [part.content] if isinstance(part.content, str) else part.content:
            await _add_user_content(state, item)
    elif isinstance(part, TextPart):
        _add_text(state, 'assistant', part.content)
    elif isinstance(part, _UnpreparedPart):
        raise _unprepared_part_error(part)
    elif isinstance(part, (InstructionBaselinePart, InstructionDeltaPart)):
        raise _unprojected_instruction_delta_error()
    elif isinstance(part, SpeechPart):
        raise _unconverted_speech_part_error()
    elif isinstance(
        part,
        (
            ToolCallPart,
            ToolReturnPart,
            ToolSearchCallPart,
            ToolSearchReturnPart,
            LoadCapabilityCallPart,
            LoadCapabilityReturnPart,
            NativeToolCallPart,
            NativeToolReturnPart,
            NativeToolSearchCallPart,
            NativeToolSearchReturnPart,
            ThinkingPart,
            FilePart,
        ),
    ):
        raise UserError(f'Cloudflare Clairic does not support history part {type(part).__name__!r}.')
    else:
        assert_never(part)


async def _clairic_state(model_name: str, messages: list[ModelMessage]) -> tuple[str, list[str], list[str]]:
    """The request `state`, and the data URIs of its `images` and PDF `documents`."""
    # Cloudflare counts each rendered PDF page toward the limit too, so this is a lower bound: it rejects the
    # requests that are over before any download.
    if _media_count(messages) > _MAX_MEDIA_COUNT:
        raise ModelRequestRejectedError(
            model_name, f'Cloudflare Clairic accepts at most {_MAX_MEDIA_COUNT} images and PDF pages combined.'
        )
    state = _ClairicState(model_name)
    for message in messages:
        for part in message.parts:
            await _add_part(state, part)
    if not state.text_present and not state.has_media:
        raise UserError('Cloudflare Clairic requires non-empty input text, images or PDFs.')
    if state.has_media and not state.text_present:
        return '', state.images, state.documents
    only_user_text = len(state.history) == 1 and state.history[0]['role'] == 'user'
    text = state.history[0]['content'] if only_user_text else json.dumps(state.history, ensure_ascii=False)
    return text, state.images, state.documents


def _output_properties(output: OutputObjectDefinition) -> tuple[dict[str, JsonValue], dict[str, JsonValue]]:
    """The flat output object's schema and its properties."""
    try:
        schema = _schema_adapter.validate_python(InlineDefsJsonSchemaTransformer(output.json_schema).walk())
    except UserError as e:
        raise UserError(f'Unsupported Cloudflare Clairic schema: {e}') from e
    properties = schema.get('properties')
    if (
        schema.get('type') != 'object'
        or not isinstance(properties, dict)
        or not properties
        or set(schema) - {'type', 'title', 'description', 'properties', 'required', 'additionalProperties'}
        or schema.get('additionalProperties', False) is not False
    ):
        raise UserError('Cloudflare Clairic requires a non-empty, flat output object with supported fields.')
    return schema, properties


def _wire_field_names(properties: dict[str, JsonValue]) -> dict[str, str]:
    """Each wire field ID and the output name it answers: the names themselves unless one is not a valid ID."""
    if any(_FIELD_ID.fullmatch(name) is None for name in properties):
        return {f'f{index}': name for index, name in enumerate(properties)}
    return {name: name for name in properties}


def _field_descriptions(schema: dict[str, JsonValue], prop: dict[str, JsonValue]) -> list[str]:
    """The descriptions of the output object and of one field, for the field's instructions."""
    descriptions: list[str] = []
    if isinstance(description := schema.get('description'), str):
        descriptions.append(description)
    if isinstance(description := prop.get('description'), str):
        descriptions.append(description)
    if isinstance(variants := prop.get('anyOf'), list):
        # `Annotated[str, Field(description=...)] | None` puts the description on the non-null branch.
        for variant in variants:
            if isinstance(variant, dict) and isinstance(variant_description := variant.get('description'), str):
                descriptions.append(variant_description)
    return descriptions


def _clairic_fields(
    output: OutputObjectDefinition, instruction_parts: list[InstructionPart]
) -> tuple[dict[str, dict[str, JsonValue]], dict[str, str]]:
    schema, properties = _output_properties(output)
    field_names = _wire_field_names(properties)
    fields: dict[str, dict[str, JsonValue]] = {}
    instruction_text = '\n\n'.join(part.content for part in instruction_parts)
    for wire_name, name in field_names.items():
        prop = properties[name]
        if not isinstance(prop, dict):
            raise UserError(f'Unsupported Cloudflare Clairic schema for field {name!r}.')
        spec = _clairic_field(prop, name)
        if 'anyOf' not in prop:
            # Only a nullable union can answer `null`: Cloudflare's `nullable` field flag defaults to true, and
            # `false` means the answer cannot be null (https://developers.cloudflare.com/workers-ai/models/clairic/schema-input.json).
            # Accepted with HTTP 200 on every field type on 2026-12-14, but enforced only for text, number, boolean
            # and enum (`p_null_method: schema_disallows_null`): a date, time, datetime or duration whose value is
            # absent from the input still answers `null`.
            spec['nullable'] = False
        instructions = [instruction_text, output.description, f'Field: {name}', *_field_descriptions(schema, prop)]
        spec['instructions'] = '\n\n'.join(instruction for instruction in instructions if instruction)
        fields[wire_name] = spec
    return fields, field_names


def _unwrap_nullable(schema: dict[str, JsonValue], controls: dict[str, JsonValue], name: str) -> dict[str, JsonValue]:
    """The schema of the non-null branch of a nullable union, with the outer keys merged in."""
    variants = schema['anyOf']
    non_null = [variant for variant in variants if variant != {'type': 'null'}] if isinstance(variants, list) else []
    if not isinstance(variants, list) or len(non_null) != 1 or len(variants) != 2 or not isinstance(non_null[0], dict):
        raise UserError(f'Cloudflare Clairic supports only nullable unions for field {name!r}.')
    if controls and _CLAIRIC_FIELD_KEY in non_null[0]:
        raise UserError(f'Use one `ClairicField` marker per field: {name!r}.')
    outer = {key: value for key, value in schema.items() if key != 'anyOf'}
    return {**outer, **non_null[0]}


def _list_spec(items: dict[str, JsonValue], name: str) -> dict[str, JsonValue]:
    item_spec = _clairic_field(items, name)
    # A nullable item or one carrying a `ClairicField` marker has no list form.
    plain = 'anyOf' not in items and _CLAIRIC_FIELD_KEY not in items
    if plain and item_spec == {'type': 'number', 'integer': True}:
        # An integer number list, accepted live on 2026-12-14: the answer was `[3, 5, 8]` for an `integer` list.
        return {'type': 'list', 'items': 'number', 'integer': True}
    if not plain or item_spec.keys() != {'type'} or item_spec['type'] not in ('text', 'number', 'date'):
        raise UserError(f'Cloudflare Clairic requires text, float, integer or date list items for field {name!r}.')
    return {'type': 'list', 'items': item_spec['type']}


def _choice_spec(schema: dict[str, JsonValue], name: str) -> dict[str, JsonValue] | None:
    """The native `boolean` or `enum` field of a `bool` or a string choice, or `None` for any other schema."""
    if schema.get('type') == 'boolean' and 'const' not in schema:
        return {'type': 'boolean'}
    if 'enum' in schema:
        allowed = schema['enum']
    elif 'const' in schema:
        # Pydantic renders a one-member `Literal` or `Enum` as `const`; Cloudflare's `enum` takes one value.
        allowed = [schema['const']]
    else:
        return None
    if not isinstance(allowed, list) or schema.get('type') != 'string' or 'format' in schema:
        raise UserError(f'Cloudflare Clairic supports only string enums for field {name!r}.')
    # Cloudflare's `enum` field takes the allowed values in `enum`; accepted live on 2026-12-14.
    return {'type': 'enum', 'enum': allowed}


def _scalar_spec(schema: dict[str, JsonValue], name: str) -> dict[str, JsonValue]:
    """The native field of a Python scalar or list, before any `ClairicField` controls."""
    unsupported = set(schema) - {
        'type',
        'title',
        'description',
        'default',
        'format',
        'items',
        'enum',
        'const',
        _CLAIRIC_FIELD_KEY,
    }
    if unsupported:
        raise UserError(f'Unsupported Cloudflare Clairic schema keywords for field {name!r}: {sorted(unsupported)}.')
    field_type = schema.get('type')
    text_format = schema.get('format')
    if (choice := _choice_spec(schema, name)) is not None:
        return choice
    if field_type == 'string' and text_format in (None, 'date', 'time', 'date-time', 'duration'):
        spec: dict[str, JsonValue] = {
            'type': 'text' if text_format is None else 'datetime' if text_format == 'date-time' else text_format
        }
        if text_format == 'duration':
            spec['unit'] = 'seconds'
        return spec
    if field_type == 'integer':
        return {'type': 'number', 'integer': True}
    if field_type == 'number':
        return {'type': 'number'}
    if field_type == 'array' and isinstance(items := schema.get('items'), dict):
        return _list_spec(items, name)
    raise UserError(f'Unsupported Cloudflare Clairic type for field {name!r}.')


def _allowed_controls(kind: str, spec: dict[str, JsonValue], result_type: JsonValue) -> set[str]:
    """The `ClairicField` controls that Cloudflare accepts on a field of this native kind."""
    allowed = {'kind'}
    number_list = kind == 'list' and spec['items'] == 'number'
    # The input schema documents `unit` for number, compute, duration, list, estimate and forecast fields, and
    # `integer` for number, compute, duration and number lists: every list kind and both estimate result types count.
    if kind in ('number', 'duration', 'forecast', 'estimate', 'list'):
        allowed.add('unit')
    if kind in ('number', 'duration') or number_list:
        allowed.update(('integer', 'decimals'))
    # Cloudflare rejects `null_threshold` on text and number fields ("unknown options"), checked live on 2026-12-11
    # and as its input schema documents: https://developers.cloudflare.com/workers-ai/models/clairic/schema-input.json
    if kind in ('date', 'time', 'datetime', 'duration'):
        allowed.add('null_threshold')
    if kind in ('estimate', 'forecast'):
        allowed.update(('min', 'max', 'step', 'scale'))
    if kind == 'forecast':
        allowed.update(('horizon', 'interval'))
    return allowed


def _check_decimals(spec: dict[str, JsonValue], name: str) -> None:
    # The input schema bounds `decimals` to 0–6.
    if 'decimals' not in spec:
        return
    decimals = spec['decimals']
    if isinstance(decimals, bool) or not isinstance(decimals, int) or not 0 <= decimals <= 6:
        raise UserError(f'`ClairicField.decimals` must be an integer from zero to six for field {name!r}.')
    if spec.get('integer') is True and decimals != 0:
        raise UserError(f'`ClairicField.decimals` conflicts with integer precision for field {name!r}.')


def _check_number_controls(spec: dict[str, JsonValue], schema: dict[str, JsonValue], name: str) -> None:
    if 'integer' in spec and not isinstance(spec['integer'], bool):
        raise UserError(f'`ClairicField.integer` must be a boolean for field {name!r}.')
    items = schema.get('items')
    if (schema.get('type') == 'integer' or (isinstance(items, dict) and items.get('type') == 'integer')) and spec.get(
        'integer'
    ) is False:
        raise UserError(f'`ClairicField.integer=False` conflicts with `int` field {name!r}.')
    _check_decimals(spec, name)
    # The input schema bounds `null_threshold` to (0, 1].
    if 'null_threshold' in spec:
        threshold = spec['null_threshold']
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
            raise UserError(
                f'`ClairicField.null_threshold` must be greater than zero and at most one for field {name!r}.'
            )
    if 'unit' in spec and not isinstance(spec['unit'], str):
        raise UserError(f'`ClairicField.unit` must be a string for field {name!r}.')


def _check_duration(spec: dict[str, JsonValue], schema: dict[str, JsonValue], name: str) -> None:
    # The duration units are the ones the input schema lists for `unit`.
    unit = spec.setdefault('unit', 'seconds')
    if unit not in ('seconds', 'minutes', 'hours', 'days', 'weeks', 'months', 'years'):
        raise UserError(f'Invalid duration unit for field {name!r}.')
    if schema.get('format') == 'duration' and unit != 'seconds':
        raise UserError(f'Use seconds for `timedelta` field {name!r}; use a numeric duration for other units.')


def _check_date_bounds(lower: JsonValue, upper: JsonValue, name: str) -> None:
    if not isinstance(lower, str) or not isinstance(upper, str):
        raise UserError(f'Date estimate field {name!r} requires date `min` and `max`.')
    try:
        min_date = _date_adapter.validate_python(lower)
        max_date = _date_adapter.validate_python(upper)
    except ValidationError as e:
        raise UserError(f'Date estimate field {name!r} requires date `min` and `max`.') from e
    if min_date >= max_date:
        raise UserError(f'`ClairicField.min` must be less than `max` for field {name!r}.')


def _is_finite_number(value: JsonValue) -> TypeGuard[int | float]:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and isfinite(value)


def _check_estimate(spec: dict[str, JsonValue], result_type: JsonValue, name: str) -> None:
    lower, upper = spec.get('min'), spec.get('max')
    is_date = result_type == 'date-estimate'
    if is_date:
        _check_date_bounds(lower, upper, name)
    elif not (_is_finite_number(lower) and _is_finite_number(upper) and lower < upper):
        raise UserError(f'Field {name!r} requires finite numeric `min` less than `max`.')
    # The input schema's estimate grid: a positive step (or month/year for dates); `scale` is linear or log.
    if 'step' in spec:
        step = spec['step']
        if not ((is_date and step in ('month', 'year')) or (_is_finite_number(step) and step > 0)):
            raise UserError(f'Invalid `ClairicField.step` for field {name!r}.')
    scale = spec.get('scale', 'linear')
    if scale not in ('linear', 'log'):
        raise UserError(f'Invalid `ClairicField.scale` for field {name!r}.')
    if scale == 'log' and (is_date or not isinstance(lower, (int, float)) or lower <= 0):
        raise UserError(f'Log scale requires positive numeric bounds for field {name!r}.')


def _check_forecast(spec: dict[str, JsonValue], name: str) -> None:
    # The input schema bounds `horizon` to 1–64 and enumerates `interval`.
    horizon = spec.get('horizon')
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= 64:
        raise UserError(f'Forecast field {name!r} requires an integer `horizon` from one to 64.')
    if spec.get('interval') not in ('step', 'minute', 'hour', 'day', 'week', 'month', 'quarter', 'year'):
        raise UserError(f'Forecast field {name!r} requires a valid `interval`.')


def _kind_fits(kind: JsonValue, result_kind: JsonValue) -> TypeGuard[str]:
    """Whether `ClairicField.kind` names the native kind of the result type, or a duration for a number."""
    return kind == result_kind or (result_kind == 'number' and kind == 'duration')


def _clairic_field(schema: dict[str, JsonValue], name: str) -> dict[str, JsonValue]:
    """Compile native controls without weakening Python output constraints."""
    controls = schema.get(_CLAIRIC_FIELD_KEY, {})
    if not isinstance(controls, dict):
        raise UserError(f'Invalid `ClairicField` controls for field {name!r}.')
    if 'anyOf' in schema:
        return _clairic_field(_unwrap_nullable(schema, controls, name), name)

    result_type = schema.get(_CLAIRIC_RESULT_KEY)
    if result_type in ('number-estimate', 'date-estimate', 'forecast'):
        spec: dict[str, JsonValue] = {'type': 'forecast' if result_type == 'forecast' else 'estimate'}
    else:
        spec = _scalar_spec(schema, name)

    kind = controls.get('kind', spec['type'])
    if not _kind_fits(kind, spec['type']):
        raise UserError(f'`ClairicField.kind` is incompatible with the result type for field {name!r}.')
    spec['type'] = kind
    if unsupported := controls.keys() - _allowed_controls(kind, spec, result_type):
        raise UserError(f'Incompatible `ClairicField` controls for field {name!r}: {sorted(unsupported)}.')
    spec.update({key: value for key, value in controls.items() if key != 'kind'})

    _check_number_controls(spec, schema, name)
    if kind == 'duration':
        _check_duration(spec, schema, name)
    if kind in ('estimate', 'forecast'):
        _check_estimate(spec, result_type, name)
    if kind == 'forecast':
        _check_forecast(spec, name)
    return spec


# The pattern is the input schema's for `fields` keys: https://developers.cloudflare.com/workers-ai/models/clairic/schema-input.json
_FIELD_ID = re.compile(r'[A-Za-z_][A-Za-z0-9_.-]{0,63}')
_schema_adapter = TypeAdapter(dict[str, JsonValue])
_date_adapter = TypeAdapter(date)

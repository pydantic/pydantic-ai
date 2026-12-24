from __future__ import annotations as _annotations

import re
from copy import deepcopy
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

from .._file_input import KNOWN_DOCUMENT_MEDIA_TYPES, KNOWN_IMAGE_MEDIA_TYPES
from .._json_schema import JsonSchema, JsonSchemaTransformer, definition_key
from ..exceptions import UserError
from ..native_tools import WebSearchTool
from . import ModelProfile, merge_profile

if TYPE_CHECKING:
    from ..messages import DocumentMediaType
    from ..realtime.google import GoogleRealtimeModelProfile
    from ..realtime.profiles import AsyncToolCallMode, RealtimeModelProfile

GoogleThinkingLevel: TypeAlias = Literal['MINIMAL', 'LOW', 'MEDIUM', 'HIGH', 'XHIGH']
"""Native Gemini `thinking_level` values."""

GOOGLE_THINKING_LEVEL_SCALE: tuple[GoogleThinkingLevel, ...] = ('MINIMAL', 'LOW', 'MEDIUM', 'HIGH', 'XHIGH')
"""The full thinking-level scale, cheapest first. The resolver's order map derives from this."""

GOOGLE_THINKING_LEVELS: frozenset[GoogleThinkingLevel] = frozenset(('MINIMAL', 'LOW', 'MEDIUM', 'HIGH'))
"""The levels assumed for a model without a documented level set: the scale without `XHIGH`.

Only models whose `google_thinking_levels` list `XHIGH` take it; Gemini 3 models reject it with a 400.
"""

# MIME types supported in native FunctionResponseDict.parts for Gemini 3+.
# See https://ai.google.dev/gemini-api/docs/function-calling?example=meeting#multimodal
_GOOGLE_NATIVE_TOOL_RETURN_MIME_TYPES: tuple[str, ...] = (
    'image/png',
    'image/jpeg',
    'image/webp',
    'application/pdf',
    'text/plain',
)

_INTERACTIONS_NATIVE_TOOL_RETURN_MIME_TYPES: tuple[str, ...] = (
    *_GOOGLE_NATIVE_TOOL_RETURN_MIME_TYPES,
    'audio/mpeg',
    'video/mp4',
)
_INTERACTIONS_TOOL_RETURN_MIME_TYPES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('gemini-3.8-flash', _INTERACTIONS_NATIVE_TOOL_RETURN_MIME_TYPES),
    ('gemini-4-argon', _INTERACTIONS_NATIVE_TOOL_RETURN_MIME_TYPES),
    # Verified live 2026-11-18 on the Gemini API: PDF, MP3 and MP4 `function_result` items are read natively.
    ('gemini-4-carbon', _INTERACTIONS_NATIVE_TOOL_RETURN_MIME_TYPES),
    ('gemini-4-hydrogen', _INTERACTIONS_NATIVE_TOOL_RETURN_MIME_TYPES),
    # Verified live 2026-11-27 on the Gemini API: MP3 and MP4 `function_result` items are read natively.
    ('gemini-4-neon', _INTERACTIONS_NATIVE_TOOL_RETURN_MIME_TYPES),
    # `gemini-helium` is not listed: no live probe yet shows it reads MP3/MP4 `function_result` items natively,
    # so it keeps the base native tool-return MIME types above.
)
_INTERACTIONS_SYSTEM_INPUT_MODELS = frozenset({'gemini-4-neon', 'gemini-4-hydrogen', 'gemini-helium'})
"""The models whose Interactions API takes a `system_input` step, directly before a `user_input` step.

Verified live 2026-12-11 on the Gemini API: `gemini-4-hydrogen` accepts a `system_input` step directly before a
`user_input` step (200, `completed`) and follows it; see `test_system_input_step_before_a_user_input_step_is_accepted_live`.
`gemini-4-neon` was measured with native steps on 2026-12-04 (n=16, see `docs/message-history.md`).
`gemini-helium` accepts a `system_input` step directly before a `user_input` step (200, `completed`, verified
live 2026-12-18 on the Gemini API).
`gemini-4-carbon` is left out: no measurement shows it accepts the step. Not verified on Google Cloud either, where
`GoogleInteractionsModel` turns the flag off.
"""

_SCHEMA_VALUED_KEYWORDS = frozenset({'items', 'additionalProperties'})
_SCHEMA_LIST_KEYWORDS = frozenset({'anyOf'})
_SCHEMA_MAP_KEYWORDS = frozenset({'properties'})


def _flatten_all_of(json_schema: dict[str, Any]) -> dict[str, Any]:
    """Best-effort merge an `allOf` intersection into Gemini's OpenAPI subset."""
    members = json_schema.get('allOf')
    if not isinstance(members, list):
        return json_schema
    merged: dict[str, Any] = {}
    properties: dict[str, Any] = {}
    required: list[str] = []
    parent = {key: value for key, value in json_schema.items() if key != 'allOf'}
    candidates = [
        *(cast('dict[str, Any]', member) for member in cast('list[Any]', members) if isinstance(member, dict)),
        parent,
    ]
    for key, value in chain.from_iterable(_flatten_all_of(member).items() for member in candidates):
        match key, value:
            case 'properties', dict():
                properties.update(cast('dict[str, Any]', value))
            case 'required', list():
                required.extend(name for name in cast('list[str]', value) if name not in required)
            case _:
                merged[key] = value
    if properties:
        merged['properties'] = properties
    if required:
        merged['required'] = required
    return merged


def _drop_unsupported_schema_keywords(
    json_schema: dict[str, Any], *, accepted_keywords: frozenset[str]
) -> dict[str, Any]:
    """Drop unsupported Gemini schema keywords recursively without importing `google-genai`."""
    json_schema = _flatten_all_of(json_schema)
    return {
        key: _drop_unsupported_keyword_value(key, value, accepted_keywords=accepted_keywords)
        for key, value in json_schema.items()
        if key in accepted_keywords
    }


def _drop_unsupported_keyword_value(key: str, value: object, *, accepted_keywords: frozenset[str]) -> object:
    """Drop unsupported Gemini schema keywords from the subschemas an accepted keyword's value holds."""
    if key in _SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
        return {
            name: _drop_unsupported_subschema_keywords(schema, accepted_keywords=accepted_keywords)
            for name, schema in cast('dict[str, dict[str, Any] | bool]', value).items()
            if schema is not False
        }
    if key in _SCHEMA_LIST_KEYWORDS and isinstance(value, list):
        return [
            _drop_unsupported_subschema_keywords(item, accepted_keywords=accepted_keywords)
            for item in cast('list[dict[str, Any] | bool]', value)
            if item is not False
        ]
    if key in _SCHEMA_VALUED_KEYWORDS and isinstance(value, dict):
        return _drop_unsupported_schema_keywords(cast('dict[str, Any]', value), accepted_keywords=accepted_keywords)
    return value


def _drop_unsupported_subschema_keywords(
    schema: dict[str, Any] | Literal[True], *, accepted_keywords: frozenset[str]
) -> dict[str, Any]:
    """`_drop_unsupported_schema_keywords` for a subschema, where a `true` schema becomes `{}`."""
    return {} if schema is True else _drop_unsupported_schema_keywords(schema, accepted_keywords=accepted_keywords)


class GoogleModelProfile(ModelProfile, total=False):
    """Profile for models used with `GoogleModel`.

    ALL FIELDS MUST BE `google_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.
    """

    google_supports_tool_combination: bool
    """Whether the model supports combining function declarations with native tools and response_schema. Default: `False`.

    Gemini 3+ supports all tool combinations:
    - function_declarations + native_tools
    - output_tools (function declarations) + native_tools
    - response_schema (NativeOutput) + function_declarations
    See https://ai.google.dev/gemini-api/docs/tool-combination
    """

    google_supports_server_side_tool_invocations: bool
    """Whether the model accepts the `include_server_side_tool_invocations` tool-config field. Default: `False`.

    When enabled, Gemini emits explicit `tool_call`/`tool_response` parts for server-side
    native tools (Google Search, URL Context, File Search) that we round-trip through
    [`NativeToolCallPart`][pydantic_ai.messages.NativeToolCallPart] /
    [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart]. Pre-Gemini-3 models
    reject the field with `'Tool call context circulation is not enabled'`.

    This is a Gemini Developer API (ML Dev) only parameter: the google-genai SDK's Vertex
    converter raises `ValueError` when the field is set, so `GoogleModel` skips it for
    Google Cloud (Vertex) even on Gemini 3+ models.

    Distinct from [`google_supports_tool_combination`][pydantic_ai.profiles.google.GoogleModelProfile.google_supports_tool_combination]
    even though both currently flip on for Gemini 3+ — the former gates the SDK request
    field, the latter gates which combinations of native / function / output tools are
    allowed in the same request.
    """

    google_supported_mime_types_in_tool_returns: tuple[str, ...]
    """MIME types supported in native tool results: GenerateContent's `FunctionResponseDict.parts`
    or Interactions' `function_result`. Default: `()`.
    See https://ai.google.dev/gemini-api/docs/function-calling#multimodal-function-responses"""

    google_supports_thinking_level: bool
    """Whether the model uses `thinking_level` (enum: LOW/MEDIUM/HIGH) instead of `thinking_budget` (int). Default: `True`.

    Gemini 3+ models use `thinking_level`; older models (e.g. Gemini 2.5) use `thinking_budget`.
    """

    google_supports_minimal_thinking_level: bool
    """Whether the model accepts `thinking_level='MINIMAL'`. Default: `True`.

    Derived from [`google_thinking_levels`][pydantic_ai.profiles.google.GoogleModelProfile.google_thinking_levels]
    when that is set. Sparse profiles without the level set fall back to this flag: when disabled,
    unified `thinking='minimal'` and `thinking=False` resolve to `thinking_level='LOW'`.
    See https://ai.google.dev/gemini-api/docs/thinking.
    """

    google_disables_thinking_with_zero_budget: bool
    """Whether unified `thinking=False` turns thinking off with `thinking_budget=0` on a model that otherwise
    takes `thinking_level`. Default: `False`.

    When disabled, `thinking=False` on such a model sends its lowest thinking level instead. `GoogleModel` enables it
    for `gemini-3.1-pro-preview` on Vertex AI, which accepts `thinking_budget=0` and then doesn't think, while the
    Gemini API rejects it for that model ("Budget 0 is invalid. This model only works in thinking mode.").
    """

    google_minimal_thinking_budget: int
    """The `thinking_budget` that unified `thinking='minimal'` sends on a model that takes `thinking_budget`.
    Default: `128`, the smallest budget Gemini 2.5 Pro accepts.

    `GoogleModel` sets 512 for `gemini-2.5-flash-lite` on the Gemini API, which rejects budgets below 512 there.
    See https://ai.google.dev/gemini-api/docs/thinking#set-budget.
    """

    google_thinking_levels: frozenset[GoogleThinkingLevel]
    """Thinking levels the model supports, from Google's per-model thinking table. Default: unset.

    Unset means [`GOOGLE_THINKING_LEVELS`][pydantic_ai.profiles.google.GOOGLE_THINKING_LEVELS] is assumed: every
    level but `XHIGH`. Unified thinking efforts snap to the nearest supported level.
    See https://ai.google.dev/gemini-api/docs/thinking.
    """

    google_supports_strict_tool_definition: bool
    """Whether the model supports Gemini's `VALIDATED` function-calling mode. Default: `False`.

    `VALIDATED` is Gemini's equivalent of the cross-provider `strict` tool flag (like OpenAI/Anthropic
    strict tool calling): it behaves like `AUTO` but the API enforces that the model adheres to the
    declared function schema. Issue reports also observe that it mitigates the function-name hallucination
    some Gemini models exhibit (an observed effect, not a documented guarantee). When the flag is set,
    `GoogleModel` upgrades `AUTO` to `VALIDATED` by default (every schema is VALIDATED-compatible — no
    rewrites), and a caller opts out per tool with `ToolDefinition.strict=False`. Because Gemini's mode is
    request-wide, any function or output tool with `strict=False` keeps the whole request on `AUTO`.

    See <https://ai.google.dev/gemini-api/docs/function-calling#function_calling_config>.
    """

    google_web_search_billed_per_prompt: bool
    """Whether Google Search grounding is billed once per grounded prompt rather than per search query. Default: `False`.

    Gemini 2.5 and older bill a request once, however many queries it ran, and only when it returned a web source;
    Gemini 3+ bills each unique search query. This decides the `web_searches` count on
    [`RequestUsage`][pydantic_ai.usage.RequestUsage].
    See <https://ai.google.dev/gemini-api/docs/google-search#pricing>.
    """

    google_supports_penalties: bool
    """Whether the model accepts `presence_penalty` and `frequency_penalty`. Default: `True`.

    The Gemini API rejects them for every model, so `GoogleModel` turns this off when its client talks to the Gemini
    API. On Google Cloud (Vertex AI), Gemini 3.5 Flash-Lite, Gemini 3.6 Flash and newer, and the Gemini 3 image models
    reject them with a 400.
    """
    google_ignores_sampling_params: bool
    """Whether the model ignores `temperature`, `top_p` and `top_k` in its generation config.

    Google documents these sampling parameters as deprecated and ignored for Gemini 3.5 Flash,
    Gemini 3.5 Flash-Lite, Gemini 3.6 Flash, Gemini 3.7 Flash, Gemini 3.8 Flash and all Gemini 4
    models, so `GoogleModel` and `GoogleInteractionsModel` omit them from the request instead of
    sending values the service never applies. Earlier and unknown model names keep sending them.
    On Google Cloud the Gemini 3.5 models keep sending them, as Google Cloud documents them ignored
    only from Gemini 3.6 Flash on. Default: `False`.
    """

    google_supports_batch_api: bool
    """Whether the endpoint serves the Gemini API's [Batch Mode](https://ai.google.dev/gemini-api/docs/batch-api).
    Default: `False`.

    [`BatchModelRequests`][pydantic_ai.capabilities.BatchModelRequests] and
    [`model_request_batch`][pydantic_ai.direct.model_request_batch] use it. `GoogleModel` sets it when its client
    talks to the Gemini API, and not on Google Cloud (Vertex AI), whose batch prediction jobs read from Cloud Storage
    or BigQuery rather than the uploaded files `GoogleModel` submits.
    """

    google_supports_computer_use: bool
    """Whether the model takes Google's [computer use tool](https://ai.google.dev/gemini-api/docs/computer-use).
    Default: `False`.

    Without it, `GoogleModel` leaves [`ComputerTool`][pydantic_ai.native_tools.ComputerTool] out of
    `supported_native_tools`, so a computer tool goes to the model as a function tool. `google_model_profile` sets it for
    the models Google lists, and `GoogleModel` turns it off on Google Cloud (Vertex AI), where the tool is unverified.
    Set it with `profile=` for a model you have checked.
    """


_COMPUTER_USE_MODEL_PREFIXES = (
    'gemini-4-',
    'gemini-3.8-flash',
    'gemini-3.5-flash-lite',
    'gemini-3-flash-preview',
    'gemini-helium',
)
"""The models Google lists for computer use: https://ai.google.dev/gemini-api/docs/computer-use#model-versions.

`gemini-helium` is not on that page's list as checked 2026-12-18, but a request carrying a `computerUse` tool
declaration returns 200 on the Gemini API and on Vertex `global` (verified live 2026-12-18), and asked to click a
red square in a screenshot it returns a `click` action call at the square's center (verified live 2026-12-18).
"""

_MODEL_THINKING_LEVELS: tuple[tuple[str, frozenset[GoogleThinkingLevel]], ...] = (
    # Documented per-model thinking levels, most specific prefix first. Gemini 3+ models not
    # listed support the default `GOOGLE_THINKING_LEVELS`, except where a level set holds on the Gemini
    # API only: `_google_common.GEMINI_API_THINKING_LEVELS` lists those, and both Google models apply them
    # by the client's transport.
    # https://ai.google.dev/gemini-api/docs/thinking
    ('gemini-3.1-flash-lite-image', frozenset(('MINIMAL', 'HIGH'))),
    # Both APIs 400 `LOW`: the Gemini API verified live 2026-12-07, Vertex `global` 2026-12-08.
    ('gemini-nano-banana-3', frozenset(('MINIMAL', 'MEDIUM', 'HIGH'))),
    ('gemini-3.7-flash', frozenset(('LOW', 'MEDIUM', 'HIGH'))),
    ('gemini-3.8-flash', frozenset(('LOW', 'MEDIUM', 'HIGH'))),
    ('gemini-3.1-pro-preview', frozenset(('LOW', 'MEDIUM', 'HIGH'))),
    # Verified live 2026-09-06: the Developer API 404s this id toward `gemini-3.1-pro-preview`.
    # The level set is from Google's documented thinking table.
    ('gemini-3-pro-preview', frozenset(('LOW', 'HIGH'))),
    # https://ai.google.dev/gemini-api/docs/generate-content/long-decode: "Gemini 4 Argon does not support
    # minimal. Use low, medium, or high." Verified live 2026-10-13 against the Gemini API and Vertex `global`:
    # `LOW`, `MEDIUM` and `HIGH` are accepted, `MINIMAL` returns 400.
    ('gemini-4-argon', frozenset(('LOW', 'MEDIUM', 'HIGH'))),
    # Not probed live. Both thinking tables list `low`, `medium` and `high` for Gemini 4 Carbon:
    # https://ai.google.dev/gemini-api/docs/thinking#thinking-levels
    # https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/thinking
    ('gemini-4-carbon', frozenset(('LOW', 'MEDIUM', 'HIGH'))),
    # Verified live 2026-11-12 against the Gemini API: `LOW`, `MEDIUM`, `HIGH` and `XHIGH` are accepted, `MINIMAL`
    # returns 400 `Thinking level MINIMAL is not supported for this model`. Vertex is not probed; both thinking tables
    # list `low`, `medium`, `high` and `xhigh` for Gemini 4 Hydrogen:
    # https://ai.google.dev/gemini-api/docs/thinking#thinking-levels
    # https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/thinking
    ('gemini-4-hydrogen', frozenset(('LOW', 'MEDIUM', 'HIGH', 'XHIGH'))),
    # Both APIs reject `MINIMAL` and accept `LOW` through `XHIGH`: the Gemini API 400s `Thinking level MINIMAL is not
    # supported for this model` (verified live 2026-11-18 on GenerateContent and 2026-11-19 on `/interactions`), and
    # Vertex 400s `Thinking level is unsupported: THINKING_LEVEL_MINIMAL` (verified live 2026-11-27 through the
    # Gateway's Google Cloud route, which accepted `LOW` and `XHIGH`). Both thinking tables list `low`, `medium`,
    # `high` and `xhigh` for Gemini 4 Neon:
    # https://ai.google.dev/gemini-api/docs/thinking#thinking-levels
    # https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/thinking
    ('gemini-4-neon', frozenset(('LOW', 'MEDIUM', 'HIGH', 'XHIGH'))),
    # Verified live 2026-12-18 against the Gemini API: `MINIMAL`, `LOW`, `MEDIUM`, `HIGH` and `XHIGH` are all
    # accepted, and a request without `thinking_config` reports thought tokens, so it thinks by default while
    # `thinking_budget=0` still turns thinking off. All five levels are accepted on Vertex `global` too
    # (verified live 2026-12-18). `gemini-helium` carries no generation digit, so no `gemini-<digit>` prefix
    # gate may be relied on to reach it.
    ('gemini-helium', frozenset(('MINIMAL', 'LOW', 'MEDIUM', 'HIGH', 'XHIGH'))),
    # Verified live 2026-11-15 against the Gemini API on `gemma-4-31b-it` and `gemma-4-26b-a4b-it`: `MINIMAL` and
    # `HIGH` are accepted, `LOW`, `MEDIUM` and `XHIGH` return 400 `Thinking level is not supported for this model`.
    ('gemma-4', frozenset(('MINIMAL', 'HIGH'))),
)
"""Model name prefixes mapped to their documented thinking levels."""

_REALTIME_MODEL_THINKING_LEVELS: tuple[tuple[str, frozenset[GoogleThinkingLevel]], ...] = (
    # Verified live 2026-09-16 against the Gemini Developer API: `gemini-3.8-live-extended-thinking`
    # answers `1007 Thinking level MINIMAL is not supported for this model` and accepts the other
    # three. Live models not listed here take the default `GOOGLE_THINKING_LEVELS`.
    ('gemini-3.8-live-extended-thinking', frozenset(('LOW', 'MEDIUM', 'HIGH'))),
)
"""Live model name prefixes mapped to the thinking levels they accept."""


_NANO_BANANA_MODELS = ('gemini-nano-banana-2.1', 'gemini-nano-banana-3')
"""Image models whose ids don't say `image`.

Like the `*-image` models, they take no function tools: Google's model pages mark function calling and structured
outputs not supported. Unlike them, they think by default and read video input (verified live 2026-12-08 on the Gemini
API and Vertex `global`).
"""


_GOOGLE_CLOUD_PENALTY_REJECTING_MODELS = (
    'gemini-3.5-flash-lite',
    'gemini-3.6',
    'gemini-3.7',
    'gemini-3.8',
    'gemini-4',
    'gemini-helium',
)
"""The models Google Cloud rejects `presence_penalty` and `frequency_penalty` for (verified live 2026-11-04).

They answer `Penalty is not enabled for this model`, as do the Gemini 3 image models. The Gemini API answers that for
every model. Other models, including ones this doesn't recognize, like a tuned model's endpoint, keep sending them.
`gemini-helium` answers the same on Vertex `global` (verified live 2026-12-18), so it is listed here by its own name:
no `gemini-<digit>` prefix reaches it.
"""


def _google_cloud_supports_penalties(model_name: str) -> bool:
    """Whether Google Cloud accepts penalties for the model; apart from `google_model_profile` to keep it simple enough."""
    if model_name.startswith(_GOOGLE_CLOUD_PENALTY_REJECTING_MODELS):
        return False
    # Verified live 2026-12-08 on Vertex `global`: `Penalty is not enabled for this model`.
    if model_name.startswith(_NANO_BANANA_MODELS):
        return False
    return not ('image' in model_name and model_name.startswith('gemini-3'))


_GEMINI_IMAGE_MEDIA_TYPES = KNOWN_IMAGE_MEDIA_TYPES | {'image/heic', 'image/heif', 'image/avif', 'image/bmp'}
"""Images Gemini reads, as checked live on the Gemini API and Vertex AI (2026-11-04).

HEIF is documented at https://ai.google.dev/gemini-api/docs/image-understanding. TIFF is left out because the probe
recorded it only on Google's own APIs: `GoogleProvider` adds it for Gemini 3 and `gemini-helium` on the Gemini API, and
`_with_google_cloud_media_types` for Vertex AI. Gateways that reuse this profile keep it out.
"""

_WORD_AND_EXCEL_MEDIA_TYPES: frozenset[DocumentMediaType] = frozenset(
    {
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        'application/msword',
        'application/vnd.ms-excel',
    }
)

_OFFICE_DOCUMENT_MEDIA_TYPES: frozenset[DocumentMediaType] = frozenset(
    {*_WORD_AND_EXCEL_MEDIA_TYPES, 'application/vnd.openxmlformats-officedocument.presentationml.presentation'}
)
"""Word, Excel and PowerPoint, which Google's document understanding page groups as the Office files a model reads or
doesn't on Google Cloud."""

_GOOGLE_CLOUD_OFFICE_DOCUMENT_REJECTING_MODELS = ('gemini-3', 'gemini-4-argon')


def _google_cloud_rejects_office_documents(model_name: str) -> bool:  # pyright: ignore[reportUnusedFunction]
    """Whether Google Cloud rejects the Office documents that the Gemini API reads for the model.

    Vertex AI answered Word, Excel and PowerPoint files with a 400 for `gemini-3-flash-preview` through `GoogleModel`,
    and Office files for `gemini-3.8-flash` over the Interactions API (`tests/models/test_file_format_support.py`). Google's
    document understanding page says `gemini-4-argon`, Gemini 3 and Gemini 2.5 don't read Office files on Google
    Cloud, while `gemini-4-carbon`, `gemini-4-hydrogen`, `gemini-4-neon` and `gemini-helium` do:
    https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/document-understanding
    Gemini 2.5 isn't listed: `google_model_profile` already leaves Word and Excel out for it on both APIs, and nothing
    recorded it failing on PowerPoint.
    """
    return model_name.rsplit('/', 1)[-1].startswith(_GOOGLE_CLOUD_OFFICE_DOCUMENT_REJECTING_MODELS)


_SAMPLING_PARAM_IGNORING_MODEL_PREFIXES = (
    'gemini-3.5-flash',
    'gemini-3.6-flash',
    'gemini-3.7-flash',
    'gemini-3.8-flash',
    'gemini-4',
)
"""Model name prefixes whose generation config Google documents as ignoring `temperature`, `top_p` and `top_k`.

Google lists Gemini 3.5 Flash, Gemini 3.5 Flash-Lite, Gemini 3.6 Flash, Gemini 3.7 Flash, Gemini 3.8 Flash
and all Gemini 4 models: <https://aistudio.google.com/docs/whats-new-gemini-3.6#sampling-parameter-deprecation>,
also stated in the Gemini 3.8 migration checklist at
<https://aistudio.google.com/docs/whats-new-gemini-3.8#migrate-to-gemini-3-8-flash>. The `gemini-3.5-flash`
prefix covers both 3.5 Flash models. The list defaults to sending: any model name outside these prefixes
keeps `temperature`, `top_p` and `top_k` in the request.
"""


def _set_google_ignores_sampling_params(profile: GoogleModelProfile, model_name: str) -> None:
    """Set `google_ignores_sampling_params` on the profile when the model ignores `temperature`, `top_p`, and `top_k`."""
    if model_name.rsplit('/', 1)[-1].startswith(_SAMPLING_PARAM_IGNORING_MODEL_PREFIXES):
        profile['google_ignores_sampling_params'] = True


_IGNORED_SAMPLING_PARAMS = frozenset({'temperature', 'top_p', 'top_k'})
"""The sampling settings `google_ignores_sampling_params` models ignore, for both Google model classes."""


_GOOGLE_CLOUD_SAMPLING_PARAM_SENDING_PREFIXES = ('gemini-3.5-flash',)
"""Model prefixes that keep sending sampling parameters on Google Cloud, where Google does not document them ignored yet.

Google Cloud documents custom sampling values as ignored only "for Gemini 3.6 Flash and later models", and says
for Gemini 3.5 Flash only that `topK` is fixed at 64:
<https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/content-generation-parameters>. The Gemini API
documents the same models as ignoring them (see `_SAMPLING_PARAM_IGNORING_MODEL_PREFIXES`), so the route-specific
default belongs in each model's `_instance_profile_defaults`, where a user's `profile=` still overrides it.
"""


def _with_google_cloud_sampling_params(profile: ModelProfile, model_name: str) -> ModelProfile:
    """`profile` for Google Cloud, where the Gemini 3.5 models keep sending the sampling parameters (see the prefixes above)."""
    if model_name.rsplit('/', 1)[-1].startswith(_GOOGLE_CLOUD_SAMPLING_PARAM_SENDING_PREFIXES):
        return merge_profile(profile, GoogleModelProfile(google_ignores_sampling_params=False))
    return profile


def _thinks_by_default(
    model_name: str, *, supports_thinking: bool, thinking_always_enabled: bool, is_gemma: bool, is_image_model: bool
) -> bool:
    """Whether a model thinks when the request doesn't configure thinking.

    Verified live 2026-10-22 against the Gemini API, by the thinking tokens a request without `thinking_config`
    reports: Gemini 2.5 Flash and Pro, Gemini 3 Flash, Gemini 3.5 Flash and Gemini 3 Pro Image think, while the
    Flash-Lite and Flash Image models don't. Whether Gemma 4 thinks by default depends on the host, so it's left out.
    """
    if thinking_always_enabled:
        return True
    return supports_thinking and not is_gemma and not is_image_model and 'flash-lite' not in model_name


def google_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a Google model."""
    is_image_model = 'image' in model_name
    is_nano_banana = model_name.startswith(_NANO_BANANA_MODELS)

    # Older models (Gemini 2.5, Gemini 2.0, Gemini 1.x) or non-Gemini models (Gemma)
    is_gemini_2_5 = 'gemini-2.5' in model_name
    is_pre_gemini_2_5 = (
        'gemini-1' in model_name or ('gemini-2.' in model_name and not is_gemini_2_5) or model_name == 'gemini-pro'
    )
    is_older_gemini = is_gemini_2_5 or is_pre_gemini_2_5
    is_gemma = 'gemma' in model_name

    # Thinking support: Gemini 3+ and Gemma 4 use thinking_level; whether Gemma 4 thinks by default depends on
    # the host. Gemma 4 rejects any `thinking_budget` on the Gemini API (`Thinking budget is not supported for this
    # model`, verified live 2026-11-15).
    # Older models: Gemini 2.5 uses thinking_budget; Gemini 2.0, 1.x, and Gemma up to 3 do not support thinking.
    # `gemini-2.5-flash-image` doesn't think either: verified live 2026-10-23, the Gemini API 400s any thinking
    # config with `Thinking is not enabled for this model`, and Vertex rejects `include_thoughts` and any nonzero
    # budget with `thinking is not supported by this model`.
    # `gemma4` is Ollama's spelling. `_MODEL_THINKING_LEVELS` lists only `gemma-4`: its level sets matter only to
    # `GoogleModel`, and the Gemini API names the model `gemma-4-*`.
    is_gemma_4 = model_name.startswith(('gemma-4', 'gemma4'))
    if (is_gemma and not is_gemma_4) or is_pre_gemini_2_5 or 'gemini-2.5-flash-image' in model_name:
        supports_thinking = False
        google_supports_thinking_level = False
    elif is_gemini_2_5:
        supports_thinking = True
        google_supports_thinking_level = False
    else:
        # Default Gemini 3+ behaviour
        supports_thinking = True
        google_supports_thinking_level = True

    is_modern_gemini = not is_older_gemini and not is_gemma

    # `VALIDATED` function-calling mode is available on thinking-capable Gemini models (2.5 and newer);
    # image models don't support function tools, so leave it off there. Gemma 4 is not verified on it.
    supports_strict_tool_definition = supports_thinking and not is_image_model and not is_gemma
    # Pro models have always-on thinking: Gemini 2.5 Pro rejects budget=0, Gemini 3+ Pro rejects MINIMAL
    is_pro = 'pro' in model_name and 'flash' not in model_name
    thinking_always_enabled = supports_thinking and is_pro
    thinking_enabled_by_default = _thinks_by_default(
        model_name,
        supports_thinking=supports_thinking,
        thinking_always_enabled=thinking_always_enabled,
        is_gemma=is_gemma,
        is_image_model=is_image_model,
    )
    thinking_levels = next(
        (levels for prefix, levels in _MODEL_THINKING_LEVELS if model_name.startswith(prefix)),
        None,
    )
    # `default_cache_retention` is intentionally left unset (None): Gemini's implicit caching (the default,
    # applied automatically) documents no retention window — only explicit `CachedContent` has a
    # user-set TTL, which isn't a model-family fact. https://ai.google.dev/gemini-api/docs/caching
    profile = GoogleModelProfile(
        json_schema_transformer=GoogleJsonSchemaTransformer,
        supports_image_output=is_image_model or is_nano_banana,
        supports_json_schema_output=(is_modern_gemini or not is_image_model) and not is_nano_banana,
        supports_json_object_output=(is_modern_gemini or not is_image_model) and not is_nano_banana,
        supports_tools=not (is_image_model or is_nano_banana),
        supports_tool_return_schema=not (is_image_model or is_nano_banana),
        supports_video_input=not is_image_model,
        supports_thinking=supports_thinking,
        thinking_always_enabled=thinking_always_enabled,
        thinking_enabled_by_default=thinking_enabled_by_default,
        google_supports_tool_combination=is_modern_gemini,
        google_supports_server_side_tool_invocations=is_modern_gemini,
        google_supported_mime_types_in_tool_returns=_GOOGLE_NATIVE_TOOL_RETURN_MIME_TYPES if is_modern_gemini else (),
        google_supports_thinking_level=google_supports_thinking_level,
        google_supports_minimal_thinking_level=thinking_levels is None or 'MINIMAL' in thinking_levels,
        google_supports_strict_tool_definition=supports_strict_tool_definition,
        google_web_search_billed_per_prompt=is_older_gemini,
        google_supports_penalties=_google_cloud_supports_penalties(model_name),
        google_supports_computer_use=model_name.startswith(_COMPUTER_USE_MODEL_PREFIXES),
    )
    if thinking_levels is not None:
        profile['google_thinking_levels'] = thinking_levels
    _set_gemini_file_input(profile, is_gemma=is_gemma, is_gemini_2_5=is_gemini_2_5)
    _set_google_ignores_sampling_params(profile, model_name)
    return profile


def _with_google_cloud_media_types(profile: ModelProfile) -> ModelProfile:
    """`profile` with the TIFF images Vertex AI reads (checked live, 2026-11-04), which the Gemini API rejected."""
    if (image_media_types := profile.get('supported_image_media_types')) is None:
        return profile
    return merge_profile(profile, ModelProfile(supported_image_media_types=image_media_types | {'image/tiff'}))


def google_cloud_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a Google model served by Vertex AI."""
    profile = google_model_profile(model_name)
    return (
        None
        if profile is None
        else _with_google_cloud_media_types(_with_google_cloud_sampling_params(profile, model_name))
    )


def _set_gemini_file_input(profile: ModelProfile, *, is_gemma: bool, is_gemini_2_5: bool) -> None:
    if not is_gemma:
        profile['supported_image_media_types'] = _GEMINI_IMAGE_MEDIA_TYPES
    if is_gemini_2_5:
        # Gemini 2.5 answers Word and Excel files with a 500 on the Gemini API and Vertex AI alike, where
        # Gemini 3 reads them (checked live 2026-11-04).
        # PowerPoint stays, as nothing recorded it failing.
        profile['supported_document_media_types'] = KNOWN_DOCUMENT_MEDIA_TYPES - _WORD_AND_EXCEL_MEDIA_TYPES


def google_interactions_model_profile(model_name: str) -> GoogleModelProfile:
    """Profile overrides for Google's Interactions API, independent of GenerateContent."""
    profile = GoogleModelProfile(supports_tool_return_schema=False)
    model_name = model_name.rsplit('/', 1)[-1]
    _set_google_ignores_sampling_params(profile, model_name)
    if model_name in _INTERACTIONS_SYSTEM_INPUT_MODELS:
        profile['supports_system_prompts_before_user_turn'] = True
    mime_types = next(
        (types for prefix, types in _INTERACTIONS_TOOL_RETURN_MIME_TYPES if model_name.startswith(prefix)), None
    )
    if mime_types is not None:
        profile['google_supported_mime_types_in_tool_returns'] = mime_types
    return profile


_REALTIME_MODELS_MISSING_VIDEO_IN_TEXT_TURNS = (
    'gemini-2.5-flash-native-audio',
    'gemini-3.1-flash-live',
    'gemini-3.8-live',  # and `gemini-3.8-live-extended-thinking`
    'gemini-live-2.5-flash',  # Vertex AI
    'gemini-robotics-er',
)
"""Live model families whose typed turns don't see an image sent just before them as a video frame."""


def _realtime_async_tool_call_mode(
    model_name: str, *, is_extended_thinking: bool, is_3_8_live: bool
) -> AsyncToolCallMode:
    """Whether a Gemini Live model runs tool calls asynchronously: never, at the session's choice, or always."""
    # Only the native-audio models actually honor `Behavior.NON_BLOCKING`; verified live with a slow tool,
    # where `gemini-2.5-flash-native-audio-latest` keeps speaking throughout and `gemini-3.1-flash-live-preview`
    # accepts the flag but still goes silent until the result lands. `gemini-3.8-live` honors it too: verified
    # live 2026-09-16, a `NON_BLOCKING` call's `turn_complete` arrives with the call rather than after its
    # result, as it does for `BLOCKING`. On those it's the session's choice, via the `async_tool_calls`
    # setting. Extended thinking has no other mode: it answers `1007 BLOCKING function calls are not
    # supported for this model` to a `BLOCKING` declaration (verified live 2026-09-16).
    if is_extended_thinking:
        return 'always'
    if 'native-audio' in model_name or is_3_8_live:
        return 'optional'
    return 'never'


_GEMINI_4_LIVE_PROFILE: GoogleRealtimeModelProfile = {
    # Verified live 2026-12-03 against the Gemini Developer API: `gemini-4-live` accepts `MINIMAL`, `LOW`, `MEDIUM`
    # and `HIGH`, and answers `1007 Thinking level XHIGH is not supported for this model.` to the rest. But `LOW`
    # and above switch it into background reasoning like `gemini-3.8-live-extended-thinking`, which rejects
    # `BLOCKING` declarations and function response scheduling (`1007 BLOCKING function calls are not supported
    # for this model`, `1007 Function response scheduling is not supported for this model`), and a profile can't
    # follow a session's level. So the unified `thinking` setting only goes to `MINIMAL`, the fast mode this
    # profile describes (no level at all is the same mode); a session that wants the others sets
    # `google_thinking_config` and corrects the profile to match.
    'google_thinking_levels': frozenset(('MINIMAL',)),
    # It rejects every `thinking_budget`, `0` (the shape `thinking=False` maps to) included: `1007 Thinking budget
    # is not supported for this model. Use thinking level instead.` So `thinking=False` snaps to `MINIMAL`, the
    # cheapest level, as it does for a model that requires one. Nothing requires one: no level and `MINIMAL`
    # both connect and answer fast.
    'google_thinking_always_enabled': True,
    # `Behavior.NON_BLOCKING` is honored and an unset behavior defaults to it, as on `gemini-3.8-live`: a
    # declaration with either completes the turn alongside the call (0.4s), while `BLOCKING` holds the turn
    # until the result lands. `LOW` and above reject `BLOCKING`, which is why this is the fast mode's profile.
    'async_tool_call_mode': 'optional',
    'google_async_tool_calls_by_default': True,
    # `INTERRUPT` (and `WHEN_IDLE` and `SILENT`) are accepted at `MINIMAL`, which is what a session sends, but not
    # at `LOW` and above (`1007 Function response scheduling is not supported for this model`).
    'google_supports_async_tool_call_scheduling': True,
    # Text sent once a long reply's first audio arrived cut it off (`interrupted`, `turn_complete`) 3 times in 3,
    # and speech did too, 2 in 2, with `voice_activity` first.
    'google_input_cuts_off_reply': True,
    # `enable_affective_dialog` is refused on `v1beta` and `v1alpha`: `1007 Request contains an invalid argument`.
    'google_supports_affective_dialog': False,
    # PNG, JPEG, WebP and text in `FunctionResponse.parts` are read, a solid-color image or a secret word 2 times
    # in 2 each, while a PDF closes the session with `1007 Request contains an invalid argument`.
    'google_supported_mime_types_in_tool_returns': ('image/png', 'image/jpeg', 'image/webp', 'text/plain'),
    # Seeded function calls and results are recalled 3 times in 3 on a fresh session and 2 in 2 after a
    # session-resumption re-dial. A seeded audio clip isn't heard, though: asked "What is my name?" after a
    # spoken "my name is Alice", it said it didn't know 3 times in 3, so `supports_seeding_audio` stays off.
    'google_supports_seeding_function_parts': True,
    # A typed question sent right after an image answered that it couldn't see one (or invented a fruit) 3 times in
    # 3, though one sent 1.5 seconds later saw it 3 times in 3, so it needs the image again like the other models.
    'google_text_turns_see_video_frames': False,
}
"""The `gemini-4-live` flags, each verified live 2026-12-03, for the fast mode (no thinking level, or `MINIMAL`).

The rest of its profile is the fallback's, which already matches: search grounding only (code execution and URL
context answer `1007 ... tool is not supported for this model`) and no `TEXT` response modality (`1007 The
requested combination of response modalities (TEXT) is not supported by the model`).
"""


def google_realtime_model_profile(model_name: str) -> RealtimeModelProfile:
    """Get the realtime model profile for a Gemini Live model."""
    # `models/gemini-3.8-live` is as valid an id as the bare spelling — `google-genai` passes a
    # resource name straight through where it would otherwise add the prefix — so the name is
    # normalized once here rather than every check below having to allow for both.
    model_name = model_name.rsplit('/', 1)[-1]
    is_extended_thinking = model_name.startswith('gemini-3.8-live-extended-thinking')
    # A prefix match like every other id check here, so a dated or `-preview` snapshot of the model
    # gets the same flags: an exact match would send such a snapshot a thinking level it rejects.
    is_3_8_live = model_name.startswith('gemini-3.8-live') and not is_extended_thinking
    # `gemini-4-live` and its dated or `-preview` snapshots, but not `gemini-4-live-translate`: Live Translate is a
    # separate product (speech-to-speech translation) that keeps the fallback profile.
    is_4_live = model_name.startswith('gemini-4-live') and not model_name.startswith('gemini-4-live-translate')
    # Vertex's half-cascade Live model (plus its pinned `-NNN`/`@` versions), which differs from the
    # native-audio ones in a few ways below.
    is_half_cascade = re.fullmatch(r'gemini-live-2\.5-flash(?:-\d{3}|@.+)?', model_name) is not None
    # Gemini's robotics streaming models, which only write text (see `supports_audio_output` below).
    is_robotics = model_name.startswith('gemini-robotics-er')
    thinking_levels = next(
        (levels for prefix, levels in _REALTIME_MODEL_THINKING_LEVELS if model_name.startswith(prefix)),
        None,
    )
    profile: GoogleRealtimeModelProfile = {
        'supports_image_input': True,
        # The speech-to-speech Live models are audio-only: a session asking for `TEXT` is closed with
        # `1007 The requested combination of response modalities (TEXT) is not supported by the
        # model`. Verified live against all four the Developer API serves — the three
        # `gemini-2.5-flash-native-audio-*` variants *and* `gemini-3.1-flash-live-preview` — bare
        # (no transcription or speech config, which make no difference to the error), with the dict
        # and typed config forms, and on both `v1alpha` and `v1beta`. Google's docs describe the
        # half-cascade 3.1 model as supporting `TEXT`; the API disagrees, so this follows the API.
        # Output transcription, on by default, is how a Live session gets text. Vertex's half-cascade
        # `gemini-live-2.5-flash` is the exception that does answer in text (verified live 2026-09-28
        # through the gateway).
        #
        # The Live models that are text-only are the robotics streaming ones
        # (`gemini-robotics-er-2-streaming-preview`), which conversely reject `AUDIO` (`1007 The requested
        # combination of response modalities (AUDIO) is not supported by the model`, verified live
        # 2026-10-22): perception models that take in a live audio and video stream and answer in text, for
        # a robot's controller to act on. With `supports_audio_output=False`, a session on one defaults to
        # text output.
        'supports_text_output': is_half_cascade or is_robotics,
        'supports_audio_output': not is_robotics,
        'supports_session_seeding': True,
        'supports_seeding_images': True,
        # Verified live 2026-09-28 by seeding a spoken fact as audio and asking about it:
        # `gemini-3.1-flash-live-preview` and `gemini-3.8-live` recall it every time, while
        # `gemini-3.8-live-extended-thinking` recalled it 1 time in 4 and `gemini-2.5-flash-native-audio-latest`
        # closes the session (`1007 Precondition check failed`). Only the verified models, so a newer Live
        # model seeds the transcript until its profile says otherwise.
        'supports_seeding_audio': model_name.startswith(('gemini-3.1-flash-live', 'gemini-3.8-live'))
        and not is_extended_thinking,
        'audio_input_sample_rate': 16000,
        'audio_output_sample_rate': 24000,
        # Search grounding only. Google's Live tool matrix lists code execution and URL context as
        # unsupported for every Live model, and that matches the live behavior:
        # `gemini-2.5-flash-native-audio-latest` closes the session with `1007 Code Execution tool
        # is not supported for this model`, and its URL-context grounding answers "I was unable to
        # access the page"; `gemini-3.1-flash-live-preview` accepts both declarations and then
        # produces neither a code-execution part nor URL-context metadata. Advertising them makes
        # a `WebFetch()` or `CodeExecutionTool()` a silent no-op; leaving them out means a `local=`
        # fallback is used instead, or the shared `UserError` points at one.
        'supported_native_tools': frozenset({WebSearchTool}),
        # The native-audio Live models and 3.x take a thinking config (verified live for
        # `gemini-2.5-flash-native-audio-latest` and `gemini-3.1-flash-live-preview`), which Google
        # documents as `thinkingBudget` on the 2.5 family and `thinkingLevel` on 3.x. The Vertex
        # half-cascade `gemini-live-2.5-flash` is the exception: it closes the session with `1007
        # thinking_level is not supported by this model` (and rejects a `thinking_budget` too), so
        # it reports `False` and the shared `thinking` setting is skipped instead of sent.
        # `gemini-3.8-live` is the exception on the other side: it answers `1007 Thinking level is not
        # supported for this model` to any level (verified live 2026-09-16), so the shared `thinking`
        # setting is skipped for it too.
        'supports_thinking': is_extended_thinking
        or (('native-audio' in model_name or not model_name.startswith('gemini-live-2.5')) and not is_3_8_live),
        'async_tool_call_mode': _realtime_async_tool_call_mode(
            model_name, is_extended_thinking=is_extended_thinking, is_3_8_live=is_3_8_live
        ),
        # Gemini Live takes a tool's return schema natively, as the function declaration's
        # `response` schema (matching the classic `GoogleModel`'s `response_json_schema`).
        'supports_tool_return_schema': True,
    }
    if thinking_levels is not None:
        profile['google_thinking_levels'] = thinking_levels
    # Extended thinking reasons and speaks at once, and its API *requires* a thinking level: connecting
    # without one is `1007 Thinking level must be specified for this model`, and a `thinking_budget`
    # (including `0`, the shape `thinking=False` maps to) is rejected the same way.
    profile['google_thinking_always_enabled'] = is_extended_thinking
    # Google made `NON_BLOCKING` the default for the 3.8 family, so an unset behavior no longer means
    # blocking there: verified live 2026-09-16 against `gemini-3.8-live`, where a declaration without one
    # completes the turn alongside the call just as `NON_BLOCKING` does.
    # https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live#migrating
    profile['google_async_tool_calls_by_default'] = is_3_8_live or is_extended_thinking
    # Extended thinking rejects the scheduling field outright: `1007 Function response scheduling is not
    # supported for this model`. The native-audio models and `gemini-3.8-live` take `INTERRUPT` (verified live
    # 2026-09-16 for the latter, as Google documents).
    profile['google_supports_async_tool_call_scheduling'] = 'native-audio' in model_name or is_3_8_live
    # Verified live against Vertex's half-cascade `gemini-live-2.5-flash`: it sends a `turn_complete` when
    # the tool-call generation ends (usage only, whether or not the results have arrived yet) and another
    # after speaking the answer. The native-audio and 3.x models send only the second (recorded in the
    # tool-round parity cassettes). Matched exactly (plus its pinned `-NNN`/`@` versions), not by family:
    # a model sending only one boundary would never finish an empty answer. `GoogleRealtimeModel.profile`
    # keeps it on for Vertex AI only, the one surface it was verified on.
    profile['google_closes_tool_call_turn_separately'] = is_half_cascade
    # Verified live 2026-10-19/20: text sent while `gemini-3.1-flash-live-preview` or `gemini-3.8-live` generates a
    # reply cuts it off (`interrupted`, `turn_complete`), and the next turn answers it; speech that cuts it off is
    # reported first (`voice_activity`), which tells the two apart. Vertex's `gemini-live-2.5-flash` cuts a reply off
    # for text too, but reports no `voice_activity`, so a speech barge-in can't be told apart: it is left off, as is
    # `gemini-2.5-flash-native-audio-preview-09-2025`, which finishes the reply and answers the text after it.
    profile['google_input_cuts_off_reply'] = model_name.startswith('gemini-3.1-flash-live') or is_3_8_live
    # Verified live 2026-09-25 with `enable_affective_dialog`: `gemini-3.1-flash-live-preview` refuses the
    # handshake with `1007 Request contains an invalid argument`, and `gemini-3.8-live` and
    # `gemini-3.8-live-extended-thinking` accept it and then close the session with that same `1007` on the
    # first send. `gemini-2.5-flash-native-audio-latest` and the Vertex `gemini-live-2.5-flash` take it.
    # Only the families verified to reject it are refused, so a newer Live model isn't turned away before
    # its profile is updated.
    profile['google_supports_affective_dialog'] = not model_name.startswith(
        ('gemini-3.1-flash-live', 'gemini-3.8-live')
    )
    # Verified live 2026-09-28 by returning a solid-color image or a secret word from a tool and asking
    # about it: the 3.x models read PNG, JPEG, WebP, and plain text in `FunctionResponse.parts`, while
    # `gemini-2.5-flash-native-audio-latest` guesses. The 3.x models close the session with `1007
    # Request contains an invalid argument` on a PDF, so documents aren't listed.
    profile['google_supported_mime_types_in_tool_returns'] = (
        ('image/png', 'image/jpeg', 'image/webp', 'text/plain')
        if model_name.startswith(('gemini-3.1-flash-live', 'gemini-3.8-live'))
        else ()
    )
    # Verified live 2026-09-25 by sending an image and then a typed question about it, 3/3 each: the 3.x
    # models answered that they couldn't see an image, and the 2.5 models misread it. A typed turn only
    # sees images in its own content, so these get the recent image sent again there. Verified live
    # 2026-10-27 the same way on `gemini-robotics-er-2-streaming-preview`: without the second send it
    # described a different object 3/3, and with it the image it was sent 3/3.
    # Verified live 2026-09-28 by seeding a tool call and its result and asking about the result, before
    # and after a session-resumption re-dial: the 3.8 models, extended thinking included, recall it
    # both times. `gemini-3.1-flash-live-preview` recalls it until the re-dial and then has lost it (it
    # keeps the same history seeded as text), and `gemini-2.5-flash-native-audio-latest` closes the
    # session (`1007 Request contains an invalid argument`) on function parts in seeded turns.
    profile['google_supports_seeding_function_parts'] = model_name.startswith('gemini-3.8-live')
    profile['google_text_turns_see_video_frames'] = not model_name.startswith(
        _REALTIME_MODELS_MISSING_VIDEO_IN_TEXT_TURNS
    )
    if is_4_live:
        profile.update(_GEMINI_4_LIVE_PROFILE)
    return profile


class GoogleJsonSchemaTransformer(JsonSchemaTransformer):
    """Transforms the JSON Schema from Pydantic to be suitable for Gemini.

    Gemini supports [a subset of OpenAPI v3.0.3](https://ai.google.dev/gemini-api/docs/function-calling#function_declarations).
    """

    def __init__(
        self,
        schema: JsonSchema,
        *,
        strict: bool | None = None,
        prefer_inlined_defs: bool = False,
        simplify_nullable_unions: bool = False,
    ):
        super().__init__(
            schema,
            strict=strict,
            prefer_inlined_defs=prefer_inlined_defs,
            simplify_nullable_unions=simplify_nullable_unions,
        )
        self._tagged_unions: list[tuple[JsonSchema, str]] = []

    def walk(self) -> JsonSchema:
        self._tagged_unions.clear()
        schema = super().walk()
        if self._tagged_unions:
            _promote_tagged_union_defs(schema, self._tagged_unions)
        # Gemini's `VALIDATED` mode enforces the declared schema with no rewrites (unlike OpenAI/Anthropic
        # strict), so every schema is compatible. Keeping `is_strict_compatible` at `True` lets a `strict=None`
        # tool resolve as VALIDATED-eligible: `GoogleModel._get_tool_config` defaults supported models to
        # `VALIDATED` and a caller opts out per tool with `strict=False`.
        self.is_strict_compatible = True
        return schema

    def transform(self, schema: JsonSchema) -> JsonSchema:
        # Remove properties not supported by Gemini
        schema.pop('$schema', None)
        if (const := schema.pop('const', None)) is not None:
            # Gemini doesn't support const, but it does support enum with a single value
            schema['enum'] = [const]
            # If type is not present, infer it from the const value for Gemini API compatibility
            if 'type' not in schema:
                if isinstance(const, str):
                    schema['type'] = 'string'
                elif isinstance(const, bool):
                    # bool must be checked before int since bool is a subclass of int in Python
                    schema['type'] = 'boolean'
                elif isinstance(const, int):
                    schema['type'] = 'integer'
                elif isinstance(const, float):
                    schema['type'] = 'number'
        if _handle_discriminator(schema, prefer_inlined_defs=self.prefer_inlined_defs) is not None:
            prop_name = _handle_discriminator_prop_name(schema)
            if prop_name is not None:
                self._tagged_unions.append((schema, prop_name))
        schema.pop('examples', None)
        _fold_described_options(schema)

        # Remove 'title' due to https://github.com/googleapis/python-genai/issues/1732
        schema.pop('title', None)

        type_ = schema.get('type')
        if type_ == 'string' and (fmt := schema.pop('format', None)):
            description = schema.get('description')
            if description:
                schema['description'] = f'{description} (format: {fmt})'
            else:
                schema['description'] = f'Format: {fmt}'

        # Note: exclusiveMinimum/exclusiveMaximum are NOT yet supported
        schema.pop('exclusiveMinimum', None)
        schema.pop('exclusiveMaximum', None)

        return schema


class GoogleOpenAPISchemaTransformer(GoogleJsonSchemaTransformer):
    """Transforms the JSON Schema from Pydantic into the OpenAPI v3.0.3 subset Gemini's `Schema` accepts.

    A function declaration carries its parameters as *either* `parametersJsonSchema` (full JSON Schema,
    which [`GoogleModel`][pydantic_ai.models.google.GoogleModel] sends) *or* `parameters` (an
    [OpenAPI v3.0.3 subset](https://ai.google.dev/gemini-api/docs/function-calling#function_declarations)) —
    the two are mutually exclusive. The Live API only implements `parameters`, so
    [`GoogleRealtimeModel`][pydantic_ai.realtime.google.GoogleRealtimeModel] needs this narrower form,
    where a union is `anyOf`, an enum is a list of strings, and there are no `$ref`s to resolve.
    """

    def __init__(self, schema: JsonSchema, *, strict: bool | None = None):
        # `$defs`/`$ref` and `anyOf [X, null]` have no OpenAPI-subset equivalent, so definitions are
        # inlined and a nullable union becomes the plain type plus `nullable: true`.
        super().__init__(schema, strict=strict, prefer_inlined_defs=True, simplify_nullable_unions=True)

    def _walk_def(self, key: str, siblings: JsonSchema) -> JsonSchema:
        if self.defs.get(key) is False:
            raise UserError(
                "Gemini's OpenAPI schema cannot represent a boolean `false` definition, which rejects all inputs."
            )
        return super()._walk_def(key, siblings)

    def _handle_object(self, schema: JsonSchema) -> JsonSchema:
        # `transform` drops `additionalProperties` and `Schema` has no `patternProperties` or `propertyNames`,
        # so none of these subschemas reaches Gemini. Walking them anyway would refuse a recursive
        # `dict[str, Node]` over a `$ref` the declaration doesn't contain.
        schema.pop('additionalProperties', None)
        schema.pop('patternProperties', None)
        schema.pop('propertyNames', None)
        return super()._handle_object(schema)

    def _handle_array(self, schema: JsonSchema) -> JsonSchema:
        # `Schema` has no `contains` either: same reason as `_handle_object`.
        schema.pop('contains', None)
        return super()._handle_array(schema)

    def transform(self, schema: JsonSchema) -> JsonSchema:
        # `additionalProperties` is mishandled by Gemini, so a `dict[str, MyType]` field always arrives
        # empty. Dropping it is what makes the rest of the schema usable; the alternative is refusing
        # the whole tool.
        schema.pop('additionalProperties', None)

        schema = super().transform(schema)

        # Gemini only accepts string enums here, and `Schema.enum` is typed `list[str]`.
        if enum := schema.get('enum'):
            _fit_enum_to_strings(schema, enum)

        if 'oneOf' in schema and 'type' not in schema:
            # A discriminated union. Gemini rejects `oneOf` outright (despite what its own error message
            # says), and `anyOf` is functionally equivalent for a schema whose members are disjoint.
            schema['anyOf'] = schema.pop('oneOf')

        if '$ref' in schema:
            # `prefer_inlined_defs` resolved every reference it could; one left over is a recursive
            # schema, which the OpenAPI subset cannot express at all.
            raise UserError(f'Recursive `$ref`s in JSON Schema are not supported by Gemini: {schema["$ref"]}')

        if 'prefixItems' in schema:
            # A tuple. The subset has no positional item types, so the element type widens to the union
            # of the positions, and the length is pinned instead.
            _widen_tuple(schema)

        return schema


def _fit_enum_to_strings(schema: JsonSchema, enum: list[object]) -> None:
    """Type a string `enum` as `string`, or move the values of any other into the description."""
    if all(isinstance(value, str) for value in enum):
        schema['type'] = 'string'
    else:
        # Stringifying the values would be a trap: the model would answer `"1"` for a
        # `Literal[1, 2]`, exactly as asked, and validation would then reject its own
        # schema's answer, since Pydantic won't coerce a string into an int literal. Keep the
        # declared type so the answer validates, and move the choices into the description so
        # they're still stated — an unenforced hint beats an unanswerable argument.
        del schema['enum']
        allowed = ', '.join(repr(value) for value in enum)
        description = schema.get('description')
        schema['description'] = (
            f'{description} (allowed values: {allowed})' if description else f'Allowed values: {allowed}'
        )


def _widen_tuple(schema: JsonSchema) -> None:
    """Replace a tuple's `prefixItems` with the union of its positions as `items`, and pin its length."""
    prefix_items = schema.pop('prefixItems')
    items = schema.get('items')
    unique_items = [items] if items is not None else []
    for item in prefix_items:
        if item not in unique_items:
            unique_items.append(item)
    if len(unique_items) > 1:
        schema['items'] = {'anyOf': unique_items}
    elif len(unique_items) == 1:  # pragma: no branch
        schema['items'] = unique_items[0]
    schema.setdefault('minItems', len(prefix_items))
    if items is None:  # pragma: no branch
        schema.setdefault('maxItems', len(prefix_items))


def _fold_described_options(schema: JsonSchema) -> None:
    """Fold an `anyOf` of single-value options back into one `enum`, their descriptions into the parent's.

    An `Enum` whose members carry docstrings renders as `anyOf` of `const`s with descriptions, which the `const`
    handling above has already turned into one-value `enum`s. Gemini takes that shape, but does not hold the
    model to it the way it holds it to a plain `enum`: recorded against `gemini-2.5-flash`, a tool declared this
    way was called with a value outside the options. So the options go back into one `enum`, and what each one
    means goes into the description, where the model still reads it.
    """
    options = cast(list[JsonSchema], schema.get('anyOf', []))
    if not options or not all(
        isinstance(option, dict)
        and len(cast(list[Any], option.get('enum', []))) == 1
        and option.keys() <= {'enum', 'type', 'description'}
        for option in options
    ):
        return
    types = {option.get('type') for option in options}
    if len(types) != 1 or 'enum' in schema or schema.get('type', next(iter(types))) != next(iter(types)):
        # Options of different types, a parent with its own `enum`, or a parent typed differently from its
        # options are not one described enum, and folding them would widen what the model may answer.
        return
    schema.pop('anyOf')
    schema['enum'] = [option['enum'][0] for option in options]
    if (type_ := types.pop()) is not None:
        schema['type'] = type_
    described = [f'{option["enum"][0]}: {option["description"]}' for option in options if option.get('description')]
    if described:
        schema['description'] = '\n'.join([*filter(None, [schema.get('description')]), *described])


def _iter_union_branches(union_node: JsonSchema) -> list[dict[str, Any]]:
    """Return dict branches under `oneOf` or `anyOf` on `union_node`."""
    result: list[dict[str, Any]] = []
    for key in ('oneOf', 'anyOf'):
        branches = union_node.get(key)
        if isinstance(branches, list):
            result.extend(
                cast('dict[str, Any]', branch) for branch in cast('list[Any]', branches) if isinstance(branch, dict)
            )
    return result


def _handle_discriminator(schema: JsonSchema, *, prefer_inlined_defs: bool) -> bool | None:
    """Strip `discriminator`, promote inline branches, and report whether `$ref` branches remain."""
    discriminator = schema.pop('discriminator', None)
    if not isinstance(discriminator, dict):
        return None
    prop_name = cast('dict[str, Any]', discriminator).get('propertyName')
    if not isinstance(prop_name, str):
        return None
    has_refs = False
    for branch in _iter_union_branches(schema):
        if '$ref' in branch:
            has_refs = True
        else:
            _promote_discriminator_property(branch, prop_name)
    if has_refs and not prefer_inlined_defs:
        schema['_pydantic_ai_discriminator_prop'] = prop_name
        return True
    return False


def _handle_discriminator_prop_name(schema: JsonSchema) -> str | None:
    prop_name = schema.pop('_pydantic_ai_discriminator_prop', None)
    return prop_name if isinstance(prop_name, str) else None


def _promote_discriminator_property(branch: dict[str, Any], property_name: str) -> None:
    """Require `property_name` and drop its `default` on a discriminated union branch."""
    properties = branch.get('properties')
    if not isinstance(properties, dict) or property_name not in properties:
        return
    prop_schema = cast('dict[str, Any]', properties)[property_name]
    if isinstance(prop_schema, dict):
        cast('dict[str, Any]', prop_schema).pop('default', None)
    required = branch.get('required')
    if isinstance(required, list):
        required_list = cast('list[str]', required)
        if property_name not in required_list:
            required_list.append(property_name)
    else:
        branch['required'] = [property_name]


def _collect_non_tagged_refs(root: JsonSchema, defs_dict: dict[str, Any], tagged_branch_ids: set[int]) -> set[str]:
    """Return `$defs` keys referenced outside recorded discriminated-union branches."""
    non_tagged_refs: set[str] = set()
    stack: list[Any] = [root, *defs_dict.values()]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            node_dict = cast('dict[str, Any]', node)
            if id(node_dict) not in tagged_branch_ids and isinstance(ref := node_dict.get('$ref'), str):
                non_tagged_refs.add(definition_key(ref, defs_dict))
            stack.extend(v for k, v in node_dict.items() if not (node_dict is root and k == '$defs'))
        elif isinstance(node, list):
            stack.extend(cast('list[Any]', node))
    return non_tagged_refs


def _unique_clone_key(defs_dict: dict[str, Any], def_key: str, prop_name: str) -> str:
    """Return an unused `$defs` key for a discriminator-promoted clone of `def_key`."""
    base = f'{def_key}_{prop_name}_required'
    clone_key = base
    suffix = 2
    while clone_key in defs_dict:
        clone_key = f'{base}_{suffix}'
        suffix += 1
    return clone_key


def _promote_tagged_union_defs(root: JsonSchema, tagged_unions: list[tuple[JsonSchema, str]]) -> None:
    """Promote discriminator properties onto `$defs` referenced by tagged unions, cloning shared defs."""
    defs = root.get('$defs')
    if not isinstance(defs, dict):
        return
    defs_dict = cast('dict[str, Any]', defs)

    tagged_branch_ids = {id(branch) for union_node, _ in tagged_unions for branch in _iter_union_branches(union_node)}
    non_tagged_refs = _collect_non_tagged_refs(root, defs_dict, tagged_branch_ids)

    promoted_clones: dict[tuple[str, str], str] = {}
    for union_node, prop_name in tagged_unions:
        for branch in _iter_union_branches(union_node):
            ref = branch.get('$ref')
            if not isinstance(ref, str):
                continue
            def_key = definition_key(ref, defs_dict)
            target = defs_dict.get(def_key)
            if not isinstance(target, dict):
                continue
            if def_key not in non_tagged_refs:
                _promote_discriminator_property(cast('dict[str, Any]', target), prop_name)
                continue
            clone_key = promoted_clones.get((def_key, prop_name))
            if clone_key is None:
                clone_key = _unique_clone_key(defs_dict, def_key, prop_name)
                cloned = deepcopy(cast('dict[str, Any]', target))
                _promote_discriminator_property(cloned, prop_name)
                defs_dict[clone_key] = cloned
                promoted_clones[(def_key, prop_name)] = clone_key
            branch['$ref'] = f'#/$defs/{clone_key}'

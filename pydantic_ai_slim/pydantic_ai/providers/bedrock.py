from __future__ import annotations as _annotations

import os
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, ClassVar, Literal, overload

from pydantic import SecretStr

from pydantic_ai import ModelProfile
from pydantic_ai._json_schema import (
    InlinedSchemaTooLargeError,
    JsonSchema,
    JsonSchemaTransformer,
    JsonSchemaTransformerWithOutputOverride,
    definition_key,
    definition_refs,
    merge_definition,
)
from pydantic_ai._utils import secret_value
from pydantic_ai.exceptions import UserError
from pydantic_ai.native_tools import CodeExecutionTool
from pydantic_ai.profiles import InlineDefsJsonSchemaTransformer, merge_profile
from pydantic_ai.profiles.amazon import amazon_model_profile
from pydantic_ai.profiles.anthropic import AnthropicModelProfile, anthropic_model_profile
from pydantic_ai.profiles.cohere import cohere_model_profile
from pydantic_ai.profiles.deepseek import deepseek_model_profile
from pydantic_ai.profiles.google import google_model_profile
from pydantic_ai.profiles.grok import grok_model_profile
from pydantic_ai.profiles.meta import meta_model_profile
from pydantic_ai.profiles.minimax import minimax_model_profile
from pydantic_ai.profiles.mistral import mistral_model_profile
from pydantic_ai.profiles.moonshotai import moonshotai_model_profile
from pydantic_ai.profiles.openai import (
    _GptOssInlineDefsJsonSchemaTransformer,  # pyright: ignore[reportPrivateUsage]
    openai_model_profile,
)
from pydantic_ai.profiles.qwen import qwen_model_profile
from pydantic_ai.profiles.zai import zai_model_profile
from pydantic_ai.providers import Provider
from pydantic_ai.providers._bedrock_model_names import (
    BEDROCK_GEO_PREFIXES as BEDROCK_GEO_PREFIXES,  # re-exported for backwards compatibility
    bedrock_claude_cache_retentions,
    bedrock_lacks_claude_structured_output,
    remove_bedrock_geo_prefix as remove_bedrock_geo_prefix,  # re-exported for backwards compatibility
    split_bedrock_model_id,
)

try:
    import boto3
    from botocore.client import BaseClient
    from botocore.config import Config
    from botocore.exceptions import NoRegionError
    from botocore.session import Session
    from botocore.tokens import FrozenAuthToken
except ImportError as _import_error:
    raise ImportError(
        'Please install the `boto3` package to use the Bedrock provider, '
        'you can use the `bedrock` optional group — `pip install "pydantic-ai-slim[bedrock]"`'
    ) from _import_error


# JSON Schema keys that Bedrock structured output rejects with a 400 under `strict=True`.
# Source: empirically verified against `us.anthropic.claude-sonnet-4-5` on 2026-05-19; AWS docs
# at https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html disagree in two
# places so the wire response is the source of truth:
#   - the doc lists string constraints (`minLength`, `maxLength`) as unsupported, but Bedrock
#     accepts them — do NOT add them here.
#   - the doc lists only `minimum`/`maximum`/`multipleOf` for numerical types, but Bedrock also
#     rejects `exclusiveMinimum`/`exclusiveMaximum` — those are stripped too.
# `array.minItems` is conditionally unsupported (Bedrock allows 0 or 1, rejects >1), so it's not
# in this mapping — handled inline in `transform()`.
# Repro: see `tests/providers/test_bedrock.py::test_bedrock_strict_unsupported_keys_*` cassettes.
# Tuples (not sets) — iteration order shapes the synthesized description string and is asserted
# by tests; keep the order matching the JSON Schema spec's listing of each keyword family.
_BEDROCK_STRICT_UNSUPPORTED_KEYS_BY_TYPE: dict[str, tuple[str, ...]] = {
    'number': ('minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum', 'multipleOf'),
    'integer': ('minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum', 'multipleOf'),
    'array': ('maxItems',),
}

# Bedrock rejects a `pattern` using lookaround or backreferences with a 400. Source: AWS docs at
# https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html, verified against
# `us.anthropic.claude-opus-4-7` and `qwen.qwen3-32b-v1:0` on 2026-10-29. Every escaped digit counts as a
# backreference, octal escapes and character classes included; `(?=` inside a character class is literal.
_REGEX_UNSUPPORTED_TOKENS = ('(?=', '(?!', '(?<=', '(?<!', '(?P=')


def _regex_contains_unsupported_syntax(pattern: str) -> bool:
    escaped = in_class = False
    for i, char in enumerate(pattern):
        if escaped:
            if char in '0123456789':
                return True
            escaped = False
        elif char == '\\':
            escaped = True
        elif in_class:
            in_class = char != ']'
        elif char == '[':
            in_class = True
        elif pattern.startswith(_REGEX_UNSUPPORTED_TOKENS, i):
            return True
    return False


@dataclass(init=False)
class BedrockJsonSchemaTransformer(JsonSchemaTransformer):
    """Transforms schemas to the subset supported by Bedrock structured outputs.

    The transformer is applied to Bedrock tool and output schemas during request
    customization. Strict-mode rewrites are applied when:
    - `NativeOutput` is used as the `output_type` of the Agent. `BedrockConverseModel`
      forces native output schemas to `strict=True` before request customization.
    - `strict=True` is set explicitly on a Tool.

    Like `AnthropicJsonSchemaTransformer`, Bedrock does not infer strict tool mode
    from `strict=None`. Strict tool definitions are opt-in: callers must set
    `strict=True` explicitly. This avoids silently changing large toolsets into
    strict toolsets, which can exceed Anthropic/Bedrock's 20 strict-tools-per-request
    limit, and avoids applying potentially lossy strict-mode schema rewrites unless
    requested.

    When `strict=True`, `additionalProperties: false` is injected on objects and keys
    Bedrock rejects are removed from the schema and re-emitted into the field's
    `description` so the model still has the hint.
    """

    _unsupported_keys_by_type: ClassVar[dict[str, tuple[str, ...]]] = _BEDROCK_STRICT_UNSUPPORTED_KEYS_BY_TYPE

    def walk(self) -> JsonSchema:
        schema = super().walk()

        # `_customize_tool_def()` and `_customize_output_object()` use this flag
        # to resolve `strict=None`. For Bedrock tools, strict mode is opt-in, so
        # only an explicit `strict=True` should resolve to strict-compatible.
        self.is_strict_compatible = self.strict is True

        return schema

    def transform(self, schema: JsonSchema) -> JsonSchema:
        schema.pop('title', None)
        schema.pop('$schema', None)

        if not self.strict:
            return schema

        schema_type = schema.get('type')

        if schema_type == 'object':
            schema['additionalProperties'] = False

        incompatible = self._strict_incompatible_keys(schema, schema_type)
        if incompatible:
            notes: list[str] = []
            for key, value in incompatible.items():
                schema.pop(key)
                notes.append(f'{key}={value}')
            notes_str = ', '.join(notes)
            desc = schema.get('description')
            schema['description'] = notes_str if not desc else f'{desc} ({notes_str})'

        return schema

    def _strict_incompatible_keys(self, schema: JsonSchema, schema_type: object) -> dict[str, object]:
        """The keys of `schema` that Bedrock rejects in strict mode, with their values."""
        incompatible: dict[str, object] = {}
        if isinstance(schema_type, str):
            for key in self._unsupported_keys_by_type.get(schema_type, ()):
                if key in schema:
                    incompatible[key] = schema[key]
            if schema_type == 'array' and schema.get('minItems', 0) > 1:
                incompatible['minItems'] = schema['minItems']
        pattern = schema.get('pattern')
        if isinstance(pattern, str) and _regex_contains_unsupported_syntax(pattern):
            incompatible['pattern'] = pattern
        return incompatible


class _BedrockJsonSchemaTransformerWithoutContains(BedrockJsonSchemaTransformer):
    # Claude, GLM, Qwen and Gemma reject `contains`; Ministral accepts it. Keep the fallback model-specific.
    # Verified on Bedrock us-east-1; see https://github.com/pydantic/pydantic-ai/issues/10713.
    _unsupported_keys_by_type: ClassVar[dict[str, tuple[str, ...]]] = {
        **_BEDROCK_STRICT_UNSUPPORTED_KEYS_BY_TYPE,
        'array': (*_BEDROCK_STRICT_UNSUPPORTED_KEYS_BY_TYPE['array'], 'contains'),
    }


class _BedrockAnthropicJsonSchemaTransformer(_BedrockJsonSchemaTransformerWithoutContains):
    def transform(self, schema: JsonSchema) -> JsonSchema:
        schema = super().transform(schema)
        schema_type = schema.get('type')
        # Claude also rejects contains on nullable array type lists; GLM, Qwen and Gemma accept it.
        # Keep the matching-type traversal boundary: the contains subschema is not walked here.
        if self.strict and isinstance(schema_type, list) and 'array' in schema_type and 'contains' in schema:
            note = f'contains={schema.pop("contains")}'
            description = schema.get('description')
            schema['description'] = note if not description else f'{description} ({note})'
        return schema


class _BedrockGlm53JsonSchemaTransformer(_BedrockJsonSchemaTransformerWithoutContains):
    # GLM-5.3 stringifies nested tool arguments whose schema is a `$ref` into `$defs`, so its schemas are inlined,
    # as `zai_model_profile` does. See https://github.com/pydantic/pydantic-ai/issues/10243.
    def __init__(self, schema: JsonSchema, *, strict: bool | None = None):
        super().__init__(schema, strict=strict, prefer_inlined_defs=True)


class _BedrockMiniMaxOutputJsonSchemaTransformer(BedrockJsonSchemaTransformer):
    # MiniMax stringifies nested tool arguments whose schema is a `$ref` into `$defs`, so its schemas are inlined,
    # as `minimax_model_profile` does. See https://github.com/pydantic/pydantic-ai/issues/12077.
    def __init__(self, schema: JsonSchema, *, strict: bool | None = None):
        super().__init__(schema, strict=strict, prefer_inlined_defs=True)


class _BedrockMiniMaxJsonSchemaTransformer(
    _BedrockMiniMaxOutputJsonSchemaTransformer, JsonSchemaTransformerWithOutputOverride
):
    # Bedrock accepts a recursive output schema with a root `$ref`, so only tool schemas get their root written back.
    output_object_transformer = _BedrockMiniMaxOutputJsonSchemaTransformer

    def walk(self) -> JsonSchema:
        schema = super().walk()
        # Bedrock rejects a tool schema without `type: 'object'` at its top level, and inlining leaves only `$defs` and
        # a root `$ref` there when a definition is recursive, so the root object is written back to the top level.
        # See https://github.com/pydantic/pydantic-ai/issues/21043.
        if schema.keys() == {'$defs', '$ref'}:
            defs: dict[str, JsonSchema] = schema['$defs']
            root_key = definition_key(schema['$ref'], defs)
            root = deepcopy(defs[root_key])
            # The definition stays when a `$ref` points at it or into it: the third `/` segment of
            # `#/$defs/<name>/...` is the definition's name.
            if not any(
                definition_key('#/$defs/' + ref.split('/')[2], defs) == root_key
                for definition in defs.values()
                for ref in definition_refs(definition)
            ):
                del defs[root_key]
            schema = {**root, '$defs': defs}
        self._write_out_top_level_refs(schema)
        return schema

    def _write_out_top_level_refs(self, schema: JsonSchema) -> None:
        """Write out the definition of each top-level property that is a `$ref`, or a union with one.

        Bedrock MiniMax returns such an argument as a JSON string. A `$ref` deeper down stays. See
        https://github.com/pydantic/pydantic-ai/issues/21070 and https://github.com/pydantic/pydantic-ai/issues/12077.
        """
        # A copy, as `_write_out_ref` drops the definitions too large to write out, which `schema` keeps.
        definitions: dict[str, JsonSchema] = dict(schema.get('$defs', {}))
        properties: dict[str, JsonSchema | bool] = schema.get('properties') or {}
        for name, prop in properties.items():
            if isinstance(prop, bool):
                continue
            self._write_out_union_member_refs(prop, definitions)
            properties[name] = self._write_out_ref(prop, definitions)

    def _write_out_union_member_refs(self, schema: JsonSchema, definitions: dict[str, JsonSchema]) -> None:
        """Write out the definition of each direct `anyOf` or `oneOf` member of `schema` that is a `$ref`."""
        for union_kind in ('anyOf', 'oneOf'):
            members: list[JsonSchema | bool] | None = schema.get(union_kind)
            if members is not None:
                schema[union_kind] = [
                    member if isinstance(member, bool) else self._write_out_ref(member, definitions)
                    for member in members
                ]

    def _write_out_ref(self, schema: JsonSchema, definitions: dict[str, JsonSchema]) -> JsonSchema:
        """`schema` with the object definition its `$ref` names written out in its place, or `schema` as it is.

        It is as it is too when the copy would pass the inlining size limit, so that the request is still sent. That
        definition is then dropped from `definitions`: the count only grows, so it would never fit later.
        """
        ref: str | None = schema.get('$ref')
        if ref is None or not ref.startswith('#/$defs/'):
            return schema
        name = definition_key(ref, definitions)
        definition = definitions.get(name)
        if definition is None or definition.get('type') != 'object':
            return schema
        try:
            self._inlined.add_copy(definition)
        except InlinedSchemaTooLargeError:
            del definitions[name]
            return schema
        return merge_definition(definition, {key: value for key, value in schema.items() if key != '$ref'})


class BedrockModelProfile(ModelProfile, total=False):
    """Profile for models used with BedrockModel.

    ALL FIELDS MUST BE `bedrock_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.
    """

    bedrock_supports_tool_choice: bool
    """Default: `False`."""
    bedrock_tool_result_format: Literal['text', 'json']
    """Default: `'text'`."""
    bedrock_send_back_thinking_parts: bool
    """Default: `False`."""
    bedrock_supports_prompt_caching: bool
    """Whether the model accepts message-turn `cachePoint`s and `CachePoint` markers, and by default instruction
    cache points too (see `bedrock_supports_instruction_caching`). Default: `False`."""
    bedrock_supports_tool_caching: bool
    """Default: `False`."""
    bedrock_supports_instruction_caching: bool
    """Whether the model accepts `cachePoint` blocks on system prompts / instruction parts, independent of
    message-turn checkpoints. Default: follows `bedrock_supports_prompt_caching`."""
    bedrock_supported_media_kinds_in_tool_returns: frozenset[Literal['image', 'document', 'video']]
    """Default: `frozenset({'image'})`."""
    bedrock_tool_result_colocatable_content: frozenset[Literal['text', 'image', 'document', 'video']]
    """Content-block kinds that this model accepts in the same user message as a `toolResult` block.

    pydantic-ai merges consecutive user turns into one Bedrock message, which can place a `toolResult`
    alongside a following turn's text/attachment. Some models reject that: Anthropic rejects documents
    and video next to a `toolResult`, while Llama and Mistral's Pixtral Large reject *any* content sharing the turn
    (the `toolResult` must be alone). When a merge would co-locate a `toolResult` with a kind not listed here,
    the adapter splits the turns and separates them with a synthetic assistant message (Bedrock re-merges
    consecutive same-role turns, so a bare split doesn't suffice). See https://github.com/pydantic/pydantic-ai/issues/6081.

    Default: all kinds (no restriction); the model receives merged turns unchanged.
    """
    bedrock_supports_leading_assistant_message: bool
    """Whether this model accepts a conversation that starts with an assistant message.

    Bedrock's Converse API requires that a conversation start with a user message for most model
    families (Amazon Nova, Meta Llama, Mistral's Pixtral Large, Cohere, AI21, Writer, ...), which reject a
    leading assistant turn with `"A conversation must start with a user message..."`. Anthropic, Qwen, Mistral
    Large 3 and Ministral 3 models accept a leading assistant turn, so for them we don't need to synthesize a
    placeholder user message when `message_history` starts with a `ModelResponse`.

    Verified against Bedrock `us-east-1` on 2026-07-03 (Mistral Large 3 and Ministral 3 on 2026-11-26).

    Default: `False` (strict — synthesize a leading user message when history starts with an
    assistant turn).
    """
    bedrock_supports_citations: bool
    """Whether this model returns citations for documents with citations enabled.

    Other models reject a request that enables citations (`"This model doesn't support citations."`), so
    [`citations`][pydantic_ai.settings.ModelSettings.citations] is ignored for them. Verified against
    Bedrock `us-east-1` on 2026-10-20: Claude models return citations; Amazon Nova, Meta Llama, Mistral Pixtral and
    DeepSeek reject the request.

    Default: `False`.
    """
    bedrock_supports_tool_result_status: bool
    """Whether this model accepts the `status` field on a `toolResult` block in Bedrock's Converse API.

    Most families accept (and pydantic-ai emits) `status: 'success'`/`'error'` on `toolResult` blocks, but
    Writer Palmyra rejects it (`"This model doesn't support the status field. Remove status and try again."`),
    so the field is omitted for it. Verified against Bedrock `us-east-1`.

    Default: `True`.
    """
    bedrock_supports_strict_tool_definition: bool
    """Whether this model accepts `strict: true` on `toolSpec` in Bedrock's Converse API.

    Tracked separately from `supports_json_schema_output` (which gates `NativeOutput` /
    `outputConfig`) because AWS could in principle ship a model that supports one without the
    other; today both features track the same per-model allowlist per the Bedrock structured-output
    docs: https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html.

    Default: `False`.
    """

    bedrock_thinking_variant: (
        Literal['anthropic', 'deepseek', 'openai', 'openai_responses', 'qwen', 'xai', 'zai', 'zai_effort'] | None
    )
    """Which thinking API shape to use for unified thinking translation.

    - `'anthropic'`: Uses `{'thinking': {'type': 'adaptive'}}` for 4.6+ models,
      or `{'thinking': {'type': 'enabled', 'budget_tokens': N}}` for older models.
    - `'deepseek'`: Uses `{'reasoning_effort': 'high'|'none'}`: `'high'` is the only level that turns reasoning on
      (e.g. DeepSeek V3.2)
    - `'openai'`: Uses `{'reasoning_effort': 'low'|'medium'|'high'}`
    - `'openai_responses'`: Uses `{'reasoning': {'effort': 'none'|'low'|'medium'|'high'|'xhigh'}}`, the Responses API
      shape that the OpenAI GPT-5.6 and GPT-6 models take on Converse.
    - `'qwen'`: Uses `{'reasoning_config': 'none'|'low'|'high'}`
    - `'xai'`: Uses `{'reasoning': {'effort': 'low'|'medium'|'high'|'xhigh'}}`
    - `'zai'`: Uses `{'reasoning_effort': 'high'|'none'}`: `'high'` is the only level that turns reasoning on
      (e.g. GLM-4.7, GLM-5)
    - `'zai_effort'`: Uses `{'reasoning_effort': 'low'|'medium'|'high'|'xhigh'|'max'}`, for GLM models that always
      reason and take an effort level (e.g. GLM-5.3)
    - `None`: No unified thinking support.

    Default: `None`.
    """

    bedrock_supports_adaptive_thinking: bool
    """Whether this model accepts `{'thinking': {'type': 'adaptive'}}` (Haiku 5.5, Sonnet 4.6+, Opus 4.6+).

    Only meaningful for the `'anthropic'` variant. When False, the variant falls back to
    `{'type': 'enabled', 'budget_tokens': N}` for pre-4.6 models.

    Default: `False`.
    """

    bedrock_supports_effort: bool
    """Whether this model emits `output_config.effort` on Bedrock Converse (Haiku 5.5, Sonnet 4.6+, Opus 4.6+).

    Only meaningful for the `'anthropic'` variant AND only honored alongside
    `bedrock_supports_adaptive_thinking=True`. Bedrock has not been verified to accept
    `output_config.effort` on the legacy `{'type': 'enabled', 'budget_tokens': N}` path
    (e.g. Opus 4.5), so the translator skips it there even though the direct Anthropic
    API accepts it. Effort lives at `additionalModelRequestFields.output_config.effort`
    (a sibling of `thinking`, not inside it).

    Default: `False`.
    """

    bedrock_top_k_variant: Literal['anthropic', 'nova'] | None
    """How the unified `top_k` setting is placed in `additionalModelRequestFields`.

    Bedrock's Converse `inferenceConfig` has no `topK` field, so `top_k` must travel in the
    model-specific `additionalModelRequestFields` blob, where the shape differs per family
    (and Bedrock 400s on an unrecognized key rather than ignoring it):

    - `'anthropic'`: flat `{'top_k': N}`
    - `'nova'`: nested `{'inferenceConfig': {'topK': N}}`
    - `None`: `top_k` is silently dropped (Llama/Mistral/DeepSeek/Jamba don't accept it on
      Converse; Cohere's `k` and Qwen's key are unverified on Converse, so they stay here too).
    """

    bedrock_tool_choice_none_variant: Literal['anthropic'] | None
    """How `tool_choice='none'` is sent once the history has a tool call.

    Converse's `toolChoice` has no `none` mode, so the tools are dropped from the request instead. Converse rejects
    `toolUse`/`toolResult` blocks without a `toolConfig`, though, so once the history has them the tools are kept:

    - `'anthropic'`: `toolChoice` is omitted and `{'tool_choice': {'type': 'none'}}` is sent in
      `additionalModelRequestFields`. Bedrock 400s when this is combined with a Converse `toolChoice`.
    - `None`: no native `none` exists, so `toolChoice` is omitted and the model can still call the tools.

    Default: `None`.
    """

    bedrock_document_cache_point_variant: Literal['anthropic'] | None
    """Where a cache point goes when the message ends with documents.

    Bedrock rejects a `cachePoint` directly after some document blocks, so it can't always go at the end:

    - `'anthropic'`: a `cachePoint` may follow a PDF or a document with citations on, so it's appended, for a
      `CachePoint` too. Bedrock renders documents of every other format as text, moves them to the front of the message unless a `cachePoint`
      precedes them, and rejects a `cachePoint` after them. When the message has no earlier `cachePoint`, an
      automatic `bedrock_cache_messages` cache point goes at the end, with such trailing documents moved ahead of
      the block before them, unless that's a PDF or a document with citations on: the rendered prompt is unchanged, and matches the next request's,
      which no longer has this `cachePoint`, so that request reads the cache.
    - `None`: the `cachePoint` goes before the trailing documents and videos.

    Default: `None`.
    """

    bedrock_disallows_sampling_settings: bool
    """Whether Converse rejects `temperature`, `top_p` and `top_k` for this model. Default: `False`.

    When set, `BedrockConverseModel` drops these settings with a warning instead of sending them.
    """

    bedrock_supports_stop_sequences: bool
    """Whether Converse accepts `stopSequences` for this model. Default: `True`.

    When `False`, `BedrockConverseModel` drops `stop_sequences` with an `UnsupportedSettingWarning` instead of sending
    it, as Converse rejects it with a 400.
    """

    bedrock_supported_on_converse: bool
    """Whether this model is served by the Bedrock Converse API. Default: `True`.

    Set to `False` for models that Bedrock serves only through the Mantle OpenAI-compatible API (today,
    the proprietary OpenAI GPT models not allowlisted in `bedrock_openai_model_profile`);
    `BedrockConverseModel` raises at construction so the user gets an actionable pointer to
    `BedrockMantleProvider` instead of an opaque Converse error at request time.
    """


def bedrock_anthropic_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for an Anthropic model used via Bedrock."""
    downstream = anthropic_model_profile(model_name)
    supports_adaptive = bool((downstream or {}).get('anthropic_supports_adaptive_thinking', False))
    # Bedrock only honors effort inside the adaptive branch of `_build_additional_model_request_fields`, so don't claim
    # support for non-adaptive models (e.g. Opus 4.5) even when the direct Anthropic API supports it.
    supports_effort = supports_adaptive and bool((downstream or {}).get('anthropic_supports_effort', False))
    profile = merge_profile(
        BedrockModelProfile(
            bedrock_supports_tool_choice=True,
            bedrock_send_back_thinking_parts=True,
            bedrock_supports_prompt_caching=True,
            bedrock_supports_tool_caching=True,
            supports_cache=True,
            # AWS grants the 1-hour cache TTL to only a subset of Claude models.
            supported_cache_retentions=bedrock_claude_cache_retentions(model_name),
            bedrock_supported_media_kinds_in_tool_returns=frozenset({'image', 'document'}),
            # Anthropic on Bedrock rejects a `toolResult` co-located with a document or video block, but
            # accepts text and images alongside it. See https://github.com/pydantic/pydantic-ai/issues/6081.
            bedrock_tool_result_colocatable_content=frozenset({'text', 'image'}),
            bedrock_supports_leading_assistant_message=True,
            bedrock_supports_citations=True,
            bedrock_thinking_variant='anthropic',
            bedrock_supports_adaptive_thinking=supports_adaptive,
            bedrock_supports_effort=supports_effort,
            bedrock_top_k_variant='anthropic',
            bedrock_tool_choice_none_variant='anthropic',
            bedrock_document_cache_point_variant='anthropic',
        ),
        _strip_builtin_tools(downstream),
    )
    supports_structured_output = profile.get(
        'supports_json_schema_output', False
    ) and not bedrock_lacks_claude_structured_output(model_name)
    return merge_profile(
        profile,
        BedrockModelProfile(
            json_schema_transformer=(
                _BedrockAnthropicJsonSchemaTransformer if supports_structured_output else BedrockJsonSchemaTransformer
            ),
            supports_json_schema_output=supports_structured_output,
            bedrock_supports_strict_tool_definition=supports_structured_output,
        ),
        # Converse compiles Claude's strict schemas with Anthropic's limits, verified live.
        AnthropicModelProfile(anthropic_enforces_strict_schema_limits=True),
    )


def bedrock_amazon_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for an Amazon model used via Bedrock."""
    profile = _strip_builtin_tools(amazon_model_profile(model_name))
    if model_name == 'ergo-1.0':
        # Ergo accepts numeric and array bounds in native output schemas on Converse. Prompt caching covers the
        # system prompt only. AWS documents checkpoints on `system` and `tools` and a 30-minute TTL
        # (https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html,
        # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html). Live Converse
        # calls on 2026-12-21 (https://github.com/pydantic/pydantic-ai/issues/19018):
        # - `global.amazon.ergo-1.0` and `us.amazon.ergo-1.0` accept a system `cachePoint` without a `ttl`.
        #   `usage` doesn't report the TTL; a read 9 minutes later still hit.
        # - `global.amazon.ergo-1.0` rejects a system `ttl` of `'5m'` or `'1h'` ("Extended TTL prompt caching
        #   is only supported for Anthropic models") and any `cachePoint` on tools ("This model doesn't
        #   support the cachePoint field"). `us.amazon.ergo-1.0` wasn't called with either.
        # Message checkpoints and `CachePoint` markers stay off: AWS doesn't list them for Ergo, and nobody
        # has tried them.
        return merge_profile(
            profile,
            ModelProfile(
                supports_json_schema_output=True,
                supports_cache=True,
                default_cache_retention=timedelta(minutes=30),
            ),
            BedrockModelProfile(bedrock_supports_instruction_caching=True),
        )

    if 'nova' in model_name:
        # Bedrock-specific overrides apply on top of the upstream Amazon profile.
        # Nova is intentionally left at the default `bedrock_supported_media_kinds_in_tool_returns`
        # (`frozenset({'image'})`): inside a `toolResult` it accepts images and text-based documents
        # (csv/txt) but rejects binary documents (pdf/docx). That constraint is document-format-dependent,
        # which this kind-based flag can't express, so a format-aware fix is out of scope here.
        profile = merge_profile(
            profile,
            BedrockModelProfile(
                bedrock_supports_tool_choice=True,
                bedrock_supports_prompt_caching=True,
                supports_cache=True,
                supported_cache_retentions=('5m',),
                bedrock_top_k_variant='nova',
            ),
        )

    if 'nova-2' in model_name:
        profile = merge_profile(profile, ModelProfile(supported_native_tools=frozenset({CodeExecutionTool})))

    return profile


def bedrock_deepseek_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a DeepSeek model used via Bedrock."""
    profile = deepseek_model_profile(model_name)
    if 'r1' in model_name:
        # Bedrock-specific override applies on top of the upstream DeepSeek profile.
        return merge_profile(profile, BedrockModelProfile(bedrock_send_back_thinking_parts=True))
    if model_name == 'v3.2':
        # Bedrock's id doesn't match the native DeepSeek names, and V3.2 only reasons with `reasoning_effort='high'`.
        # It also sends an object argument whose schema is a `$ref` as a JSON string, which fails validation, so tool
        # schemas go inline (https://github.com/pydantic/pydantic-ai/issues/12273).
        return merge_profile(
            profile,
            BedrockModelProfile(
                supports_thinking=True,
                bedrock_thinking_variant='deepseek',
                bedrock_supports_stop_sequences=False,
                json_schema_transformer=InlineDefsJsonSchemaTransformer,
            ),
        )
    return profile  # pragma: no cover


def bedrock_meta_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a Meta Llama model used via Bedrock."""
    return merge_profile(
        _strip_builtin_tools(meta_model_profile(model_name)),
        BedrockModelProfile(
            # Llama on Bedrock requires a `toolResult` to be alone in its user message; it rejects
            # any co-located text or attachment block. See https://github.com/pydantic/pydantic-ai/issues/6081.
            bedrock_tool_result_colocatable_content=frozenset(),
            # Llama on Bedrock accepts both images and documents inside a `toolResult`'s content; it has
            # no video support. Verified live against `us.meta.llama4-maverick-17b-instruct-v1:0`.
            # This applies family-wide, but the flag only matters when a tool return actually carries that
            # media kind: text-only members (e.g. Llama 3) don't receive documents/images in practice, and
            # if one ever did, the pre-existing sibling-split fallback failed for them too (they can't read
            # it either way), so reflecting the multimodal variant's capability here is no regression.
            bedrock_supported_media_kinds_in_tool_returns=frozenset({'image', 'document'}),
        ),
    )


def bedrock_mistral_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a Mistral model used via Bedrock."""
    models_that_support_structured_output = ('magistral-small', 'ministral-3', 'mistral-large-3', 'voxtral')
    supports_structured_output = model_name.startswith(models_that_support_structured_output)
    models_that_reject_stop_sequences = ('devstral', 'magistral', 'ministral-3', 'mistral-large-3', 'voxtral')
    # Mistral Large 3 and Ministral 3 accept a leading assistant turn, and text or an image in the same user message
    # as a `toolResult`; Pixtral Large rejects both. Verified live against `mistral.mistral-large-3-675b-instruct` and
    # `mistral.ministral-3-{3b,8b,14b}-instruct` in Bedrock `us-east-1` on 2026-11-26. Other members keep the strict
    # defaults until they're verified.
    is_mistral_3 = model_name.startswith(('mistral-large-3', 'ministral-3'))
    return merge_profile(
        _strip_builtin_tools(mistral_model_profile(model_name)),
        BedrockModelProfile(
            bedrock_tool_result_format='json',
            bedrock_supports_stop_sequences=not model_name.startswith(models_that_reject_stop_sequences),
            json_schema_transformer=BedrockJsonSchemaTransformer,
            supports_json_schema_output=supports_structured_output,
            bedrock_supports_strict_tool_definition=supports_structured_output,
            # Other Mistral models on Bedrock (e.g. Pixtral Large) require a `toolResult` to be alone in its user
            # message and reject any co-located text or attachment block. See https://github.com/pydantic/pydantic-ai/issues/6081.
            bedrock_tool_result_colocatable_content=frozenset({'text', 'image'}) if is_mistral_3 else frozenset(),
            bedrock_supports_leading_assistant_message=is_mistral_3,
            # Mistral (pixtral) on Bedrock accepts documents inside a `toolResult`'s content but rejects
            # images there — even though it accepts images in a plain user message — and has no video
            # support. Verified live against `us.mistral.pixtral-large-2502-v1:0`. Applies family-wide, but
            # the flag only matters when a tool return actually carries a document: text-only members (e.g.
            # `mistral-large-2407`) don't receive documents in practice, and if one ever did, the
            # pre-existing sibling-split fallback failed for them too, so this is no regression.
            bedrock_supported_media_kinds_in_tool_returns=frozenset({'document'}),
        ),
    )


def bedrock_qwen_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a Qwen model used via Bedrock."""
    models_that_support_structured_output = ('qwen3',)
    supports_structured_output = model_name.startswith(models_that_support_structured_output)
    # Converse takes `reasoning_config` as `none`, `low`, `medium`, or `high`, and Qwen3 reasons only when asked to, so
    # thinking can be turned off. Qwen3-Coder returns no reasoning at any level.
    supports_reasoning = ('qwq' in model_name or 'qwen3' in model_name) and 'qwen3-coder' not in model_name
    return merge_profile(
        _strip_builtin_tools(qwen_model_profile(model_name)),
        BedrockModelProfile(
            bedrock_supports_leading_assistant_message=True,
            bedrock_thinking_variant='qwen',
            bedrock_supports_stop_sequences=False,
            supports_thinking=supports_reasoning,
            json_schema_transformer=(
                _BedrockJsonSchemaTransformerWithoutContains
                if supports_structured_output
                else BedrockJsonSchemaTransformer
            ),
            supports_json_schema_output=supports_structured_output,
            bedrock_supports_strict_tool_definition=supports_structured_output,
            # Bedrock Converse API doesn't support JSON object mode
            supports_json_object_output=False,
            # Qwen (qwen3-vl) on Bedrock rejects every media kind inside a `toolResult`'s content — it
            # has no document support and rejects images there too. Verified live against
            # `us.qwen.qwen3-vl-235b-a22b-instruct-v1:0`.
            bedrock_supported_media_kinds_in_tool_returns=frozenset(),
        ),
    )


def bedrock_google_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a Google model used via Bedrock."""
    models_that_support_structured_output = ('gemma-3-12b-it', 'gemma-3-27b-it')
    supports_structured_output = model_name.startswith(models_that_support_structured_output)
    return merge_profile(
        _strip_builtin_tools(google_model_profile(model_name)),
        BedrockModelProfile(
            json_schema_transformer=(
                _BedrockJsonSchemaTransformerWithoutContains
                if supports_structured_output
                else BedrockJsonSchemaTransformer
            ),
            supports_json_schema_output=supports_structured_output,
            bedrock_supports_strict_tool_definition=supports_structured_output,
            # Bedrock Converse API doesn't support JSON object mode
            supports_json_object_output=False,
            # Bedrock Converse API doesn't support tool return schemas natively
            supports_tool_return_schema=False,
            bedrock_supports_stop_sequences=False,
        ),
    )


def bedrock_zai_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a Z.AI (Zhipu) GLM model used via Bedrock."""
    # GLM-5.3 always reasons and takes every effort level from `low` to `max` on Converse; earlier GLM models only
    # reason with `'high'`.
    is_glm_5_3 = model_name.startswith('glm-5.3')
    thinking_variant: Literal['zai', 'zai_effort'] = 'zai_effort' if is_glm_5_3 else 'zai'
    return merge_profile(
        _strip_builtin_tools(zai_model_profile(model_name)),
        BedrockModelProfile(
            bedrock_supports_tool_choice=True,
            bedrock_supports_stop_sequences=False,
            bedrock_supports_leading_assistant_message=True,
            json_schema_transformer=(
                _BedrockGlm53JsonSchemaTransformer if is_glm_5_3 else _BedrockJsonSchemaTransformerWithoutContains
            ),
            supports_json_schema_output=True,
            bedrock_supports_strict_tool_definition=True,
            bedrock_thinking_variant=thinking_variant,
        ),
    )


def bedrock_moonshotai_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a Moonshot AI Kimi model used via Bedrock.

    Registered for both the `moonshot.` and `moonshotai.` Bedrock provider prefixes.
    """
    return merge_profile(
        _strip_builtin_tools(moonshotai_model_profile(model_name)),
        BedrockModelProfile(
            bedrock_supports_tool_choice=True,
            bedrock_supports_stop_sequences=False,
            bedrock_supports_leading_assistant_message=True,
            json_schema_transformer=BedrockJsonSchemaTransformer,
            supports_json_schema_output=True,
            bedrock_supports_strict_tool_definition=True,
            # Kimi (kimi-k2.5) accepts an image in a plain user message but rejects any media inside a
            # `toolResult`'s content (both images and documents), so multimodal tool returns are delivered
            # as a following user message instead. Verified live against `moonshotai.kimi-k2.5`.
            bedrock_supported_media_kinds_in_tool_returns=frozenset(),
        ),
    )


def bedrock_xai_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for an xAI Grok model used via Bedrock Converse."""
    # Grok on Converse always reasons: `additionalModelRequestFields.reasoning.effort` takes `low`, `medium`,
    # `high`, or `xhigh` (the default is `low` on 4.6 and `high` on 4.7), and no value turns reasoning off.
    # Structured output (`outputConfig`) is listed as "Not Supported" on the Grok 4.6 model card, so the
    # upstream Grok profile's `supports_json_schema_output`/`supports_json_object_output` are turned off. The
    # Grok 4.7 card lists it as supported, but it stays off there too until it's verified on Converse.
    # Converse rejects `temperature`, `topP` and `top_k` on Grok 4.6 with a `ValidationException`, and 4.7 is
    # assumed to match, so they're dropped.
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-xai-grok-4-6.html
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-xai-grok-4-7.html
    return merge_profile(
        _strip_builtin_tools(grok_model_profile(model_name)),
        BedrockModelProfile(
            bedrock_supports_tool_choice=True,
            bedrock_thinking_variant='xai',
            bedrock_disallows_sampling_settings=True,
            bedrock_supports_stop_sequences=False,
            supports_thinking=True,
            thinking_always_enabled=True,
            supports_json_schema_output=False,
            supports_json_object_output=False,
        ),
    )


# NVIDIA and Writer don't have non-Bedrock provider modules in `pydantic_ai/profiles/`, so these profile
# fns build a `BedrockModelProfile` from scratch instead of composing with an upstream profile. OpenAI is
# handled separately because Converse support differs between its model families.


def bedrock_writer_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a Writer Palmyra model used via Bedrock."""
    return BedrockModelProfile(
        supported_native_tools=frozenset(),
        json_schema_transformer=BedrockJsonSchemaTransformer,
        # Writer Palmyra on Bedrock requires a `toolResult` to be alone in its user message; it rejects
        # any co-located text or attachment block (like Llama and Mistral). Verified live against
        # `writer.palmyra-x4-v1:0` and `writer.palmyra-x5-v1:0`. See https://github.com/pydantic/pydantic-ai/issues/6081.
        bedrock_tool_result_colocatable_content=frozenset(),
        # Writer Palmyra also rejects the `status` field on a `toolResult` block, unlike every other family.
        bedrock_supports_tool_result_status=False,
        bedrock_supports_stop_sequences=not model_name.startswith('palmyra-vision'),
    )


def bedrock_minimax_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for a MiniMax model used via Bedrock."""
    models_that_support_structured_output = ('minimax-m2',)
    supports_structured_output = model_name.startswith(models_that_support_structured_output)
    family_profile = minimax_model_profile(model_name)
    return merge_profile(
        family_profile,
        BedrockModelProfile(
            supported_native_tools=frozenset(),
            bedrock_supports_stop_sequences=False,
            json_schema_transformer=(
                _BedrockMiniMaxJsonSchemaTransformer if family_profile is not None else BedrockJsonSchemaTransformer
            ),
            supports_json_schema_output=supports_structured_output,
            bedrock_supports_strict_tool_definition=supports_structured_output,
        ),
    )


def bedrock_nvidia_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for an NVIDIA model used via Bedrock."""
    models_that_support_structured_output = ('nemotron-nano',)
    supports_structured_output = model_name.startswith(models_that_support_structured_output)
    return BedrockModelProfile(
        supported_native_tools=frozenset(),
        bedrock_supports_stop_sequences=False,
        json_schema_transformer=BedrockJsonSchemaTransformer,
        supports_json_schema_output=supports_structured_output,
        bedrock_supports_strict_tool_definition=supports_structured_output,
    )


_BEDROCK_OPENAI_30_MINUTE_CACHE_MODELS = frozenset(
    {
        'gpt-5.6-sol',
        'gpt-5.6-terra',
        'gpt-5.6-luna',
        'gpt-6-sol',
        'gpt-6-luna',
        'gpt-6-astra',
        'gpt-6.1-sol',
        'gpt-6.1-terra',
        'gpt-6.2-sol',
        'gpt-6.2-astra',
        'gpt-6.3-astra',
    }
)


def bedrock_openai_model_profile(model_name: str) -> ModelProfile | None:
    """Get the model profile for an OpenAI model used via Bedrock Converse."""
    # Exact names, not prefixes: GPT-5.6 Cyber is Mantle-only, unlike Sol/Luna/Terra.
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-56-sol.html
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-astra.html
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-sol.html
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-terra.html
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-2-sol.html
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-2-astra.html
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-3-astra.html
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-sol.html
    # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-luna.html
    if model_name in {
        'gpt-5.6-sol',
        'gpt-5.6-luna',
        'gpt-5.6-terra',
        'gpt-6-sol',
        'gpt-6-luna',
        'gpt-6-astra',
        'gpt-6.1-sol',
        'gpt-6.1-terra',
        'gpt-6.2-sol',
        'gpt-6.2-astra',
        'gpt-6.3-astra',
    }:
        # Converse rejects `temperature`, `top_p` and `top_k` for these. Reasoning effort takes the Responses API
        # shape, `{'reasoning': {'effort': ...}}`: Converse rejects the flat `reasoning_effort` that gpt-oss takes as an
        # unknown parameter. Which models can turn reasoning off follows the OpenAI profile (GPT-6 Astra, GPT-6.1 Sol,
        # GPT-6.2 Sol/Astra and GPT-6.3 Astra reject `effort='none'` here too, verified with live requests). Converse has no
        # mid-conversation system role, so the `<system>` blocks follow the OpenAI profile too: sealed on GPT-6.1 Sol.
        openai_profile = openai_model_profile(model_name)
        profile = BedrockModelProfile(
            # All eleven accept a forced `toolChoice`, but in live runs forcing made GPT-5.6 Terra (at low and high
            # reasoning effort) and GPT-6 Luna (at low effort) answer wrong more often, and GPT-5.6 Luna take extra
            # requests to finish runs with both function tools and an output tool, so those three don't force tool
            # use. See https://github.com/pydantic/pydantic-ai/issues/15360.
            bedrock_supports_tool_choice=model_name not in {'gpt-5.6-terra', 'gpt-5.6-luna', 'gpt-6-luna'},
            bedrock_disallows_sampling_settings=True,
            bedrock_supports_stop_sequences=False,
            bedrock_thinking_variant='openai_responses',
            supports_thinking=True,
            thinking_always_enabled=openai_profile.get('thinking_always_enabled', False),
            # Their model cards say Converse rejects `document` blocks and an `image` inside a `toolResult` for these,
            # so a tool's image goes in the following user content and a tool's document becomes a note.
            bedrock_supported_media_kinds_in_tool_returns=frozenset(),
            supports_document_input=False,
        )
        if openai_profile.get('needs_sealed_system_blocks', False):
            profile['needs_sealed_system_blocks'] = True
        return profile
    # Keep other proprietary GPT models gated until their Converse support is confirmed.
    if not model_name.startswith('gpt-oss'):
        return BedrockModelProfile(bedrock_supported_on_converse=False)
    # Converse rejects `reasoning_effort='none'`, so gpt-oss can't turn reasoning off.
    return BedrockModelProfile(
        # gpt-oss doesn't see a tool schema's `$defs`, as on every other host (see `openai_model_profile`).
        json_schema_transformer=_GptOssInlineDefsJsonSchemaTransformer,
        bedrock_thinking_variant='openai',
        bedrock_supports_stop_sequences=False,
        supports_thinking=True,
        thinking_always_enabled=True,
        # The family's default, which this profile doesn't otherwise build on: Converse has no mid-conversation
        # system role, so gpt-oss gets `<system>` blocks here.
        default_framing_announcement=openai_model_profile(model_name).get(
            'default_framing_announcement', 'when_needed'
        ),
    )


def _strip_builtin_tools(profile: ModelProfile | None) -> ModelProfile:
    return merge_profile(profile, ModelProfile(supported_native_tools=frozenset()))


class BedrockProvider(Provider[BaseClient]):
    """Provider for AWS Bedrock."""

    @property
    def name(self) -> str:
        return 'bedrock'

    @property
    def canonical_system(self) -> str:
        # Fixed, so a subclass that only renames itself keeps sharing signed reasoning. `BedrockConverseModel`
        # reports `'anthropic'` for Claude models instead, whose thinking signatures the Anthropic API verifies.
        return 'bedrock'

    @property
    def base_url(self) -> str:
        return self._client.meta.endpoint_url

    @property
    def client(self) -> BaseClient:
        """The boto3 client used to make requests to the Bedrock API."""
        return self._client

    @client.setter
    def client(self, client: BaseClient) -> None:
        """Replace the underlying boto3 client.

        Useful for rotating short-lived credentials (e.g. temporary STS credentials) in a long-running service:
        construct a fresh `bedrock-runtime` client and assign it here, and every [`BedrockConverseModel`]
        [pydantic_ai.models.bedrock.BedrockConverseModel] using this provider will pick it up.
        """
        self._client = client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        provider_to_profile: dict[str, Callable[[str], ModelProfile | None]] = {
            'anthropic': lambda model_name: merge_profile(
                bedrock_anthropic_model_profile(model_name),
                # Bedrock's Claude model cards document a 5-minute TTL; some models accept a 1-hour
                # `cachePoint` TTL, which `prompt_cache_outlook` detects in message history.
                # https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
                ModelProfile(default_cache_retention=timedelta(minutes=5)),
            ),
            'mistral': bedrock_mistral_model_profile,
            'cohere': lambda model_name: _strip_builtin_tools(cohere_model_profile(model_name)),
            'amazon': bedrock_amazon_model_profile,
            'meta': bedrock_meta_model_profile,
            'deepseek': lambda model_name: _strip_builtin_tools(bedrock_deepseek_model_profile(model_name)),
            'openai': lambda model_name: merge_profile(
                bedrock_openai_model_profile(model_name),
                # Bedrock documents a 30-minute minimum TTL for these: GPT-6.1 Terra's, GPT-6.2 Sol's, GPT-6.2
                # Astra's and GPT-6.3 Astra's are stated on their model cards, which the prompt-caching page defers to for TTL, and the
                # others' in the page's table. Other OpenAI models get automatic caching with no documented retention.
                # https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
                # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-terra.html
                # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-2-sol.html
                # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-2-astra.html
                # https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-3-astra.html
                ModelProfile(default_cache_retention=timedelta(minutes=30))
                if model_name in _BEDROCK_OPENAI_30_MINUTE_CACHE_MODELS
                else None,
            ),
            'qwen': bedrock_qwen_model_profile,
            'google': bedrock_google_model_profile,
            'minimax': bedrock_minimax_model_profile,
            'nvidia': bedrock_nvidia_model_profile,
            'writer': bedrock_writer_model_profile,
            'zai': bedrock_zai_model_profile,
            # Moonshot AI's Kimi models ship under both provider prefixes on Bedrock.
            'moonshot': bedrock_moonshotai_model_profile,
            'moonshotai': bedrock_moonshotai_model_profile,
            'xai': bedrock_xai_model_profile,
        }

        # Bedrock model IDs are `<provider>.<model-name>-v<n>(:<m>)?`, optionally with a
        # cross-region inference geo prefix (e.g. `us.anthropic.claude-haiku-4-5-20251001-v1:0`).
        provider, model_name = split_bedrock_model_id(model_name)
        if provider in provider_to_profile:
            profile = provider_to_profile[provider](model_name)
            if provider == 'amazon':
                # `amazon_model_profile` reports video for the Nova models that take it.
                return profile
            # Converse takes the `video` content block only on Amazon Nova, whatever the family's own profile
            # says, so a video becomes a note rather than being rejected. Verified live (2026-10, us-east-1 and
            # us-west-2): Claude, Llama 4 Maverick, Pixtral Large and the natively video-capable Qwen3-VL
            # (`qwen.qwen3-vl-235b-a22b`), Kimi K2.5 and K3 (`moonshotai.kimi-k2.5`, `us.moonshotai.kimi-k3`) and
            # Nemotron Nano 12B v2 VL (`nvidia.nemotron-nano-12b-v2`) all answer "This model doesn't support the
            # video content block", while Nova Lite describes the video. A family added to the table above gets
            # this too.
            return merge_profile(profile, ModelProfile(supports_video_input=False))

        return None

    @overload
    def __init__(self, *, bedrock_client: BaseClient) -> None: ...

    @overload
    def __init__(
        self,
        *,
        api_key: str | SecretStr,
        base_url: str | None = None,
        region_name: str | None = None,
        profile_name: str | None = None,
        aws_read_timeout: float | None = None,
        aws_connect_timeout: float | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        *,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | SecretStr | None = None,
        aws_session_token: str | SecretStr | None = None,
        base_url: str | None = None,
        region_name: str | None = None,
        profile_name: str | None = None,
        aws_read_timeout: float | None = None,
        aws_connect_timeout: float | None = None,
    ) -> None: ...

    def __init__(
        self,
        *,
        bedrock_client: BaseClient | None = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | SecretStr | None = None,
        aws_session_token: str | SecretStr | None = None,
        base_url: str | None = None,
        region_name: str | None = None,
        profile_name: str | None = None,
        api_key: str | SecretStr | None = None,
        aws_read_timeout: float | None = None,
        aws_connect_timeout: float | None = None,
    ) -> None:
        """Initialize the Bedrock provider.

        Args:
            bedrock_client: A boto3 client for Bedrock Runtime. If provided, other arguments are ignored.
            aws_access_key_id: The AWS access key ID. If not set, the `AWS_ACCESS_KEY_ID` environment variable will be used if available.
            aws_secret_access_key: The AWS secret access key. If not set, the `AWS_SECRET_ACCESS_KEY` environment variable will be used if available.
            aws_session_token: The AWS session token. If not set, the `AWS_SESSION_TOKEN` environment variable will be used if available.
            api_key: The API key for Bedrock client. Can be used instead of `aws_access_key_id`, `aws_secret_access_key`, and `aws_session_token`. If not set, the `AWS_BEARER_TOKEN_BEDROCK` environment variable will be used if available.
            base_url: The base URL for the Bedrock client.
            region_name: The AWS region name. If not set, the `AWS_DEFAULT_REGION` environment variable will be used if available.
            profile_name: The AWS profile name.
            aws_read_timeout: The read timeout for Bedrock client. `0` is treated as unset: `AWS_READ_TIMEOUT` is used, or 300 seconds.
            aws_connect_timeout: The connect timeout for Bedrock client. `0` is treated as unset: `AWS_CONNECT_TIMEOUT` is used, or 60 seconds.
        """
        aws_secret_access_key = secret_value(aws_secret_access_key)
        aws_session_token = secret_value(aws_session_token)
        api_key = secret_value(api_key)
        if bedrock_client is not None:
            self._client = bedrock_client
        else:
            read_timeout = aws_read_timeout or float(os.getenv('AWS_READ_TIMEOUT', 300))
            connect_timeout = aws_connect_timeout or float(os.getenv('AWS_CONNECT_TIMEOUT', 60))
            config: dict[str, Any] = {
                'read_timeout': read_timeout,
                'connect_timeout': connect_timeout,
            }
            api_key = api_key or os.getenv('AWS_BEARER_TOKEN_BEDROCK')
            try:
                if api_key is not None:
                    session = boto3.Session(
                        botocore_session=_BearerTokenSession(api_key),
                        region_name=region_name,
                        profile_name=profile_name,
                    )
                    config['signature_version'] = 'bearer'
                else:  # pragma: lax no cover
                    session = boto3.Session(
                        aws_access_key_id=aws_access_key_id,
                        aws_secret_access_key=aws_secret_access_key,
                        aws_session_token=aws_session_token,
                        region_name=region_name,
                        profile_name=profile_name,
                    )
                self._client = session.client(  # type: ignore[reportUnknownMemberType]
                    'bedrock-runtime',
                    config=Config(**config),
                    endpoint_url=base_url,
                )
            except NoRegionError as exc:  # pragma: no cover
                raise UserError('You must provide a `region_name` or a boto3 client for Bedrock Runtime.') from exc


class _BearerTokenSession(Session):
    def __init__(self, token: str):
        super().__init__()
        self.token = token

    def get_auth_token(self, **_kwargs: Any) -> FrozenAuthToken:
        return FrozenAuthToken(self.token)

    def get_credentials(self) -> None:  # type: ignore[reportIncompatibleMethodOverride]
        return None

"""Parse and expand model request body overrides without terminal dependencies."""

from collections.abc import Mapping
from copy import deepcopy
from typing import cast

from pydantic import JsonValue, TypeAdapter, ValidationError

from pydantic_ai_pax.models import hosted
from pydantic_ai_pax.models.profiles import provider_of

_JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)

BODY_PATHS: dict[str, tuple[str, ...]] = {
    # OpenAI Responses (`_ResponsesCreateParams` in `models/openai/_responses_model.py`), then Chat Completions
    # (`models/openai/_chat_model.py`) and Anthropic Messages (`models/anthropic`) request fields.
    'max_tokens': ('max_output_tokens', 'max_completion_tokens', 'max_tokens'),
    'temperature': ('temperature',),
    'top_p': ('top_p',),
    'top_k': ('top_k',),
    'seed': ('seed',),
    'stop_sequences': ('stop', 'stop_sequences'),
    'presence_penalty': ('presence_penalty',),
    'frequency_penalty': ('frequency_penalty',),
    'logit_bias': ('logit_bias',),
    'tool_choice': ('tool_choice',),
    'parallel_tool_calls': ('parallel_tool_calls',),
    'service_tier': ('service_tier',),
    'openai_service_tier': ('service_tier',),
    'openai_store': ('store',),
    'thinking': ('reasoning.effort', 'reasoning_effort', 'thinking'),
    'thinking_summary': ('reasoning.summary', 'thinking.display'),
    'openai_reasoning_effort': ('reasoning.effort', 'reasoning_effort'),
    'openai_reasoning_summary': ('reasoning.summary',),
    'openai_text_verbosity': ('text.verbosity', 'verbosity'),
    'openai_prompt_cache_key': ('prompt_cache_key',),
    'openai_user': ('user',),
    'openai_truncation': ('truncation',),
    'glm_reasoning_effort': ('reasoning_effort',),
    'deepseek_reasoning_effort': ('reasoning_effort',),
    'anthropic_metadata': ('metadata',),
    'anthropic_thinking': ('thinking',),
    'anthropic_thinking_display': ('thinking.display',),
    'anthropic_effort': ('output_config.effort',),
}
"""The request-body fields, dotted when nested, that each setting is sent as.

Every unified setting sent in the body, and the provider-specific ones Pax users save or set most.
"""

CHAT_COMPLETIONS_PROVIDERS = ('openai-chat', 'openrouter', 'openai-compatible', 'vllm', 'azure', *hosted.ENDPOINTS)
"""Providers whose GPT routes take Chat Completions' flat `reasoning_effort`, not Responses' `reasoning.effort`."""


def expand_params(*, pairs: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Expand dotted keys; later values replace earlier conflicting branches."""
    body: dict[str, JsonValue] = {}
    for key, value in pairs.items():
        parts = key.split('.')
        if any(not part.strip() for part in parts):
            raise ValueError('Parameter keys need nonempty dot-separated segments.')
        target = body
        for part in parts[:-1]:
            child = target.get(part)
            if not isinstance(child, dict):
                child = {}
                target[part] = child
            target = child
        target[parts[-1]] = deepcopy(value)
    return body


def parse_pair(*, text: str) -> tuple[str, JsonValue]:
    """JSON values retain their types; unquoted text stays a string."""
    key, separator, raw = (part.strip() for part in text.partition('='))
    if not separator or not key or not raw:
        raise ValueError('Expected format: key = value')
    try:
        value = _JSON.validate_json(raw)
    except ValidationError:
        value = raw
    expand_params(pairs={key: value})
    return key, value


def body_field(body: Mapping[str, object], path: str) -> tuple[str, object] | None:
    """The field of `body` at the dotted `path`, or the scalar or null ancestor that replaces its whole object."""
    node: Mapping[str, object] = body
    found: list[str] = []
    for part in path.split('.'):
        if part not in node:
            return None
        value = node[part]
        found.append(part)
        # A scalar/null ancestor replaces the whole native object, such as `reasoning` or `output_config`.
        if not isinstance(value, dict):
            return '.'.join(found), value
        node = cast(dict[str, object], value)
    return '.'.join(found), node


def without_field(body: dict[str, object], path: str) -> dict[str, object]:
    """`body` without what `body_field` finds at `path`, and without an object that leaves empty."""
    if (found := body_field(body, path)) is None:
        return body
    return _without_parts(body, found[0].split('.'))


def _without_parts(body: dict[str, object], parts: list[str]) -> dict[str, object]:
    head, *rest = parts
    if rest and (pruned := _without_parts(cast(dict[str, object], body[head]), rest)):
        return {**body, head: pruned}
    return {key: value for key, value in body.items() if key != head}


def custom_effort_override(
    custom_params: dict[str, JsonValue], *, settings_as: str, key: str
) -> tuple[str, JsonValue] | None:
    """The custom body path and value replacing native effort, including scalar ancestors."""
    responses, *chat = BODY_PATHS.get(key, BODY_PATHS['openai_reasoning_effort'])
    path = chat[0] if chat and provider_of(settings_as) in CHAT_COMPLETIONS_PROVIDERS else responses
    found = body_field(expand_params(pairs=custom_params), path)
    return None if found is None else (found[0], cast(JsonValue, found[1]))

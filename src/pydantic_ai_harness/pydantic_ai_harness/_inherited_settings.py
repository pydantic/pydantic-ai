"""The run settings a nested model request inherits when it reuses the run's own model.

Data-handling, safety/compliance, attribution/metadata, residency/routing settings and request headers carry over,
so a choice such as `openai_store=False` holds for every request a run makes. Output-shaping, timeout, retry,
reasoning, tool and server-side conversation settings stay scoped to the outer run. Provider-side continuation and
provider-native tools are turned off, so the model's own defaults don't bring them back.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from functools import cache
from typing import Literal, Never

from pydantic import ConfigDict, TypeAdapter, with_config

from pydantic_ai._utils import redact_url
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import AbstractModel
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.realtime.settings import RealtimeModelSettings
from pydantic_ai.settings import ModelSettings, ToolOrOutput, merge_model_settings
from pydantic_ai.tools import AgentDepsT, RunContext

from ._models import is_request_response_model


@with_config(ConfigDict(arbitrary_types_allowed=True))
class _InheritedRunSettings(ModelSettings, total=False):
    """`ModelSettings` extended with the allowlisted provider-specific keys a nested request inherits."""

    # Storage opt-outs, retention limits, and provider data-handling policy.
    openai_store: object
    openai_prompt_cache_retention: object
    xai_store_messages: object
    openrouter_provider: object
    # User/safety identifiers, moderation, and audit metadata/labels.
    openai_user: object
    openai_safety_identifier: object
    openai_moderation: object
    xai_user: object
    anthropic_metadata: object
    google_labels: object
    bedrock_request_metadata: object
    # Data residency, safety settings, guardrails, and regional routing.
    anthropic_inference_geo: object
    bedrock_guardrail_config: object
    bedrock_inference_profile: object
    claude_agent_config_dir: object
    google_safety_settings: object
    google_model_armor_config: object
    google_interactions_safety_settings: object
    # Compliance marking of generated output.
    mistral_watermarking: object


# Run settings a nested request on the run's own model inherits: data-handling, safety/compliance,
# attribution/metadata, residency/routing, and request headers. Output-shaping, timeout, retry,
# reasoning, tool, and server-side conversation settings stay scoped to the outer run.
_INHERITED_RUN_SETTINGS: frozenset[str] = (
    _InheritedRunSettings.__optional_keys__ - ModelSettings.__optional_keys__
) | {'extra_headers'}


class _IsolatedSettings(ModelSettings, total=False):
    """What a nested request turns off, since the run's model can carry these as its own settings.

    Merging settings can't remove a key, so each gets the value its adapter reads as unset, which for the IDs is
    outside their declared type.
    """

    openai_conversation_id: None
    openai_previous_response_id: None
    xai_previous_response_id: None
    anthropic_container: Literal[False]
    openai_native_tools: list[Never]
    google_interactions_native_tools: list[Never]
    claude_agent_inherit_mcp_servers: Literal[False]


_ISOLATED_SETTINGS: _IsolatedSettings = {
    # A fixed ID appends to that conversation, or continues that response; `None` sends no ID.
    'openai_conversation_id': None,
    'openai_previous_response_id': None,
    'xai_previous_response_id': None,
    # A fixed container is sent even without code execution; `False` sends none.
    'anthropic_container': False,
    # Sent beside the request's own tools; an empty list adds none.
    'openai_native_tools': [],
    'google_interactions_native_tools': [],
    # Offers the user's own MCP servers unless the request turns tools off; `False` offers none.
    'claude_agent_inherit_mcp_servers': False,
}


@cache
def _inherited_settings_adapter() -> TypeAdapter[_InheritedRunSettings]:
    return TypeAdapter(_InheritedRunSettings)


def inherit_run_model_settings(
    ctx_settings: ModelSettings | RealtimeModelSettings | None,
) -> dict[str, object] | None:
    """Copy allowlisted data-handling settings from the run for a nested request on its own model."""
    if not ctx_settings:
        return None
    # Nested requests run in the classic request pipeline, where `ctx.model_settings` never holds
    # `RealtimeModelSettings`.
    raw: Mapping[str, object] = ctx_settings
    inherited: dict[str, object] = {k: v for k, v in raw.items() if k in _INHERITED_RUN_SETTINGS}
    # Preserve an explicit tools-off choice (normalized to `'none'`, since static `[]` is rejected by
    # `Agent._prepare_run`) so native tools configured on `model.settings` stay disabled on the nested request.
    tool_choice = raw.get('tool_choice')
    if tool_choice in ('none', []) or (isinstance(tool_choice, ToolOrOutput) and not tool_choice.function_tools):
        inherited['tool_choice'] = 'none'
    return inherited or None


def nested_run_settings(inherited: Mapping[str, object] | None) -> ModelSettings:
    """The settings of a nested request on the run's model: `inherited`, without continuation or provider-native tools."""
    settings = _inherited_settings_adapter().validate_python(inherited or {})
    return merge_model_settings(_ISOLATED_SETTINGS.copy(), settings) or {}


def inherited_run_settings(ctx: RunContext[AgentDepsT]) -> ModelSettings:
    """The settings of a nested request a tool call makes on `ctx.model`."""
    inherited = inherit_run_model_settings(ctx.model_settings) or {}
    if 'extra_headers' in inherited and not _settings_are_for_model(ctx):
        del inherited['extra_headers']
    return nested_run_settings(inherited)


def _settings_are_for_model(ctx: RunContext[AgentDepsT]) -> bool:
    """Whether `ctx.model_settings` were resolved for `ctx.model`.

    After `ModelFallback` moves on, `ctx.model` stays the step's model while `ctx.model_settings` holds the settings of
    the fallback that answered. The latest response is this run's: the settings are unset until its first request.
    """
    response = next((message for message in reversed(ctx.messages) if isinstance(message, ModelResponse)), None)
    return response is not None and any(_answered(model, response) for model in _candidates(ctx.model))


def _candidates(model: AbstractModel) -> Iterator[AbstractModel]:
    """The models a request to `model` can go to: a `FallbackModel` sends each of its own the same settings."""
    while isinstance(model, WrapperModel):
        model = model.wrapped
    if isinstance(model, FallbackModel):
        for candidate in model.models:
            yield from _candidates(candidate)
    else:
        yield model


def _answered(model: AbstractModel, response: ModelResponse) -> bool:
    # A response records its provider's URL, which `XaiModel.base_url` doesn't give.
    provider = model.provider if is_request_response_model(model) else None
    endpoint = model.base_url if provider is None else provider.base_url
    if endpoint is not None and response.provider_url is not None:
        # A recorded `provider_url` is redacted.
        return response.provider_url == redact_url(endpoint)
    # Without both URLs, such as with a `FunctionModel` or a response a hook built, only a different model is told apart.
    return response.model_name is None or response.model_id == model.model_id

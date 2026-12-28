"""Model-aware editor choices. Protocol behavior remains in Pydantic AI profiles."""

import re

from pydantic_ai.profiles import ModelProfile
from pydantic_ai.profiles.anthropic import anthropic_model_profile
from pydantic_ai.profiles.deepseek import deepseek_model_profile
from pydantic_ai.profiles.openai import openai_model_profile
from pydantic_ai_pax.models.custom_params import CHAT_COMPLETIONS_PROVIDERS
from pydantic_ai_pax.models.model_settings import (
    DEEPSEEK_REASONING_EFFORTS,
    GLM_REASONING_EFFORTS,
    ModelSettingsForm,
    claude_defaults,
    gpt_defaults,
    supports_persistent_reasoning,
)
from pydantic_ai_pax.models.profiles import base_model


def model_options(*, model: str) -> dict[str, tuple[str, ...]]:
    """Offer native controls only for the provider that will consume them, whichever profile runs it."""
    from pydantic_ai_pax.models.key_profiles import takes_endpoint, takes_key

    provider, name = _provider_and_name(model)
    family_defaults = bool(gpt_defaults(model=model))
    options: dict[str, tuple[str, ...]] = {key: () for key in ('max_tokens', 'temperature', 'seed', 'custom_params')}
    if provider in ('openai', 'openai-chat', 'openai-responses', 'openai-codex'):
        options = _openai_options(provider=provider, name=name, family_defaults=family_defaults)
    elif provider in _ANTHROPIC_PROVIDERS:
        options = _anthropic_options(name=name, thinking_default=bool(claude_defaults(model=model)))
    elif provider in ('google', 'google-gla', 'google-vertex'):
        options['top_p'] = ()
        if name.startswith(('gemini-2.5', 'gemini-3')):
            options['thinking'] = ()
    elif family_defaults or openai_model_profile(name).get('openai_supports_reasoning', False):
        options.pop('temperature')
        options.pop('seed')
        options['thinking'] = ()
        # Azure runs on Chat Completions, so it gets rows for the family defaults it sends.
        if provider in CHAT_COMPLETIONS_PROVIDERS and (provider != 'azure' or family_defaults):
            options = _openai_options(provider='openai-chat', name=name, family_defaults=family_defaults)
    options['cache'] = ()
    options['context_window'] = ()
    for key in _UNSUPPORTED.get(provider, ()):
        options.pop(key, None)
    if takes_endpoint(provider):
        options['base_url'] = ()
    if takes_key(provider):
        options['api_key'] = ()
    options.update(_glm_options(name=name))
    options.update(_deepseek_options(provider=provider, name=name))
    return options


_UNSUPPORTED = {
    'claude-agent': (
        'anthropic_cache',
        'anthropic_cache_instructions',
        'anthropic_cache_tool_definitions',
        'cache',
        'custom_params',
        'temperature',
        'top_p',
    ),
}
"""Settings a provider's model ignores: Claude Code builds its requests itself."""

_ANTHROPIC_PROVIDERS = ('anthropic', 'anthropic-compatible', 'gateway/anthropic', 'claude-agent', 'claude-code')


def _provider_and_name(model: str) -> tuple[str, str]:
    """The provider without its profile, and the model name without any vendor path."""
    provider, _, name = base_model(model).partition(':')
    return provider, name.rsplit('/', 1)[-1]


def _glm_options(*, name: str) -> dict[str, tuple[str, ...]]:
    glm = _glm_version(name=name)
    if glm is None or glm < (4, 5):
        return {}
    options: dict[str, tuple[str, ...]] = {'glm_thinking': (), 'glm_clear_thinking': ()}
    if glm >= (5, 2):
        options['glm_reasoning_effort'] = GLM_REASONING_EFFORTS
    return options


_DEEPSEEK_PROVIDERS = ('deepseek', *CHAT_COMPLETIONS_PROVIDERS)
"""Routes that send DeepSeek's Chat Completions `reasoning_effort` body field."""


def _deepseek_options(*, provider: str, name: str) -> dict[str, tuple[str, ...]]:
    if provider not in _DEEPSEEK_PROVIDERS:
        return {}
    profile = deepseek_model_profile(name) or {}
    flash_alias = provider == 'deepseek' and name == 'deepseek-flash'
    supports_thinking = profile.get('supports_thinking', False) or flash_alias
    if not supports_thinking or profile.get('thinking_always_enabled', False):
        return {}
    return {'deepseek_reasoning_effort': DEEPSEEK_REASONING_EFFORTS}


def effort_control(*, model: str) -> tuple[str, tuple[str, ...]] | None:
    """The native reasoning effort setting key and its supported choices for `model`, or `None`."""
    options = model_options(model=model)
    # Provider-native effort wins over a control offered by its OpenAI-compatible transport.
    for key in ('glm_reasoning_effort', 'deepseek_reasoning_effort', 'anthropic_effort', 'openai_reasoning_effort'):
        if key in options:
            return key, options[key]
    return None


def _anthropic_options(*, name: str, thinking_default: bool) -> dict[str, tuple[str, ...]]:
    options: dict[str, tuple[str, ...]] = {key: () for key in ('max_tokens', 'temperature', 'top_p', 'custom_params')}
    for key in ('anthropic_cache', 'anthropic_cache_instructions', 'anthropic_cache_tool_definitions'):
        options[key] = ()
    claude = anthropic_model_profile(name) or {}
    adaptive = claude.get('anthropic_supports_adaptive_thinking', False)
    if thinking_default:
        # A row for the thinking default Pax sends, so it can be seen, changed, and reset.
        options['thinking'] = ()
    options['anthropic_thinking_mode'] = _anthropic_thinking_modes(claude=claude)
    if not adaptive:
        options['anthropic_thinking_budget'] = ()
    if claude.get('anthropic_supports_effort', False):
        options['anthropic_effort'] = _anthropic_efforts(name=name)
    if adaptive:
        options['anthropic_preserved_thinking'] = ()
    if display := _anthropic_displays(name=name):
        options['anthropic_thinking_display'] = display
    if not adaptive and re.match(r'claude-(?:opus|sonnet|haiku)-4', name.lower()):
        options['anthropic_interleaved_thinking'] = ()
    if claude.get('anthropic_disallows_sampling_settings', False):
        for key in ('temperature', 'top_p', 'top_k'):
            options.pop(key, None)
    return options


def _anthropic_thinking_modes(*, claude: ModelProfile) -> tuple[str, ...]:
    """Only the modes the API accepts: some models always think, Sonnet 5.5 turns off with `between_tools`."""
    modes = ('adaptive',) if claude.get('anthropic_supports_adaptive_thinking', False) else ('enabled',)
    if claude.get('anthropic_disables_thinking_with_between_tools', False):
        return (*modes, 'between_tools')
    if claude.get('thinking_always_enabled', False):
        return modes
    return (*modes, 'disabled')


def _anthropic_displays(*, name: str) -> tuple[str, ...]:
    if any(tag in name.lower() for tag in _FABLE_5_1_TAGS):
        return ('updates', 'summarized')
    if any(tag in name.lower() for tag in _NOTES_BETWEEN_TOOLS_TAGS):
        return ('summarized',)
    return ()


def _openai_options(*, provider: str, name: str, family_defaults: bool) -> dict[str, tuple[str, ...]]:
    options: dict[str, tuple[str, ...]] = {key: () for key in ('max_tokens', 'temperature', 'seed', 'custom_params')}
    options['top_p'] = ()
    options['service_tier'] = ()
    if provider == 'openai-codex':
        options['codex_speed'] = ()
    if provider != 'openai-chat':
        options.pop('seed')
    profile = openai_model_profile(name)
    if not (family_defaults or profile.get('openai_supports_reasoning', False)):
        return options
    for key in ('temperature', 'top_p', 'seed'):
        options.pop(key, None)
    options['thinking'] = ()
    efforts = _openai_efforts(name=name)
    options['openai_reasoning_effort'] = tuple(efforts)
    options['openai_text_verbosity'] = ()
    if provider != 'openai-chat':
        options['openai_reasoning_summary'] = ()
        options['openai_reasoning_context'] = (
            ('auto', 'current_turn', 'all_turns')
            if family_defaults or profile.get('openai_responses_supports_reasoning_context', False)
            else ('auto', 'current_turn')
        )
        if family_defaults or profile.get('openai_responses_supports_reasoning_mode', False):
            options['openai_reasoning_mode'] = ()
    if supports_persistent_reasoning(f'{provider}:{name}'):
        options['openai_persistent_reasoning'] = ()
    return options


def validate_model_options(*, model: str, form: ModelSettingsForm) -> None:
    """Reject unavailable native settings and incompatible thinking budgets before saving."""
    _validate_supported(model=model, form=form)
    if form.anthropic_thinking_budget is not None and form.anthropic_thinking_mode != 'enabled':
        raise ValueError('Set anthropic_thinking_mode to enabled before setting its budget.')
    if form.anthropic_thinking_mode == 'enabled':
        _validate_classic_thinking(form=form)
    provider, name = _provider_and_name(model)
    if provider in _ANTHROPIC_PROVIDERS:
        profile = anthropic_model_profile(name) or {}
        if (
            profile.get('anthropic_disallows_top_effort_when_thinking_disabled', False)
            and form.anthropic_thinking_mode in ('disabled', 'between_tools')
            and form.anthropic_effort in ('xhigh', 'max')
        ):
            raise ValueError('This model requires thinking for xhigh or max effort.')
    if form.anthropic_thinking_mode in ('disabled', 'between_tools') and (
        form.anthropic_thinking_display is not None or form.anthropic_preserved_thinking is not None
    ):
        raise ValueError('Set extended thinking to enabled or adaptive before using its display or binding.')
    if form.openai_persistent_reasoning and form.openai_reasoning_effort is not None:
        raise ValueError(
            "Persistent reasoning can't be combined with a reasoning effort. "
            'Turn Persistent Reasoning off, or reset the effort.'
        )
    if form.glm_thinking == 'disabled' and form.glm_reasoning_effort is not None:
        raise ValueError('Set GLM thinking to enabled before setting its reasoning effort.')


def _validate_supported(*, model: str, form: ModelSettingsForm) -> None:
    options = model_options(model=model)
    for key, value in form.model_dump(exclude_none=True).items():
        if key not in options:
            raise ValueError(f'{key} is not supported for {model}. Reset this override first.')
        choices = options[key]
        if choices and str(value) not in choices:
            raise ValueError(f'{key}: choose {", ".join(choices)}.')


def _validate_classic_thinking(*, form: ModelSettingsForm) -> None:
    if form.max_tokens is not None and (form.anthropic_thinking_budget or 10000) >= form.max_tokens:
        raise ValueError('Thinking budget must be less than max_tokens.')
    if form.temperature not in (None, 1.0) or form.top_p is not None:
        raise ValueError('Classic thinking requires temperature=1 and no top_p override.')


# Fable 5.1 surfaces its inter-tool progress updates; both spellings appear in the wild.
_FABLE_5_1_TAGS: tuple[str, ...] = ('fable-5-1', '5-1-fable', 'fable-5.1', '5.1-fable')
# Opus 5.5 and Sonnet 5.5 return the notes they write between tool calls as thinking blocks, empty
# at Anthropic's default `display: 'omitted'`; `summarized` shows them.
_NOTES_BETWEEN_TOOLS_TAGS: tuple[str, ...] = ('opus-5-5', 'sonnet-5-5')


def _glm_version(*, name: str) -> tuple[int, int] | None:
    """The GLM generation in a name, as a pair so 4.10 sorts above 4.5."""
    match = re.search(r'\bglm-(\d+)(?:\.(\d+))?', name.lower())
    return (int(match[1]), int(match[2] or 0)) if match else None


def _openai_efforts(*, name: str) -> tuple[str, ...]:
    profile = openai_model_profile(name)
    if 'chat' in name:
        return ('medium',)
    efforts = ['low', 'medium', 'high']
    if profile.get('openai_supports_reasoning_effort_none', False):
        efforts.insert(0, 'none')
    version = re.search(r'gpt-(\d+)(?:\.(\d+))?', name)
    if version:
        number = (int(version[1]), int(version[2] or 0))
        if number == (5, 0):
            efforts.insert(0, 'minimal')
        if number >= (5, 2) or 'codex-max' in name:
            efforts.append('xhigh')
        if number >= (5, 6):
            efforts.append('max')
    return tuple(efforts)


def _anthropic_efforts(*, name: str) -> tuple[str, ...]:
    profile = anthropic_model_profile(name) or {}
    efforts = ['low', 'medium', 'high']
    if profile.get('anthropic_supports_xhigh_effort', False):
        efforts.append('xhigh')
    if profile.get('anthropic_supports_max_effort', True):
        efforts.append('max')
    return tuple(efforts)

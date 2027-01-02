"""Which routes may encode chat-template special tokens in message content as real control tokens.

The host decides this, not the model family: the same weights are text on one host and control tokens on the next,
and a routing service can pick either. This table is the one place that decides which routes get
[`may_tokenize_special_tokens_in_content`][pydantic_ai.profiles.ModelProfile.may_tokenize_special_tokens_in_content].
Each provider asks it from its `model_profile`, under the provider's own name, so narrowing a route is one line here.
"""

from __future__ import annotations as _annotations

from typing import Final, Literal

from . import ModelProfile

_SpecialTokenRoute = Literal[
    'azure',
    'cerebras',
    'cloudflare',
    'crusoe',
    'groq',
    'heroku',
    'huggingface',
    'nebius',
    'ollama',
    'openai',
    'openai-compatible',
    'openrouter',
    'otari',
    'ovhcloud',
    'sambanova',
    'stav',
    'together',
    'vercel',
    'vllm',
    'zai',
]

_EVERY_MODEL: Final[frozenset[_SpecialTokenRoute]] = frozenset(
    {
        # Self-hosted: a server renders the model's own template, and tokenizes the result unless told otherwise.
        'huggingface',
        'ollama',
        'vllm',
        # Hosts of open-weight models.
        'cerebras',
        'crusoe',
        'groq',
        'nebius',
        'ovhcloud',
        'sambanova',
        'together',
        'zai',
    }
)
"""Routes that only serve open-weight models. Every other route listed gets the flag for names `_is_closed_model` doesn't match.

A provider that isn't in `_SpecialTokenRoute` keeps the default: a lab's own API, or a host that has sent these tokens as
text wherever we've checked. A host that starts tokenizing them only needs a line here.
"""

_OTARI_SELF_HOSTED_BACKENDS: Final = frozenset({'llamacpp', 'llamafile', 'lmstudio'})
"""Self-hosted servers Otari can route to that aren't Pydantic AI routes, so `_EVERY_MODEL` doesn't list them."""

_CLOSED_MODEL_PREFIXES: Final = (
    # Served by the lab's own API, whichever route reaches it, which doesn't render a public chat template.
    'claude',
    'cohere-',
    'command',
    'gemini',
    'grok',
    # Meta's hosted Muse models. Muse Glimmer is the exception below.
    'muse-',
    'nova-',
    'sonar',
    # OpenAI's own names. `gpt-oss` is the exception below. A new naming scheme needs a line here, or `OpenAIProvider`
    # breaks tokens on OpenAI's own API: `test_every_known_closed_model_keeps_the_flag_off` checks the ones we list.
    'chatgpt',
    'codex',
    'computer-use',
    'dall-e',
    'ft:',
    'gpt-',
    'o1',
    'o3',
    'o4',
    'omni-',
    'sora',
    'text-',
    'tts-',
    'whisper',
)


_OPEN_WEIGHT_PREFIXES: Final = (
    'gpt-oss',
    # Meta publishes Muse Glimmer's weights and chat template, so a self-hosted server renders it like any open model.
    'muse-glimmer',
)
"""Open-weight models whose names start like a closed model's."""


def _is_closed_model(model_name: str) -> bool:
    bare_name = model_name.lower().removeprefix('~').rpartition('/')[2]
    return bare_name.startswith(_CLOSED_MODEL_PREFIXES) and not bare_name.startswith(_OPEN_WEIGHT_PREFIXES)


def special_token_route_profile(route: _SpecialTokenRoute, model_name: str) -> ModelProfile:
    """The `may_tokenize_special_tokens_in_content` setting for `model_name` on `route`."""
    if route == 'otari':
        # Otari names the backend first, as in `ollama/command-r`: an open-weight backend decides whatever the model.
        backend = model_name.partition('/')[0].lower()
        if backend in _EVERY_MODEL or backend in _OTARI_SELF_HOSTED_BACKENDS:
            return ModelProfile(may_tokenize_special_tokens_in_content=True)
    return ModelProfile(
        may_tokenize_special_tokens_in_content=route in _EVERY_MODEL or not _is_closed_model(model_name)
    )

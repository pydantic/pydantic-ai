from __future__ import annotations as _annotations

import os
from typing import overload

import httpx2
from pydantic import SecretStr

from pydantic_ai import ModelProfile
from pydantic_ai._http import AsyncHTTPClient, create_async_httpx2_client, warn_if_legacy_httpx_client
from pydantic_ai._utils import secret_value
from pydantic_ai.exceptions import UserError
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles.mistral import MistralModelProfile, MistralReasoningEffort, mistral_model_profile
from pydantic_ai.providers import Provider

try:
    from mistralai.client import Mistral
except ImportError as e:
    raise ImportError(
        'Please install the `mistral` package to use the Mistral provider, '
        'you can use the `mistral` optional group — `pip install "pydantic-ai-slim[mistral]"`'
    ) from e

# Models with adjustable reasoning via `reasoning_effort` (opt-in, unlike always-on `magistral`):
# the Mistral Small 4 and Medium 3.5 families, which accept only `'none'` and `'high'`. Mistral Large 4
# also reasons but can't turn it off, so it has its own set, `_LARGE_4_MODELS`, below. Older
# `mistral-small-*` / `mistral-medium-*` snapshots (e.g. `mistral-small-2506`, `mistral-medium-2505`)
# don't support reasoning and are deliberately excluded; keep this set, `_LARGE_4_MODELS`, `_GLM_5_3_MODELS`
# and `_DEEPSEEK_V4_1_FLASH_MODEL` together in sync with the supported model ids reporting
# `capabilities.reasoning` on the Mistral `/v1/models` API. The alias ids (`-latest`, `mistral-medium`,
# `mistral-medium-3`) resolve to a reasoning model on the public API; on private deployments they may
# point to an older non-reasoning snapshot.
# `mistral-large-latest` points at Large 4: verified live 2026-12-01.
# `magistral-medium-latest` and `magistral-small-latest` point at Medium 3.5 and Small 4 too: verified
# live 2026-10-22, they reason only with `reasoning_effort='high'`, not at all without it or with
# `'none'`, and reject `'low'`. The dated `magistral-*` ids they replaced are gone ("Invalid model"), so
# `mistral_model_profile` still marks them always-on.
# See https://docs.mistral.ai/capabilities/reasoning/.
#
# This lives on the provider, not the shared `mistral_model_profile`, because the set is validated
# against Mistral's La Plateforme API and only the native route can translate `thinking` to the
# `reasoning_effort` values each model accepts. OpenAI-compatible routes (LiteLLM etc.) would emit
# OpenAI-style effort values these models reject, so they must keep ignoring `thinking`.
_ADJUSTABLE_REASONING_MODELS = frozenset(
    {
        'mistral-small-latest',
        'mistral-small-2603',
        'mistral-medium-latest',
        'mistral-medium',
        'mistral-medium-3',
        'mistral-medium-3-5',
        'mistral-medium-3.5',
        'mistral-medium-2604',
        'magistral-medium-latest',
        'magistral-small-latest',
    }
)

# Mistral Large 4 accepts `'low'`, `'medium'` and `'high'` and rejects `'none'`, so it can't turn reasoning off.
# See https://docs.mistral.ai/capabilities/reasoning/.
_LARGE_4_MODELS = frozenset({'mistral-large-4', 'mistral-large-4-0', 'mistral-large-latest'})
_LARGE_4_REASONING_EFFORTS: frozenset[MistralReasoningEffort] = frozenset({'low', 'medium', 'high'})

# GLM-5.3 accepts `'low'`, `'high'` and `'max'` and rejects `'none'`, so like Large 4 it can't turn reasoning off.
# `mistralai` before 3.5 leaves `'max'` out of the request, so the set leaves it out too and `'max'` gets `'high'`.
# `zai-glm-5`, `zai-glm-latest` and `glm-5-latest` alias `zai-glm-5-3`: verified live 2026-12-01, `'low'` cuts
# their reasoning and `'none'` is rejected. Mistral retired GLM-5.2 (`glm-5-2`, `zai-glm-5-2`) on 2026-10-31, so it is left out.
# See https://docs.mistral.ai/capabilities/reasoning/.
_GLM_5_3_MODELS = frozenset({'zai-glm-5-3', 'zai-glm-5-3-flash', 'zai-glm-5', 'zai-glm-latest', 'glm-5-latest'})
_GLM_5_3_REASONING_EFFORTS: frozenset[MistralReasoningEffort] = frozenset({'low', 'high'})

# DeepSeek V4.1 Flash reasons only when asked to. Verified live 2026-12-01, it accepts `'none'`, `'low'`, `'high'`,
# `'xhigh'` and `'max'` and rejects `'minimal'` and `'medium'`. As for GLM-5.3, the set leaves out `'max'`, which
# gets `'xhigh'`.
_DEEPSEEK_V4_1_FLASH_MODEL = 'deepseek-v4-1-flash-1017'
_DEEPSEEK_V4_1_FLASH_REASONING_EFFORTS: frozenset[MistralReasoningEffort] = frozenset({'none', 'low', 'high', 'xhigh'})

# Models that Mistral's API serves without image input: it answers an image with a 400 ("Image input is not
# enabled for this model"), so an image a tool returns would end the run instead of being replaced by a note.
# Each ID returned that 400 on 2026-12-01. GLM-5.3 Flash (`zai-glm-5-3-flash`) reads images.
_TEXT_ONLY_MODELS = frozenset(
    {
        'codestral-latest',
        'codestral-2508',
        'mistral-code-latest',
        'mistral-code-fim-latest',
        'voxtral-small-latest',
        'voxtral-small-2507',
        'zai-glm-5-3',
        'zai-glm-5',
        'zai-glm-latest',
        'glm-5-latest',
    }
)

# The timeout an httpx client gets when it is built without one. httpx2 exports no name for it.
_HTTPX_DEFAULT_TIMEOUT = httpx2.Timeout(5.0)


class MistralProvider(Provider[Mistral]):
    """Provider for Mistral API."""

    @property
    def name(self) -> str:
        return 'mistral'

    @property
    def base_url(self) -> str:
        return self.client.sdk_configuration.get_server_details()[0]

    @property
    def client(self) -> Mistral:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile:
        profile = mistral_model_profile(model_name)
        if model_name in _ADJUSTABLE_REASONING_MODELS:
            profile = merge_profile(profile, ModelProfile(supports_thinking=True, thinking_always_enabled=False))
        elif model_name in _LARGE_4_MODELS:
            profile = merge_profile(
                profile,
                MistralModelProfile(
                    supports_thinking=True,
                    thinking_always_enabled=True,
                    mistral_reasoning_efforts=_LARGE_4_REASONING_EFFORTS,
                ),
            )
        elif model_name in _GLM_5_3_MODELS:
            profile = merge_profile(
                profile,
                MistralModelProfile(
                    supports_thinking=True,
                    thinking_always_enabled=True,
                    mistral_reasoning_efforts=_GLM_5_3_REASONING_EFFORTS,
                ),
            )
        elif model_name == _DEEPSEEK_V4_1_FLASH_MODEL:
            profile = merge_profile(
                profile,
                MistralModelProfile(
                    supports_thinking=True, mistral_reasoning_efforts=_DEEPSEEK_V4_1_FLASH_REASONING_EFFORTS
                ),
            )
        # Set here rather than in `mistral_model_profile`, which other providers that serve some of these models
        # share.
        if model_name in _TEXT_ONLY_MODELS:
            profile = merge_profile(profile, ModelProfile(supports_image_input=False))
        # Ministral reads a change delivered as a mid-conversation system message below the leading system prompt, so
        # it gets the current value again at the end of each request. Here rather than in `mistral_model_profile`,
        # which OpenRouter and Bedrock share: they deliver the change differently, and Ministral follows it there.
        if model_name.startswith('ministral-'):
            profile = merge_profile(profile, ModelProfile(restates_changed_instructions_last=True))
        return merge_profile(profile, ModelProfile(supports_inline_system_prompts=True))

    @overload
    def __init__(self, *, mistral_client: Mistral | None = None) -> None: ...

    @overload
    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        http_client: AsyncHTTPClient | None = None,
    ) -> None: ...

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        mistral_client: Mistral | None = None,
        base_url: str | None = None,
        http_client: AsyncHTTPClient | None = None,
    ) -> None:
        """Create a new Mistral provider.

        Args:
            api_key: The API key to use for authentication, if not provided, the `MISTRAL_API_KEY` environment variable
                will be used if available.
            mistral_client: An existing `Mistral` client to use, if provided, `api_key` and `http_client` must be `None`.
            base_url: The base url for the Mistral requests.
            http_client: An existing `httpx2.AsyncClient` or legacy `httpx.AsyncClient` to use for making HTTP requests.
        """
        api_key = secret_value(api_key)
        if mistral_client is not None:
            assert http_client is None, 'Cannot provide both `mistral_client` and `http_client`'
            assert api_key is None, 'Cannot provide both `mistral_client` and `api_key`'
            assert base_url is None, 'Cannot provide both `mistral_client` and `base_url`'
            self._client = mistral_client
        else:
            api_key = api_key or os.getenv('MISTRAL_API_KEY')

            if not api_key:
                raise UserError(
                    'Set the `MISTRAL_API_KEY` environment variable or pass it via `MistralProvider(api_key=...)`'
                    ' to use the Mistral provider.'
                )
            if http_client is None:
                http_client = create_async_httpx2_client()
                self._own_http_client = http_client
                self._http_client_factory = create_async_httpx2_client
            else:
                # 2 frames up from the helper: this `__init__` and the user's `MistralProvider(...)` call.
                warn_if_legacy_httpx_client(http_client, consumer='the Mistral provider', stacklevel=2)
            # The SDK sends a timeout with every request, its own default unless given `timeout_ms`, and it
            # replaces the client's own, so the client created above would not get its documented timeout either.
            # It sends one number, so the client's read timeout bounds every phase, though a client from
            # `create_async_httpx2_client()` still caps connect and pool at its own. As in the OpenAI SDK, a client
            # passed here that keeps httpx's default timeout keeps the SDK's default, so one passed only for a
            # proxy or headers doesn't cut requests off at 5 seconds.
            # A timeout set to exactly httpx's default looks the same; the `timeout` model setting covers that
            # case. The SDK can't send no timeout, so a client without a read timeout keeps the SDK's default too.
            # `as_dict()` also compares a legacy `httpx.Timeout` by value.
            timeout_ms: int | None = None
            if (
                http_client.timeout.as_dict() != _HTTPX_DEFAULT_TIMEOUT.as_dict()
                and (read_timeout := http_client.timeout.read) is not None
            ):
                timeout_ms = int(read_timeout * 1000)

            # `AsyncHTTPClient` also admits a deprecated legacy `httpx.AsyncClient`, which Mistral's `httpx2` annotations don't name.
            self._client = Mistral(
                api_key=api_key,
                async_client=http_client,  # pyright: ignore[reportArgumentType]
                server_url=base_url,
                timeout_ms=timeout_ms,
            )

    def _set_http_client(self, http_client: AsyncHTTPClient) -> None:
        self._client.sdk_configuration.async_client = http_client  # pyright: ignore[reportAttributeAccessIssue]

from __future__ import annotations as _annotations

from collections.abc import Callable
from typing import overload

from pydantic import SecretStr

from pydantic_ai import ModelProfile
from pydantic_ai._utils import secret_value
from pydantic_ai.exceptions import UserError
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles._special_tokens import special_token_route_profile
from pydantic_ai.profiles.harmony import harmony_model_profile
from pydantic_ai.profiles.meta import meta_model_profile
from pydantic_ai.profiles.moonshotai import moonshotai_model_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile
from pydantic_ai.profiles.qwen import qwen_model_profile
from pydantic_ai.profiles.zai import _glm_5_3_schema_profile  # pyright: ignore[reportPrivateUsage]

try:
    from openai import AsyncOpenAI
except ImportError as _import_error:
    raise ImportError(
        'Please install the `openai` package to use the Cerebras provider, '
        'you can use the `cerebras` optional group — `pip install "pydantic-ai-slim[cerebras]"`'
    ) from _import_error
else:
    from ._openai_compatible import (
        AsyncHTTPClient as _OpenAIHTTPClient,
        _OpenAISDKProvider,  # pyright: ignore[reportPrivateUsage]
    )


class CerebrasProvider(_OpenAISDKProvider):
    """Provider for Cerebras API."""

    credential_env_vars = ('CEREBRAS_API_KEY',)

    @property
    def name(self) -> str:
        return 'cerebras'

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client(self) -> AsyncOpenAI:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        prefix_to_profile: dict[str, Callable[[str], ModelProfile | None]] = {
            'llama': meta_model_profile,
            'qwen': qwen_model_profile,
            'gpt-oss': harmony_model_profile,
            'kimi': moonshotai_model_profile,
            # GLM models are served as `zai-glm-*`. Only GLM-5.3's schema fix carries over from Z.AI's profile.
            'zai-': lambda name: _glm_5_3_schema_profile(name.removeprefix('zai-')),
        }

        # Reasoning per model, from https://inference-docs.cerebras.ai/capabilities/reasoning. GLM's thinking is
        # configured here rather than by Z.AI's profile.
        reasoning_prefixes = ('zai', 'gpt-oss', 'qwen-3.8', 'kimi-k3')
        # Kimi K3 and GLM-5.3 reason unconditionally and accept only `low`, `high` and `max`, so the unified
        # levels in between resolve to the nearest of those, and `thinking=False` to `low`.
        low_high_max_prefixes = ('kimi-k3', 'zai-glm-5.3')

        profile = None
        model_name_lower = model_name.lower()
        for prefix, profile_func in prefix_to_profile.items():
            if model_name_lower.startswith(prefix):
                profile = profile_func(model_name_lower)
                break

        is_reasoning = model_name_lower.startswith(reasoning_prefixes)
        accepts_only_low_high_max = model_name_lower.startswith(low_high_max_prefixes)
        # gpt-oss reasons unconditionally on Cerebras: `disable_reasoning=True` is rejected with a 400,
        # so `thinking=False` sends its lowest effort instead. zai-glm-4.7 and qwen-3.8 can still disable.
        is_always_on_reasoning = model_name_lower.startswith('gpt-oss') or accepts_only_low_high_max
        # GLM requires prior reasoning to be replayed inside `<think>...</think>` tags in the assistant
        # message content, not in a separate `reasoning` field; gpt-oss follows Harmony rules and keeps `'auto'`.
        # https://inference-docs.cerebras.ai/capabilities/reasoning
        send_back_thinking_parts = 'tags' if model_name_lower.startswith('zai') else 'auto'
        # Only gpt-oss gets `reasoning_format='hidden'` here. GLM 5.3 Flash also supports it but is served only on
        # dedicated endpoints addressed by endpoint ID, and Qwen, Kimi and Gemma don't support `hidden`.
        # https://inference-docs.cerebras.ai/capabilities/reasoning
        omit_thinking_profile = (
            OpenAIModelProfile(openai_chat_thinking_summary_false_body={'reasoning_format': 'hidden'})
            if model_name_lower.startswith('gpt-oss')
            else None
        )
        reasoning_efforts = (
            OpenAIModelProfile(
                openai_reasoning_efforts=frozenset(('low', 'high', 'max')),
                openai_chat_supports_max_reasoning_effort=True,
            )
            if accepts_only_low_high_max
            else None
        )
        return merge_profile(
            OpenAIModelProfile(json_schema_transformer=OpenAIJsonSchemaTransformer),
            profile,
            OpenAIModelProfile(
                # Cerebras accepts `logit_bias` and validates it — a map over 100 entries is a 400 — but
                # never applies it: biasing a token by 100 in either direction leaves the returned logprobs
                # bit-identical. Forwarding it would turn today's silent no-op into a hard error on large
                # bias maps, so it stays stripped even though the API reference documents it as supported.
                openai_unsupported_model_settings=('logit_bias',),
                supports_thinking=is_reasoning,
                thinking_always_enabled=is_always_on_reasoning,
                openai_chat_send_back_thinking_parts=send_back_thinking_parts,
            ),
            omit_thinking_profile,
            reasoning_efforts,
            special_token_route_profile('cerebras', model_name),
        )

    @overload
    def __init__(self, *, base_url: str | None = None) -> None: ...

    @overload
    def __init__(self, *, api_key: str | SecretStr, base_url: str | None = None) -> None: ...

    @overload
    def __init__(
        self, *, api_key: str | SecretStr, base_url: str | None = None, http_client: _OpenAIHTTPClient
    ) -> None: ...

    @overload
    def __init__(self, *, base_url: str | None = None, http_client: _OpenAIHTTPClient) -> None: ...

    @overload
    def __init__(self, *, openai_client: AsyncOpenAI | None = None) -> None: ...

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        openai_client: AsyncOpenAI | None = None,
        http_client: _OpenAIHTTPClient | None = None,
    ) -> None:
        """Create a new Cerebras provider.

        Args:
            api_key: The API key to use for authentication, if not provided, the `CEREBRAS_API_KEY` environment variable
                will be used if available.
            base_url: The base URL to use for requests, if not provided, `https://api.cerebras.ai/v1` will be used.
            openai_client: An existing `AsyncOpenAI` client to use. If provided, `api_key`, `base_url` and `http_client` must be `None`.
            http_client: An existing `httpx2.AsyncClient` or legacy `httpx.AsyncClient` to use for making HTTP requests.
        """
        api_key = secret_value(api_key)
        api_key = api_key or self.credential_from_env()
        if not api_key and openai_client is None:
            raise UserError(
                'Set the `CEREBRAS_API_KEY` environment variable or pass it via `CerebrasProvider(api_key=...)` '
                'to use the Cerebras provider.'
            )

        default_headers = {'X-Cerebras-3rd-Party-Integration': 'pydantic-ai'}

        assert openai_client is None or base_url is None, 'Cannot provide both `openai_client` and `base_url`'
        self._base_url = base_url or 'https://api.cerebras.ai/v1'
        if openai_client is not None:
            self._client = openai_client
        else:
            self._client = self._create_openai_client(
                base_url=self.base_url, api_key=api_key, http_client=http_client, default_headers=default_headers
            )

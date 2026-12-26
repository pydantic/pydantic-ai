from __future__ import annotations as _annotations

from typing import overload

from pydantic import SecretStr

from pydantic_ai import ModelProfile
from pydantic_ai._utils import secret_value
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles._family import ModelProfileFunc
from pydantic_ai.profiles.anthropic import anthropic_model_profile
from pydantic_ai.profiles.google import google_model_profile
from pydantic_ai.profiles.openai import OpenAIModelProfile

try:
    from openai import AsyncOpenAI
except ImportError as _import_error:
    raise ImportError(
        'Please install the `openai` package to use the LiteLLM provider, '
        'you can use the `openai` optional group — `pip install "pydantic-ai-slim[openai]"`'
    ) from _import_error
else:
    from ._openai_compatible import (
        AsyncHTTPClient as _OpenAIHTTPClient,
        _OpenAISDKProvider,  # pyright: ignore[reportPrivateUsage]
    )
    from .openai_compatible import (
        _OPENAI_COMPATIBLE_VENDOR_PROFILES,  # pyright: ignore[reportPrivateUsage]
        _vendor_prefixed_model_profile,  # pyright: ignore[reportPrivateUsage]
    )


def _vertex_ai_model_profile(model_name: str) -> ModelProfile | None:
    """LiteLLM's `vertex_ai/` prefix serves Google's Gemini models and Anthropic's Claude models."""
    if model_name.startswith('gemini'):
        return google_model_profile(model_name)
    if model_name.startswith('claude'):
        return anthropic_model_profile(model_name)
    return None


_LITELLM_VENDOR_PROFILES: dict[str, ModelProfileFunc] = {
    'gemini': google_model_profile,
    'vertex_ai': _vertex_ai_model_profile,
}
"""LiteLLM's own provider prefixes (https://docs.litellm.ai/docs/providers), on top of the vendor names
OpenAI-compatible endpoints share, so `gemini/` and `vertex_ai/` ids get the family profile `google/` and
`anthropic/` ids do."""


class LiteLLMProvider(_OpenAISDKProvider):
    """Provider for LiteLLM API."""

    @property
    def name(self) -> str:
        return 'litellm'

    @property
    def base_url(self) -> str:
        return str(self.client.base_url)

    @property
    def client(self) -> AsyncOpenAI:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        # LiteLLM reports the request cost in the `x-litellm-response-cost` header of non-streaming Chat Completions
        # responses (https://docs.litellm.ai/docs/proxy/response_headers), and as `usage.cost` in the final streaming
        # chunk when its `include_cost_in_streaming_usage` setting is on
        # (https://docs.litellm.ai/docs/completion/usage).
        return merge_profile(
            _vendor_prefixed_model_profile(
                model_name, overrides={**_OPENAI_COMPATIBLE_VENDOR_PROFILES, **_LITELLM_VENDOR_PROFILES}
            ),
            OpenAIModelProfile(openai_chat_reports_cost=True),
        )

    @overload
    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        api_base: str | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        api_base: str | None = None,
        http_client: _OpenAIHTTPClient,
    ) -> None: ...

    @overload
    def __init__(self, *, openai_client: AsyncOpenAI) -> None: ...

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        api_base: str | None = None,
        openai_client: AsyncOpenAI | None = None,
        http_client: _OpenAIHTTPClient | None = None,
    ) -> None:
        """Initialize a LiteLLM provider.

        Args:
            api_key: API key for the model provider. If None, LiteLLM will try to get it from environment variables.
            api_base: Base URL for the model provider. Use this for custom endpoints or self-hosted models.
            openai_client: Pre-configured OpenAI client. If provided, other parameters are ignored.
            http_client: Custom HTTP client to use.
        """
        api_key = secret_value(api_key)
        if openai_client is not None:
            self._client = openai_client
            return

        # Create OpenAI client that will be used with LiteLLM's completion function
        # The actual API calls will be intercepted and routed through LiteLLM
        self._client = self._create_openai_client(
            base_url=api_base, api_key=api_key or 'litellm-placeholder', http_client=http_client
        )

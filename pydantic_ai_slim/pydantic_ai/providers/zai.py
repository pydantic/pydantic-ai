from __future__ import annotations as _annotations

from typing import overload

from pydantic import SecretStr

from pydantic_ai import ModelProfile
from pydantic_ai._utils import secret_value
from pydantic_ai.exceptions import UserError
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles._special_tokens import special_token_route_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile
from pydantic_ai.profiles.zai import ZaiModelProfile, zai_model_profile

try:
    from openai import AsyncOpenAI
except ImportError as _import_error:
    raise ImportError(
        'Please install the `openai` package to use the Z.AI provider, '
        'you can use the `zai` optional group — `pip install "pydantic-ai-slim[zai]"`'
    ) from _import_error
else:
    from ._openai_compatible import (
        AsyncHTTPClient as _OpenAIHTTPClient,
        _OpenAISDKProvider,  # pyright: ignore[reportPrivateUsage]
    )


_TOOL_STREAM_MODELS = frozenset({'glm-5.4', 'glm-5.3', 'glm-5.2', 'glm-5.1', 'glm-5', 'glm-4.7', 'glm-4.6'})
"""Z.AI models that accept the `tool_stream` request parameter.

These are exactly the ids Z.AI's [chat completion reference](https://docs.z.ai/api-reference/llm/chat-completion)
lists for `tool_stream` on the text-model request. The vision request has no `tool_stream`, and unlisted
variants such as `glm-4.7-flash` and `glm-5-turbo` get no flag.

`tool_stream` is a Z.AI-native parameter — gateways serving GLM models (Cerebras, Crusoe, Bedrock) don't
accept it, so the flag is set in `ZaiProvider.model_profile()`, not in the shared `zai_model_profile`.
"""


class ZaiProvider(_OpenAISDKProvider):
    """Provider for Z.AI (Zhipu AI) API.

    Z.AI provides GLM models with support for thinking/reasoning mode
    and preserved thinking across turns.
    """

    credential_env_vars = ('ZAI_API_KEY',)

    @property
    def name(self) -> str:
        return 'zai'

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client(self) -> AsyncOpenAI:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        profile = zai_model_profile(model_name)

        return merge_profile(
            OpenAIModelProfile(json_schema_transformer=OpenAIJsonSchemaTransformer),
            profile,
            ZaiModelProfile(zai_supports_tool_stream=True) if model_name.lower() in _TOOL_STREAM_MODELS else None,
            OpenAIModelProfile(
                supports_json_object_output=True,
                openai_chat_thinking_field='reasoning_content',
                openai_chat_send_back_thinking_parts='field',
                # Z.AI's Chat Completions endpoint documents only `max_tokens` and silently ignores
                # `max_completion_tokens`, which would let the `max_tokens` setting go unenforced.
                # See https://docs.z.ai/api-reference/llm/chat-completion and #18668.
                openai_chat_supports_max_completion_tokens=False,
            ),
            special_token_route_profile('zai', model_name),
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
        """Create a new Z.AI provider.

        Args:
            api_key: The API key to use for authentication, if not provided, the `ZAI_API_KEY` environment variable
                will be used if available.
            base_url: The base URL to use for requests, if not provided, the general API endpoint
                `https://api.z.ai/api/paas/v4` will be used. Set this to use a different Z.AI endpoint,
                such as `https://api.z.ai/api/coding/paas/v4` for the GLM Coding Plan.
            openai_client: An existing `AsyncOpenAI` client to use. If provided, `api_key`, `base_url` and
                `http_client` must be `None`.
            http_client: An existing `httpx2.AsyncClient` or legacy `httpx.AsyncClient` to use for making HTTP requests.
        """
        api_key = secret_value(api_key)
        api_key = api_key or self.credential_from_env()
        if not api_key and openai_client is None:
            raise UserError(
                'Set the `ZAI_API_KEY` environment variable or pass it via `ZaiProvider(api_key=...)` '
                'to use the Z.AI provider.'
            )

        if openai_client is not None and base_url is not None:
            raise UserError('Cannot provide both `openai_client` and `base_url`')

        if openai_client is not None:
            self._client = openai_client
            self._base_url = str(openai_client.base_url)
        else:
            self._base_url = base_url or 'https://api.z.ai/api/paas/v4'
            self._client = self._create_openai_client(base_url=self._base_url, api_key=api_key, http_client=http_client)

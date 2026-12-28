from __future__ import annotations as _annotations

from typing import overload

from pydantic import SecretStr

from pydantic_ai import ModelProfile
from pydantic_ai._utils import secret_value
from pydantic_ai.exceptions import UserError
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles._special_tokens import special_token_route_profile
from pydantic_ai.profiles.deepseek import deepseek_model_profile
from pydantic_ai.profiles.google import google_model_profile
from pydantic_ai.profiles.harmony import harmony_model_profile
from pydantic_ai.profiles.meta import meta_model_profile
from pydantic_ai.profiles.moonshotai import moonshotai_model_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile
from pydantic_ai.profiles.qwen import qwen_model_profile
from pydantic_ai.profiles.zai import zai_model_profile

try:
    from openai import AsyncOpenAI
except ImportError as _import_error:
    raise ImportError(
        'Please install the `openai` package to use the Crusoe provider, '
        'you can use the `openai` optional group — `pip install "pydantic-ai-slim[openai]"`'
    ) from _import_error
else:
    from ._openai_compatible import (
        AsyncHTTPClient as _OpenAIHTTPClient,
        _OpenAISDKProvider,  # pyright: ignore[reportPrivateUsage]
    )


class CrusoeProvider(_OpenAISDKProvider):
    """Provider for Crusoe Serverless Inference API."""

    credential_env_vars = ('CRUSOE_API_KEY',)

    @property
    def name(self) -> str:
        return 'crusoe'

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client(self) -> AsyncOpenAI:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        vendor_to_profile = {
            'meta-llama': meta_model_profile,
            'deepseek-ai': deepseek_model_profile,
            'qwen': qwen_model_profile,
            'google': google_model_profile,
            'openai': harmony_model_profile,  # used for gpt-oss models on Crusoe
            'moonshotai': moonshotai_model_profile,
            'zai': zai_model_profile,
            # Crusoe serves GLM-5.3 as `zai-org/GLM-5.3`; earlier GLM releases were `zai/GLM-5.x`.
            'zai-org': zai_model_profile,
        }

        profile = None
        route_profile = None

        model_name = model_name.lower()
        if '/' in model_name:
            vendor, model_name = model_name.split('/', 1)
            if vendor in vendor_to_profile:
                profile = vendor_to_profile[vendor](model_name)
            if vendor == 'qwen':
                # Qwen's chat template takes a system message only at index 0, so Crusoe rejects a second leading
                # one with "System message must be at the beginning."
                # See https://github.com/pydantic/pydantic-ai/issues/15376.
                route_profile = OpenAIModelProfile(openai_chat_supports_multiple_system_messages=False)

        # `json_schema_transformer` is a fallback (the model family's profile wins if it sets one), as
        # `CrusoeProvider` is always used with `OpenAIChatModel`, which used to unconditionally use
        # `OpenAIJsonSchemaTransformer`.
        # The structured output flags win on top: Crusoe serves every model with guided decoding, so
        # `response_format` works even for families whose own profiles don't claim support for it.
        return merge_profile(
            OpenAIModelProfile(json_schema_transformer=OpenAIJsonSchemaTransformer),
            profile,
            ModelProfile(supports_json_schema_output=True, supports_json_object_output=True),
            route_profile,
            special_token_route_profile('crusoe', model_name),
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
        """Create a new Crusoe provider.

        Args:
            api_key: The API key to use for authentication, if not provided, the `CRUSOE_API_KEY` environment
                variable will be used if available.
            base_url: The base URL to use for requests, if not provided, `https://api.inference.crusoecloud.com/v1` will be used.
            openai_client: An existing `AsyncOpenAI` client to use. If provided, `api_key`, `base_url` and `http_client` must be `None`.
            http_client: An existing `httpx2.AsyncClient` or legacy `httpx.AsyncClient` to use for making HTTP requests.
        """
        api_key = secret_value(api_key)
        api_key = api_key or self.credential_from_env()
        if not api_key and openai_client is None:
            raise UserError(
                'Set the `CRUSOE_API_KEY` environment variable or pass it via '
                '`CrusoeProvider(api_key=...)` to use the Crusoe provider.'
            )

        assert openai_client is None or base_url is None, 'Cannot provide both `openai_client` and `base_url`'
        self._base_url = base_url or 'https://api.inference.crusoecloud.com/v1'
        if openai_client is not None:
            self._client = openai_client
        else:
            self._client = self._create_openai_client(base_url=self.base_url, api_key=api_key, http_client=http_client)

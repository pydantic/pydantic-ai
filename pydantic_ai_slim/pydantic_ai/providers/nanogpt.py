from __future__ import annotations as _annotations

from typing import overload

from pydantic import SecretStr

from pydantic_ai import ModelProfile
from pydantic_ai._utils import secret_value
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles._family import vendor_family_model_profile
from pydantic_ai.profiles._special_tokens import special_token_route_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile
from pydantic_ai.providers import missing_api_key_error

try:
    from openai import AsyncOpenAI
except ImportError as _import_error:
    raise ImportError(
        'Please install the `openai` package to use the NanoGPT provider, '
        'you can use the `openai` optional group: `pip install "pydantic-ai-slim[openai]"`'
    ) from _import_error
else:
    from ._openai_compatible import (
        AsyncHTTPClient as _OpenAIHTTPClient,
        _OpenAISDKProvider,  # pyright: ignore[reportPrivateUsage]
    )

__all__ = ('NanoGPTProvider',)


class NanoGPTProvider(_OpenAISDKProvider):
    """Provider for the [NanoGPT](https://nano-gpt.com) API.

    NanoGPT provides an OpenAI-compatible gateway to models from many labs using a single API key.
    """

    credential_env_vars = ('NANOGPT_API_KEY',)

    @property
    def name(self) -> str:
        return 'nanogpt'

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client(self) -> AsyncOpenAI:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        profile = vendor_family_model_profile(model_name)

        # `OpenAIJsonSchemaTransformer` is the fallback for the OpenAI-compatible API; a family's own transformer wins.
        return merge_profile(
            OpenAIModelProfile(json_schema_transformer=OpenAIJsonSchemaTransformer),
            profile,
            special_token_route_profile('nanogpt', model_name),
        )

    @overload
    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        http_client: _OpenAIHTTPClient | None = None,
    ) -> None: ...

    @overload
    def __init__(self, *, openai_client: AsyncOpenAI) -> None: ...

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        openai_client: AsyncOpenAI | None = None,
        http_client: _OpenAIHTTPClient | None = None,
    ) -> None:
        """Create a new NanoGPT provider.

        Args:
            api_key: The API key to use for authentication. If not provided, the `NANOGPT_API_KEY` environment
                variable will be used if available.
            base_url: The base URL of the NanoGPT API. Defaults to `https://api.nano-gpt.com/api/v1`.
                Override this to use an alternate NanoGPT endpoint such as `https://nano-gpt.com/api/v1`
                or `https://api.nano-gpt.com/api/v1legacy`.
            openai_client: An existing `AsyncOpenAI` client to use. If provided, `base_url` must be `None`.
            http_client: An existing `httpx2.AsyncClient` or legacy `httpx.AsyncClient` to use for making HTTP requests.
        """
        assert openai_client is None or base_url is None, 'Cannot provide both `openai_client` and `base_url`'
        if openai_client is not None:
            self._client = openai_client
            self._base_url = str(openai_client.base_url)
            return

        api_key = secret_value(api_key) or self.credential_from_env()
        if not api_key:
            raise missing_api_key_error(
                'Set the `NANOGPT_API_KEY` environment variable or pass it via `NanoGPTProvider(api_key=...)`'
                ' to use the NanoGPT provider.'
            )

        self._base_url = base_url or 'https://api.nano-gpt.com/api/v1'
        self._client = self._create_openai_client(base_url=self._base_url, api_key=api_key, http_client=http_client)

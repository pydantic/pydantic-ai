from __future__ import annotations as _annotations

from typing import overload

from pydantic import SecretStr

from pydantic_ai import ModelProfile
from pydantic_ai._utils import secret_value
from pydantic_ai.exceptions import UserError
from pydantic_ai.profiles import merge_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile

try:
    from openai import AsyncOpenAI
except ImportError as _import_error:
    raise ImportError(
        'Please install the `openai` package to use the Sarvam provider, '
        'you can use the `openai` optional group — `pip install "pydantic-ai-slim[openai]"`'
    ) from _import_error
else:
    from ._openai_compatible import (
        AsyncHTTPClient as _OpenAIHTTPClient,
        _OpenAISDKProvider,  # pyright: ignore[reportPrivateUsage]
    )


class SarvamProvider(_OpenAISDKProvider):
    """Provider for the [Sarvam AI](https://dashboard.sarvam.ai/) API.

    Sarvam serves an OpenAI-compatible Chat Completions API but authenticates with an
    `api-subscription-key` header rather than `Authorization`, which this provider sets
    for you.
    """

    credential_env_vars = ('SARVAM_API_KEY',)

    @property
    def name(self) -> str:
        return 'sarvam'

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client(self) -> AsyncOpenAI:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        # Sarvam's endpoint accepts `response_format` with a JSON schema, so the
        # OpenAI schema transformer applies unchanged.
        return merge_profile(
            OpenAIModelProfile(
                json_schema_transformer=OpenAIJsonSchemaTransformer,
                supports_json_object_output=True,
            ),
        )

    @overload
    def __init__(self, *, openai_client: AsyncOpenAI) -> None: ...

    @overload
    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        openai_client: None = None,
        http_client: _OpenAIHTTPClient | None = None,
    ) -> None: ...

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        openai_client: AsyncOpenAI | None = None,
        http_client: _OpenAIHTTPClient | None = None,
    ) -> None:
        api_key = secret_value(api_key)
        api_key = api_key or self.credential_from_env()
        if not api_key and openai_client is None:
            raise UserError(
                'Set the `SARVAM_API_KEY` environment variable or pass it via `SarvamProvider(api_key=...)`'
                ' to use the Sarvam provider.'
            )

        assert openai_client is None or base_url is None, 'Cannot provide both `openai_client` and `base_url`'
        self._base_url = base_url or 'https://api.sarvam.ai/v1'
        if openai_client is not None:
            self._client = openai_client
        else:
            self._client = self._create_openai_client(
                base_url=self.base_url,
                api_key=api_key,
                http_client=http_client,
                # Sarvam reads the credential from this header, not from `Authorization`.
                default_headers={'api-subscription-key': api_key or ''},
            )

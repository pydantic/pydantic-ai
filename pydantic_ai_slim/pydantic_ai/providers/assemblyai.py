from __future__ import annotations as _annotations

import os

from pydantic import SecretStr

from pydantic_ai._http import AsyncHTTPClient, create_async_httpx2_client, warn_if_legacy_httpx_client
from pydantic_ai._utils import secret_value
from pydantic_ai.providers import Provider, missing_api_key_error


class AssemblyAIProvider(Provider[AsyncHTTPClient]):
    """Provider for the AssemblyAI API.

    The provider's `client` is a plain async HTTP client authenticated by `api_key` (sent as the
    raw `Authorization: <key>` header, without a `Bearer` prefix) and addressed to `base_url`.
    """

    @property
    def name(self) -> str:
        return 'assemblyai'

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client(self) -> AsyncHTTPClient:
        return self._client

    @property
    def api_key(self) -> str:
        """The resolved API key, sent as the `Authorization` header."""
        return self._api_key

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str = 'https://api.assemblyai.com',
        http_client: AsyncHTTPClient | None = None,
    ) -> None:
        """Create a new AssemblyAI provider.

        Args:
            api_key: The API key to use for authentication. Falls back to the `ASSEMBLYAI_API_KEY`
                environment variable if not provided.
            base_url: The base URL for the AssemblyAI API (default `'https://api.assemblyai.com'`;
                pass `'https://api.eu.assemblyai.com'` for EU data residency).
            http_client: An existing async HTTP client to use. If not provided, a new one is created
                (and closed with the provider).
        """
        api_key = secret_value(api_key) or os.getenv('ASSEMBLYAI_API_KEY')
        if not api_key:
            raise missing_api_key_error(
                'Set the `ASSEMBLYAI_API_KEY` environment variable or pass it via '
                '`AssemblyAIProvider(api_key=...)` to use the AssemblyAI provider.'
            )
        self._api_key = api_key
        self._base_url = base_url.rstrip('/')
        if http_client is None:
            http_client = create_async_httpx2_client()
            self._own_http_client = http_client
            self._http_client_factory = create_async_httpx2_client
        else:
            warn_if_legacy_httpx_client(http_client, consumer='the AssemblyAI provider', stacklevel=2)
        self._client = http_client

    def _set_http_client(self, http_client: AsyncHTTPClient) -> None:
        self._client = http_client

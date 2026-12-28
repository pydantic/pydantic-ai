from __future__ import annotations as _annotations

from pydantic import SecretStr

from pydantic_ai._http import AsyncHTTPClient, create_async_httpx2_client, warn_if_legacy_httpx_client
from pydantic_ai._utils import secret_value
from pydantic_ai.providers import Provider, missing_api_key_error


class DeepgramProvider(Provider[AsyncHTTPClient]):
    """Provider for the Deepgram API.

    The provider's `client` is a plain async HTTP client authenticated by `api_key` (sent as the
    `Authorization: Token <key>` header) and addressed to `base_url`.
    """

    credential_env_vars = ('DEEPGRAM_API_KEY',)

    @property
    def name(self) -> str:
        return 'deepgram'

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client(self) -> AsyncHTTPClient:
        return self._client

    @property
    def api_key(self) -> str:
        """The resolved API key, sent as the `Authorization: Token <key>` header."""
        return self._api_key

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str = 'https://api.deepgram.com',
        http_client: AsyncHTTPClient | None = None,
    ) -> None:
        """Create a new Deepgram provider.

        Args:
            api_key: The API key to use for authentication. Falls back to the `DEEPGRAM_API_KEY`
                environment variable if not provided.
            base_url: The base URL for the Deepgram API (default `'https://api.deepgram.com'`;
                pass `'https://api.eu.deepgram.com'` for EU residency or a self-hosted endpoint).
            http_client: An existing async HTTP client to use. If not provided, a new one is created
                (and closed with the provider).
        """
        api_key = secret_value(api_key) or self.credential_from_env()
        if not api_key:
            raise missing_api_key_error(
                'Set the `DEEPGRAM_API_KEY` environment variable or pass it via '
                '`DeepgramProvider(api_key=...)` to use the Deepgram provider.'
            )
        self._api_key = api_key
        self._base_url = base_url.rstrip('/')
        if http_client is None:
            http_client = create_async_httpx2_client()
            self._own_http_client = http_client
            self._http_client_factory = create_async_httpx2_client
        else:
            warn_if_legacy_httpx_client(http_client, consumer='the Deepgram provider', stacklevel=2)
        self._client = http_client

    def _set_http_client(self, http_client: AsyncHTTPClient) -> None:
        self._client = http_client

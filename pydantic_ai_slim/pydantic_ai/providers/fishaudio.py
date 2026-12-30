from __future__ import annotations as _annotations

import os

from pydantic import SecretStr

from pydantic_ai._http import AsyncHTTPClient, create_async_httpx2_client, warn_if_legacy_httpx_client
from pydantic_ai._utils import secret_value
from pydantic_ai.providers import Provider, missing_api_key_error


class FishAudioProvider(Provider[AsyncHTTPClient]):
    """Provider for the Fish Audio API.

    The provider's `client` is a plain async HTTP client: model classes make their Fish Audio API calls with it,
    authenticated by `Authorization: Bearer <api_key>` and addressed to the `base_url` the provider exposes. (For
    [Fish Audio Agents][pydantic_ai.realtime.fishaudio_agents.FishAudioAgentsRealtimeModel], these are the REST
    calls around the LiveKit WebRTC session: fetching agent and version metadata, optionally syncing client tools
    and publishing a new version, and creating or ending sessions.)
    """

    @property
    def name(self) -> str:
        return 'fishaudio'

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client(self) -> AsyncHTTPClient:
        return self._client

    @property
    def api_key(self) -> str:
        """The resolved API key, sent as `Authorization: Bearer <api_key>` on REST requests."""
        return self._api_key

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str = 'https://api.fish.audio',
        http_client: AsyncHTTPClient | None = None,
    ) -> None:
        """Create a new Fish Audio provider.

        Args:
            api_key: The API key to use for authentication. If not provided, the `FISH_API_KEY`
                environment variable will be used if available. The key is always required: session
                creation and connect-time preflight calls authenticate with it.
            base_url: The base URL for the Fish Audio API. Defaults to `https://api.fish.audio`.
            http_client: An existing async HTTP client to use. If not provided, a new one is created
                (and closed with the provider).
        """
        api_key = secret_value(api_key)
        api_key = api_key or os.getenv('FISH_API_KEY')
        if not api_key:
            raise missing_api_key_error(
                'Set the `FISH_API_KEY` environment variable or pass it via '
                '`FishAudioProvider(api_key=...)` to use the Fish Audio provider.'
            )
        self._api_key = api_key
        self._base_url = base_url.rstrip('/')
        if http_client is None:
            http_client = create_async_httpx2_client()
            self._own_http_client = http_client
            self._http_client_factory = create_async_httpx2_client
        else:
            warn_if_legacy_httpx_client(http_client, consumer='the Fish Audio provider', stacklevel=2)
        self._client = http_client

    def _set_http_client(self, http_client: AsyncHTTPClient) -> None:
        # The HTTP client *is* the provider's client, so a re-created one replaces it directly.
        self._client = http_client

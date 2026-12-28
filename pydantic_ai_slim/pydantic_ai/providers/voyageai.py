from __future__ import annotations as _annotations

from typing import overload

from pydantic import SecretStr

from pydantic_ai._utils import secret_value
from pydantic_ai.exceptions import UserError
from pydantic_ai.providers import Provider

try:
    from voyageai.client_async import AsyncClient
except ImportError as _import_error:  # pragma: lax no cover
    raise ImportError(
        'Please install the `voyageai` package to use the VoyageAI provider, '
        'you can use the `voyageai` optional group — `pip install "pydantic-ai-slim[voyageai]"`'
    ) from _import_error


class VoyageAIProvider(Provider[AsyncClient]):
    """Provider for VoyageAI API."""

    credential_env_vars = ('VOYAGE_API_KEY',)

    @property
    def name(self) -> str:
        return 'voyageai'

    @property
    def base_url(self) -> str:
        return self._client._params.get('base_url') or 'https://api.voyageai.com/v1'  # pyright: ignore[reportPrivateUsage, reportReturnType]

    @property
    def client(self) -> AsyncClient:
        return self._client

    @overload
    def __init__(self, *, voyageai_client: AsyncClient) -> None: ...

    @overload
    def __init__(self, *, api_key: str | SecretStr | None = None, base_url: str | None = None) -> None: ...

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        voyageai_client: AsyncClient | None = None,
    ) -> None:
        """Create a new VoyageAI provider.

        Args:
            api_key: The API key to use for authentication, if not provided, the `VOYAGE_API_KEY` environment variable
                will be used if available.
            base_url: The base URL to use for requests, if not provided, `https://api.voyageai.com/v1` will be used.
            voyageai_client: An existing
                [AsyncClient](https://github.com/voyage-ai/voyageai-python)
                client to use. If provided, `api_key` and `base_url` must be `None`.
        """
        api_key = secret_value(api_key)
        if voyageai_client is not None:
            assert api_key is None, 'Cannot provide both `voyageai_client` and `api_key`'
            assert base_url is None, 'Cannot provide both `voyageai_client` and `base_url`'
            self._client = voyageai_client
        else:
            api_key = api_key or self.credential_from_env()
            if not api_key:
                raise UserError(
                    'Set the `VOYAGE_API_KEY` environment variable or pass it via `VoyageAIProvider(api_key=...)` '
                    'to use the VoyageAI provider.'
                )

            self._client = AsyncClient(api_key=api_key, base_url=base_url)

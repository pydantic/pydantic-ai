from __future__ import annotations as _annotations

import os

import httpx2

from pydantic_ai import ModelProfile
from pydantic_ai._http import AsyncHTTPClient, create_async_httpx2_client
from pydantic_ai.exceptions import UserError
from pydantic_ai.profiles.decision import decision_model_profile
from pydantic_ai.providers import Provider


class SystemOneProvider(Provider[httpx2.AsyncClient]):
    """Provider for the `POST /v1/systemone` decisions API, at a URL of your choosing.

    [`SystemOneModel`][pydantic_ai.models.system_one.SystemOneModel] speaks the API; this provider says where it is
    and how to authenticate. Decision models such as [Contrastive Language Models](https://huggingface.co/Contrastive-LM/CLM-v0.1-8B) and
    [Laya](https://huggingface.co/convaiinnovations/laya) are available over this API, and
    [Ollama](https://ollama.com) runs decision models locally over it at `http://localhost:11434`.
    """

    @property
    def name(self) -> str:
        return 'system-one'

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def client(self) -> httpx2.AsyncClient:
        return self._client

    @property
    def api_key(self) -> str | None:
        """The key sent as a bearer token, if the API needs one."""
        return self._api_key

    @property
    def headers(self) -> dict[str, str]:
        """Headers sent with every request, under any the request's `extra_headers` set."""
        return {}

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        return decision_model_profile(model_name)

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        """Create a new System One provider.

        Args:
            base_url: The URL of the API, with or without a trailing `/v1`. If not provided,
                the `SYSTEM_ONE_BASE_URL` environment variable is used.
            api_key: The API key, sent as a bearer token. If not provided, the
                `SYSTEM_ONE_API_KEY` environment variable is used if set.
            http_client: An existing `httpx2.AsyncClient` to use for making HTTP requests.
        """
        base_url = base_url or os.getenv('SYSTEM_ONE_BASE_URL')
        if not base_url:
            raise UserError(
                'Set the `SYSTEM_ONE_BASE_URL` environment variable or pass it via `SystemOneProvider(base_url=...)` '
                'to point the System One provider at the API.'
            )
        self._base_url = base_url.rstrip('/')
        self._api_key = api_key or os.getenv('SYSTEM_ONE_API_KEY')
        if http_client is None:
            http_client = create_async_httpx2_client()
            self._own_http_client = http_client
            self._http_client_factory = create_async_httpx2_client
        self._client = http_client

    def _set_http_client(self, http_client: AsyncHTTPClient) -> None:
        assert isinstance(http_client, httpx2.AsyncClient)
        self._client = http_client


class OpenRouterSystemOneProvider(SystemOneProvider):
    """Provider for OpenRouter's decisions endpoint, for [`SystemOneModel`][pydantic_ai.models.system_one.SystemOneModel].

    [OpenRouter](https://openrouter.ai) serves decision models from several labs, such as Liquid's, Microsoft's and Perplexity's, over the
    `/v1/systemone` API at `https://openrouter.ai/api/v1/systemone`. It's what `openrouter-decisions:<model>` uses.
    """

    @property
    def name(self) -> str:
        return 'openrouter-decisions'

    @property
    def headers(self) -> dict[str, str]:
        return self._headers

    def __init__(
        self,
        *,
        api_key: str | None = None,
        app_url: str | None = None,
        app_title: str | None = None,
        base_url: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        """Create a new OpenRouter System One provider.

        Args:
            api_key: The OpenRouter API key. If not provided, the `OPENROUTER_API_KEY` environment variable is used.
            app_url: Optional URL for app attribution. Falls back to the `OPENROUTER_APP_URL` environment variable.
            app_title: Optional title for app attribution. Falls back to the `OPENROUTER_APP_TITLE` environment
                variable.
            base_url: The URL of the API, `https://openrouter.ai/api/v1` if not provided.
            http_client: An existing `httpx2.AsyncClient` to use for making HTTP requests.
        """
        api_key = api_key or os.getenv('OPENROUTER_API_KEY')
        if not api_key:
            raise UserError(
                'Set the `OPENROUTER_API_KEY` environment variable or pass it via '
                '`OpenRouterSystemOneProvider(api_key=...)` to use the OpenRouter System One provider.'
            )
        self._headers: dict[str, str] = {}
        if http_referer := app_url or os.getenv('OPENROUTER_APP_URL'):
            self._headers['HTTP-Referer'] = http_referer
        if x_title := app_title or os.getenv('OPENROUTER_APP_TITLE'):
            self._headers['X-Title'] = x_title
        super().__init__(base_url=base_url or 'https://openrouter.ai/api/v1', api_key=api_key, http_client=http_client)

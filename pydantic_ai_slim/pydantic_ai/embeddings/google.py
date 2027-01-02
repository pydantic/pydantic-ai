import warnings
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal, cast

import httpx2

from pydantic_ai import _model_errors
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models import check_allow_model_requests
from pydantic_ai.models._decode_errors import map_decode_errors
from pydantic_ai.models._google_common import caller_api_version, map_google_credential_error
from pydantic_ai.models._transport_errors import transport_error_message
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.usage import RequestUsage

from .base import EmbeddingModel
from .result import EmbeddingResult, EmbedInputType
from .settings import EmbeddingSettings

try:
    from google.auth.exceptions import RefreshError, TransportError
    from google.genai import Client, errors
    from google.genai.types import (
        Content,
        ContentListUnion,
        CountTokensConfig,
        EmbedContentConfig,
        EmbedContentResponse,
        HttpOptions,
        Part,
    )
except ImportError as _import_error:
    raise ImportError(
        'Please install `google-genai` to use the Google embeddings model, '
        'you can use the `google` optional group — `pip install "pydantic-ai-slim[google]"`'
    ) from _import_error


@contextmanager
def _map_api_errors(model_name: str) -> Generator[None]:
    try:
        yield

    except errors.APIError as e:
        if (status_code := e.code) >= 400:
            raise _model_errors.google_status_error(
                model_name,
                status_code=status_code,
                status=e.status if isinstance(e.status, str) else None,
                message=e.message,
                body=cast(object, e.details),  # pyright: ignore[reportUnknownMemberType]
                headers=dict(e.response.headers) if e.response is not None else None,  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
            ) from e

        raise
    except httpx2.HTTPStatusError as e:
        # A retrying transport raises this for a status it gave up on, and `google.genai` lets it through unwrapped.
        raise _model_errors.google_transport_status_error(model_name, e.response) from e
    except httpx2.TransportError as e:
        # `google.genai` doesn't wrap connection errors and timeouts in its own exceptions.
        timeout = isinstance(e, httpx2.TimeoutException)
        raise _model_errors.connection_error(model_name, transport_error_message(e), e, timeout=timeout) from e
    except (TransportError, RefreshError) as e:
        raise map_google_credential_error(model_name, e) from e


LatestGoogleGLAEmbeddingModelNames = Literal[
    'gemini-embedding-2',
    'gemini-embedding-001',
]
"""Latest Gemini API embedding models.

See the [Google Embeddings documentation](https://ai.google.dev/gemini-api/docs/embeddings)
for available models and their capabilities.
"""

LatestGoogleVertexEmbeddingModelNames = Literal[
    'gemini-embedding-2',
    'gemini-embedding-001',
]
"""Latest Google Cloud (formerly known as Vertex AI) embedding models.

See the [Google Cloud Embeddings documentation](https://cloud.google.com/vertex-ai/generative-ai/docs/embeddings/get-text-embeddings)
for available models and their capabilities.
"""

LatestGoogleEmbeddingModelNames = LatestGoogleGLAEmbeddingModelNames | LatestGoogleVertexEmbeddingModelNames
"""All latest Google embedding models (union of Gemini API and Google Cloud models)."""

GoogleEmbeddingModelName = str | LatestGoogleEmbeddingModelNames
"""Possible Google embeddings model names."""


GoogleEmbeddingTask = Literal[
    'search result',
    'question answering',
    'fact checking',
    'code retrieval',
    'classification',
    'clustering',
    'sentence similarity',
    'raw',
]
"""Task the embedding is optimized for, applied as a text prefix by `gemini-embedding-2`.

Unlike other Google embedding models (which condition on the [`google_task_type`][pydantic_ai.embeddings.google.GoogleEmbeddingSettings.google_task_type]
field), `gemini-embedding-2` is conditioned by prepending a task instruction to the input text.

Asymmetric tasks prefix queries and documents differently, so the same task can be used for both
sides of a retrieval pair:

- `'search result'`: retrieval; find documents relevant to a search query (the default).
- `'question answering'`: retrieval; find passages that answer a question.
- `'fact checking'`: retrieval; find evidence that supports or refutes a claim.
- `'code retrieval'`: retrieval; find code relevant to a natural-language query.

Symmetric tasks prefix both inputs the same way, since both sides play the same role:

- `'classification'`: assign inputs to predefined categories.
- `'clustering'`: group inputs by similarity.
- `'sentence similarity'`: measure semantic similarity between inputs.

- `'raw'`: embed the text verbatim, without any prefix.
"""

_SYMMETRIC_TASKS: frozenset[GoogleEmbeddingTask] = frozenset({'classification', 'clustering', 'sentence similarity'})

# The only model that conditions on a task via a text prefix rather than the `task_type` field.
_TASK_PREFIX_MODEL = 'gemini-embedding-2'


_MAX_INPUT_TOKENS: dict[GoogleEmbeddingModelName, int] = {
    'gemini-embedding-001': 2048,
    'gemini-embedding-2-preview': 8192,
    'gemini-embedding-2': 8192,
    'text-embedding-005': 2048,
    'text-multilingual-embedding-002': 2048,
}


class GoogleEmbeddingSettings(EmbeddingSettings, total=False):
    """Settings used for a Google embedding model request.

    All fields from [`EmbeddingSettings`][pydantic_ai.embeddings.EmbeddingSettings] are supported,
    plus Google-specific settings prefixed with `google_`.
    """

    # ALL FIELDS MUST BE `google_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.

    google_task: GoogleEmbeddingTask
    """Task to condition `gemini-embedding-2` on, applied as a text prefix.

    Only supported by `gemini-embedding-2`; on other models it is ignored with a warning (they use
    [`google_task_type`][pydantic_ai.embeddings.google.GoogleEmbeddingSettings.google_task_type] instead).
    When unset on `gemini-embedding-2`, defaults to `'search result'`.

    For asymmetric tasks the prefix depends on `input_type`: a `'query'` becomes `task: {task} | query: {text}`,
    while a `'document'` becomes `title: {title} | text: {text}`, using
    [`google_title`][pydantic_ai.embeddings.google.GoogleEmbeddingSettings.google_title] (or `none` when no
    title is set). Symmetric tasks use the `task: {task} | query: {text}` form for both. `'raw'` embeds the
    text verbatim. See [`GoogleEmbeddingTask`][pydantic_ai.embeddings.google.GoogleEmbeddingTask] for the per-task semantics.
    """

    google_task_type: str
    """The task type for the embedding.

    Overrides the automatic task type selection based on `input_type`.
    See [Google's task type documentation](https://ai.google.dev/gemini-api/docs/embeddings#task-types)
    for available options.
    """

    google_title: str
    """Optional title for the content being embedded.

    Only applicable when task_type is `RETRIEVAL_DOCUMENT`.
    """


@dataclass(init=False)
class GoogleEmbeddingModel(EmbeddingModel):
    """Google embedding model implementation.

    This model works with Google's embeddings API via the `google-genai` SDK,
    supporting both the Gemini API (Google AI Studio) and Google Cloud (formerly known as Vertex AI).

    Example:
    ```python
    from pydantic_ai.embeddings.google import GoogleEmbeddingModel
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.google_cloud import GoogleCloudProvider

    # Using the Gemini API (requires GOOGLE_API_KEY env var)
    model = GoogleEmbeddingModel('gemini-embedding-001', provider=GoogleProvider())

    # Using Google Cloud
    model = GoogleEmbeddingModel(
        'gemini-embedding-001',
        provider=GoogleCloudProvider(project='my-project', location='us-central1'),
    )
    ```
    """

    _model_name: GoogleEmbeddingModelName = field(repr=False)
    _provider: Provider[Client] = field(repr=False)

    def __init__(
        self,
        model_name: GoogleEmbeddingModelName,
        *,
        provider: Literal['google', 'google-cloud'] | Provider[Client] = 'google',
        settings: EmbeddingSettings | None = None,
    ):
        """Initialize a Google embedding model.

        Args:
            model_name: The name of the Google model to use.
                See [Google Embeddings documentation](https://ai.google.dev/gemini-api/docs/embeddings)
                for available models.
            provider: The provider to use for authentication and API access. Can be:

                - `'google'` (default): Uses the Gemini API (Google AI Studio)
                - `'google-cloud'`: Uses Google Cloud (formerly known as Vertex AI)
                - A [`GoogleProvider`][pydantic_ai.providers.google.GoogleProvider] or
                  [`GoogleCloudProvider`][pydantic_ai.providers.google_cloud.GoogleCloudProvider] instance
                  for custom configuration
            settings: Model-specific [`EmbeddingSettings`][pydantic_ai.embeddings.EmbeddingSettings]
                to use as defaults for this model.
        """
        self._model_name = model_name

        if isinstance(provider, str):
            provider = infer_provider(provider)
        self._provider = provider

        super().__init__(settings=settings)

    @property
    def _client(self) -> Client:
        return self._provider.client

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    @property
    def model_name(self) -> GoogleEmbeddingModelName:
        """The embedding model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The embedding model provider."""
        return self._provider.name

    async def embed(
        self, inputs: str | Sequence[str], *, input_type: EmbedInputType, settings: EmbeddingSettings | None = None
    ) -> EmbeddingResult:
        check_allow_model_requests()
        inputs, settings = self.prepare_embed(inputs, settings)
        settings = cast(GoogleEmbeddingSettings, settings)

        if self._model_name == _TASK_PREFIX_MODEL:
            texts, config = self._task_prefix_request(inputs, input_type, settings)
        else:
            texts, config = self._task_type_request(inputs, input_type, settings)

        contents: ContentListUnion = [Content(parts=[Part(text=text)]) for text in texts]
        config.http_options = self._http_options()

        with _map_api_errors(self._model_name), map_decode_errors(self._model_name, errors.UnknownApiResponseError):
            response = await self._client.aio.models.embed_content(
                model=self._model_name,
                contents=contents,
                config=config,
            )

        embeddings: list[list[float]] = [emb.values for emb in (response.embeddings or []) if emb.values is not None]

        return EmbeddingResult(
            embeddings=embeddings,
            inputs=inputs,
            input_type=input_type,
            usage=_map_usage(response, self.system, self.base_url, self._model_name),
            model_name=self._model_name,
            provider_name=self.system,
        )

    def _task_prefix_request(
        self, inputs: Sequence[str], input_type: EmbedInputType, settings: GoogleEmbeddingSettings
    ) -> tuple[Sequence[str], EmbedContentConfig]:
        """The texts and config for `_TASK_PREFIX_MODEL`, which conditions on a task through a prefix on each text."""
        google_task = settings.get('google_task')
        if settings.get('google_task_type') is not None:
            warnings.warn(
                f'`google_task_type` is not supported by `{_TASK_PREFIX_MODEL}` and is ignored; '
                'this model conditions on a task via the `google_task` text prefix instead.',
                UserWarning,
                stacklevel=3,
            )
        task = google_task if google_task is not None else 'search result'
        # `'raw'` opts out of conditioning (verbatim passthrough). Named `'raw'`, not `'none'`:
        # the prefix is applied client-side (no provider API value to mirror, unlike VoyageAI's
        # `'none'` which maps to a null `input_type`), and `'raw'` avoids the `google_task=None`
        # footgun where `None` would silently fall back to the `'search result'` default.
        if task == 'raw':
            texts = inputs
        elif input_type == 'document' and task not in _SYMMETRIC_TASKS:
            title = settings.get('google_title') or 'none'
            texts = [f'title: {title} | text: {text}' for text in inputs]
        else:
            texts = [f'task: {task} | query: {text}' for text in inputs]
        config = EmbedContentConfig(
            task_type=None,
            output_dimensionality=settings.get('dimensions'),
            title=None,
        )
        return texts, config

    def _task_type_request(
        self, inputs: Sequence[str], input_type: EmbedInputType, settings: GoogleEmbeddingSettings
    ) -> tuple[Sequence[str], EmbedContentConfig]:
        """The texts and config for a model that conditions on a task through the `task_type` setting."""
        google_task_type = settings.get('google_task_type')
        if settings.get('google_task') is not None:
            warnings.warn(
                f'`google_task` is only supported by `{_TASK_PREFIX_MODEL}` and is ignored; '
                f'`{self._model_name}` conditions on a task via the `google_task_type` setting instead.',
                UserWarning,
                stacklevel=3,
            )
        if google_task_type is None:
            google_task_type = 'RETRIEVAL_DOCUMENT' if input_type == 'document' else 'RETRIEVAL_QUERY'
        config = EmbedContentConfig(
            task_type=google_task_type,
            output_dimensionality=settings.get('dimensions'),
            title=settings.get('google_title'),
        )
        return inputs, config

    def _http_options(self) -> HttpOptions | None:
        """Per-request HTTP options: the API version a client the caller built is sent on, if it needs one."""
        api_version = caller_api_version(self._client)
        return None if api_version is None else HttpOptions(api_version=api_version)

    async def max_input_tokens(self) -> int | None:
        return _MAX_INPUT_TOKENS.get(self._model_name)

    async def count_tokens(self, text: str) -> int:
        check_allow_model_requests()

        with _map_api_errors(self._model_name), map_decode_errors(self._model_name, errors.UnknownApiResponseError):
            response = await self._client.aio.models.count_tokens(
                model=self._model_name,
                contents=text,
                config=CountTokensConfig(http_options=self._http_options()),
            )

        if response.total_tokens is None:
            raise UnexpectedModelBehavior('Token counting returned no result')  # pragma: no cover
        return response.total_tokens


def _map_usage(
    response: EmbedContentResponse,
    provider: str,
    provider_url: str,
    model: str,
) -> RequestUsage:
    """Map Google embedding response to RequestUsage.

    Usage is measured when the response carries a token count, whichever provider name is configured: either
    client can be passed to either provider. Google Cloud (formerly known as Vertex AI) returns `token_count` in
    embedding statistics. It and the Gemini API also return `prompt_token_count` in the response's usage metadata
    (https://ai.google.dev/api/embeddings), except that some models send none, as `gemini-embedding-001` on the
    Gemini API did when probed
    (https://github.com/pydantic/pydantic-ai/issues/6781#issuecomment-5282261998).
    """
    total_tokens = 0
    usage_reported = False
    if response.embeddings:  # pragma: no branch
        for emb in response.embeddings:
            if emb.statistics and emb.statistics.token_count is not None:
                # Only Google Cloud sends statistics.
                total_tokens += int(emb.statistics.token_count)  # pragma: lax no cover
                usage_reported = True
    # `:batchEmbedContents` reports the tokens once, in `usage_metadata`, not per embedding. google-genai has that field
    # since 3.1.0 (https://github.com/googleapis/python-genai/releases/tag/v3.1.0), and sends several texts on Google
    # Cloud ("Gemini Enterprise" in its changelog) since 3.4.0
    # (https://github.com/googleapis/python-genai/releases/tag/v3.4.0). Before 3.1.0, for one text on Google Cloud, its
    # `_EmbedContentResponse_from_vertex` copies only a non-zero count into the statistics, so a reported zero can't be
    # told from a missing count there (https://github.com/googleapis/python-genai/blob/v3.0.0/google/genai/models.py).
    usage_metadata = getattr(response, 'usage_metadata', None)
    if usage_metadata is not None and usage_metadata.prompt_token_count is not None:
        # The same tokens as the statistics, when both are present.
        total_tokens = total_tokens or usage_metadata.prompt_token_count  # pragma: lax no cover
        usage_reported = True

    return RequestUsage(input_tokens=total_tokens, unmeasured_requests=int(not usage_reported))

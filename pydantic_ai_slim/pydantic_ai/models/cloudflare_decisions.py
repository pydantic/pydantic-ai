from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar, Literal

import httpx2
from pydantic import TypeAdapter, ValidationError

from .._http import to_httpx2_timeout
from ..exceptions import UnexpectedModelBehavior, UserError
from ..messages import ImageUrl
from ..profiles import ModelProfile, ModelProfileSpec
from ..profiles.cloudflare import cloudflare_decisions_model_profile
from ..providers import Provider
from ..providers._cloudflare_http import send_request
from ..providers.cloudflare import CloudflareProvider
from ..settings import ModelSettings
from ..usage import RequestUsage
from . import (
    DownloadedItem,
    _download_item,  # pyright: ignore[reportPrivateUsage]
)
from .decision import (
    DecisionModel,
    DecisionModelSettings,
    DecisionQuestion,
    DecisionRequest,
    DecisionResponse,
    _answer_fits,  # pyright: ignore[reportPrivateUsage]
    _wire,  # pyright: ignore[reportPrivateUsage]
)
from .system_one import (
    _questions_adapter,  # pyright: ignore[reportPrivateUsage]
    _SystemOneResponse,  # pyright: ignore[reportPrivateUsage]
)

__all__ = ('CloudflareDecisionsModel', 'CloudflareDecisionsModelName')

CloudflareDecisionsModelName = Literal['@cf/cloudflare/clef', '@cf/cloudflare/clef-flash'] | str
"""The name of a Clef model served by Cloudflare Workers AI."""

_IMAGE_MEDIA_TYPES = frozenset({'image/png', 'image/jpeg', 'image/webp'})


@dataclass(init=False)
class CloudflareDecisionsModel(DecisionModel[httpx2.AsyncClient]):
    """A [Clef](https://developers.cloudflare.com/workers-ai/models/clef/) decision model on Cloudflare Workers AI.

    See [Cloudflare configuration](../../models/cloudflare.md) for authentication, supported models, and images.
    The adapter forwards `timeout`, `extra_headers`, and `extra_body`. Generic sampling settings, including
    `temperature`, are ignored because Clef does not accept them.

    Apart from `__init__`, all methods are private or match those of the base class.
    """

    supports_image_input: ClassVar[bool] = True
    max_images: ClassVar[int | None] = 4
    max_questions: ClassVar[int | None] = 64
    requires_instructions: ClassVar[bool] = True

    unsupported_settings = DecisionModel.unsupported_settings | {'max_retries'}

    _model_name: CloudflareDecisionsModelName = field(repr=False)
    _provider: Provider[httpx2.AsyncClient] = field(repr=False)
    _api_key: str = field(repr=False)

    def __init__(
        self,
        model_name: CloudflareDecisionsModelName,
        *,
        provider: Literal['cloudflare', 'cloudflare-decisions'] | CloudflareProvider = 'cloudflare-decisions',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize a Cloudflare Decisions model.

        Args:
            model_name: The full Workers AI model ID, such as `@cf/cloudflare/clef-flash`.
            provider: The provider to use for authentication, account URL, and HTTP client:
                `'cloudflare'` or `'cloudflare-decisions'` (the default), which both create one.
            profile: The model profile to use. Defaults to Clef's decision model profile for the model name.
            settings: Model-specific settings used as defaults for this model.
        """
        self._model_name = model_name
        if isinstance(provider, str):
            provider = CloudflareProvider()
        self._provider = provider
        self._api_key = provider.api_key
        super().__init__(settings=settings, profile=profile)

    @property
    def client(self) -> httpx2.AsyncClient:
        """The underlying HTTP client."""
        return self._provider.client

    @property
    def base_url(self) -> str:
        """The account-scoped Cloudflare API base URL."""
        return self._provider.base_url

    @property
    def model_name(self) -> CloudflareDecisionsModelName:
        """The Workers AI model ID."""
        return self._model_name

    @property
    def system(self) -> str:
        """The system / model provider: `'cloudflare-decisions'`, whatever the provider is called.

        It makes the model ID `cloudflare-decisions:<model name>`, which resolves back to this class, and keeps a
        [`CloudflareChatModel`][pydantic_ai.models.cloudflare.CloudflareChatModel] continuing the conversation from
        taking a decision response for one of its own.
        """
        return 'cloudflare-decisions'

    def _provider_model_profile(self) -> ModelProfile:
        # `CloudflareProvider` profiles an unlisted model ID as a chat model, which this endpoint is not.
        return cloudflare_decisions_model_profile(self.model_name)

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        """Send one request to the account's Workers AI run endpoint."""
        body, questions = self._request_body(request, model_settings)
        question_names: dict[str, str] = {}
        if any(_QUESTION_ID.fullmatch(name) is None for name in questions):
            # Field aliases and route labels can exceed Cloudflare's question ID restrictions.
            question_names = {f'q{index}': name for index, name in enumerate(questions)}
            questions = {wire_name: questions[name] for wire_name, name in question_names.items()}
            body['questions'] = {name: _wire(question) for name, question in questions.items()}
        http_request = self._build_request(body, model_settings)
        response = await send_request(self.client, http_request, model_name=self._model_name)
        try:
            parsed = _response_adapter.validate_json(response.content)
        except ValidationError as e:
            raise UnexpectedModelBehavior(f'Invalid response from Cloudflare Workers AI: {e}', response.text) from e
        return _decision_response(parsed.result, questions, question_names, response)

    async def _download_image_input(self, item: ImageUrl) -> DownloadedItem[bytes]:
        return await _download_item(item, data_format='bytes', sends=_IMAGE_MEDIA_TYPES)

    def _request_body(
        self, request: DecisionRequest, model_settings: DecisionModelSettings
    ) -> tuple[dict[str, object], dict[str, DecisionQuestion]]:
        """The JSON body to send, and the questions it asks, which an `extra_body` can override."""
        body: dict[str, object] = {
            'model': self._model_name.rsplit('/', 1)[-1],
            'state': request.state,
            'questions': {name: _wire(question) for name, question in request.questions.items()},
        }
        for image in request.images:
            if image.media_type not in _IMAGE_MEDIA_TYPES:
                raise UserError(f'Cloudflare Clef supports PNG, JPEG, and WebP images; got {image.media_type!r}.')
        if request.images:
            body['images'] = [image.data_uri for image in request.images]

        questions = request.questions
        image_count = len(request.images)
        if (extra_body := model_settings.get('extra_body')) is not None:
            try:
                overrides = _extra_body_adapter.validate_python(extra_body)
                body.update(overrides)
                if 'questions' in overrides:
                    questions = _questions_adapter.validate_python(body['questions'])
                if 'images' in overrides:
                    image_count = len(_images_adapter.validate_python(body['images']))
            except (ValidationError, TypeError) as e:
                raise UserError(f'Cannot validate the Cloudflare `extra_body` override: {e}') from e
        self._check_request_limits(image_count=image_count, question_count=len(questions))
        return body, questions

    def _build_request(self, body: dict[str, object], model_settings: DecisionModelSettings) -> httpx2.Request:
        timeout = model_settings.get('timeout')
        try:
            headers = httpx2.Headers(model_settings.get('extra_headers') or {})
            if 'Authorization' not in headers:
                headers['Authorization'] = f'Bearer {self._api_key}'
            return self.client.build_request(
                'POST',
                f'{self.base_url}/ai/run/{self._model_name}',
                json=body,
                headers=headers,
                timeout=httpx2.USE_CLIENT_DEFAULT if timeout is None else to_httpx2_timeout(timeout),
            )
        except (TypeError, ValueError) as e:
            raise UserError(f'Could not send this request to Cloudflare Workers AI: {e}') from e


def _decision_response(
    result: _SystemOneResponse,
    questions: Mapping[str, DecisionQuestion],
    question_names: Mapping[str, str],
    response: httpx2.Response,
) -> DecisionResponse:
    """Check each answer against the question it was asked as, then restore the caller's question names."""
    if result.answers.keys() != questions.keys():
        raise UnexpectedModelBehavior(
            'Invalid response from Cloudflare Workers AI: answer names do not match the questions', response.text
        )
    for name, question in questions.items():
        answer = result.answers[name]
        if not _answer_fits(question, answer):
            raise UnexpectedModelBehavior(
                f'Invalid response from Cloudflare Workers AI: answer {name!r} does not match its question: {answer!r}',
                response.text,
            )
    return DecisionResponse(
        answers={question_names.get(name, name): answer for name, answer in result.answers.items()},
        model_name=result.model,
        usage=RequestUsage(input_tokens=result.usage.input_tokens, output_tokens=result.usage.output_tokens),
        provider_response_id=response.headers.get('cf-ai-req-id'),
    )


@dataclass(kw_only=True)
class _CloudflareResponse:
    result: _SystemOneResponse


_QUESTION_ID = re.compile(r'[A-Za-z0-9_.-]{1,100}')
_response_adapter = TypeAdapter(_CloudflareResponse)
_extra_body_adapter = TypeAdapter(dict[str, object])
_images_adapter = TypeAdapter(list[str])

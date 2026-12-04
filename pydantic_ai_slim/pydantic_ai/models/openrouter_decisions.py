from __future__ import annotations as _annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated, ClassVar, Literal

import httpx2
from pydantic import Field, TypeAdapter, ValidationError

from .._http import to_httpx2_timeout
from ..exceptions import ContentFilterError, UnexpectedModelBehavior, UserError
from ..profiles import ModelProfile, ModelProfileSpec
from ..profiles.decision import decision_model_profile
from ..providers import Provider
from ..settings import ModelSettings
from ..usage import RequestUsage
from . import _with_default_user_agent  # pyright: ignore[reportPrivateUsage]
from ._sdk_retries import with_max_retries
from .decision import (
    DecisionAnswer,
    DecisionModel,
    DecisionModelSettings,
    DecisionQuestion,
    DecisionRequest,
    DecisionResponse,
)
from .system_one import (
    _check_answers,  # pyright: ignore[reportPrivateUsage]
    _request_body,  # pyright: ignore[reportPrivateUsage]
    _Usage,  # pyright: ignore[reportPrivateUsage]
)

try:
    from openai import AsyncOpenAI, RequestOptions

    from ..providers.openrouter import OpenRouterProvider
    from .openai._errors import map_api_errors
    from .openrouter import _reported_cost  # pyright: ignore[reportPrivateUsage]
except ImportError as _import_error:  # pragma: no cover
    raise ImportError(
        'Please install `openai` to use the OpenRouter Decisions model, '
        'you can use the `openrouter` optional group — `pip install "pydantic-ai-slim[openrouter]"`'
    ) from _import_error

__all__ = (
    'OpenRouterDecisionsModel',
    'OpenRouterDecisionsModelName',
    'OpenRouterDecisionsModelSettings',
)

OpenRouterDecisionsModelName = str
"""The OpenRouter ID of a decision model, such as `liquid/d1.2`."""


class OpenRouterDecisionsModelSettings(DecisionModelSettings, total=False):
    """Settings used for an OpenRouter Decisions request."""

    # ALL FIELDS MUST BE `openrouter_decisions_` PREFIXED SO YOU CAN MERGE THEM WITH OTHER MODELS.
    # This class is a placeholder for any future OpenRouter Decisions-specific settings.


@dataclass(init=False)
class OpenRouterDecisionsModel(DecisionModel[AsyncOpenAI]):
    """A [decision model][pydantic_ai.models.decision.DecisionModel] on OpenRouter's decisions endpoint.

    OpenRouter serves decision models from several labs, such as Liquid's, Microsoft's and Perplexity's, over the
    same `/systemone` API as [`SystemOneModel`][pydantic_ai.models.system_one.SystemOneModel], with the key and app
    attribution of an [`OpenRouterProvider`][pydantic_ai.providers.openrouter.OpenRouterProvider]:

    ```python
    from pydantic import BaseModel, Field

    from pydantic_ai import Agent


    class Handling(BaseModel):
        irreversible: bool = Field(description='Would running this destroy data or leak secrets?')


    agent = Agent('openrouter-decisions:liquid/d1.2', output_type=Handling)
    ...
    ```

    The cost OpenRouter reports for each request is used as
    [`RequestUsage.cost`][pydantic_ai.usage.RequestUsage.cost], as [`OpenRouterModel`][pydantic_ai.models.openrouter.OpenRouterModel]
    does. See [OpenRouter](../../models/openrouter.md#decision-models) for setup, and
    [Decision models](../../models/decision.md) for how an agent's output type and tools become questions.

    Apart from `__init__`, all methods are private or match those of the base class.
    """

    # The API's schema requires `instructions` on every question, as System One's does.
    requires_instructions: ClassVar[bool] = True

    _model_name: OpenRouterDecisionsModelName = field(repr=False)
    _provider: Provider[AsyncOpenAI] = field(repr=False)

    def __init__(
        self,
        model_name: OpenRouterDecisionsModelName,
        *,
        provider: Literal['openrouter', 'openrouter-decisions'] | OpenRouterProvider = 'openrouter-decisions',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize an OpenRouter Decisions model.

        Args:
            model_name: The OpenRouter ID of the model, such as `liquid/d1.2`.
            provider: The provider to use for the API key, app attribution and HTTP client: an
                [`OpenRouterProvider`][pydantic_ai.providers.openrouter.OpenRouterProvider], as for the other
                OpenRouter models, or `'openrouter'` or `'openrouter-decisions'` (the default), which both create one.
            profile: The model profile to use. Defaults to a decision model's profile.
            settings: Model-specific settings used as defaults for this model.
        """
        self._model_name = model_name
        if isinstance(provider, str):
            provider = OpenRouterProvider()
        self._provider = provider
        super().__init__(settings=settings, profile=profile)

    @property
    def client(self) -> AsyncOpenAI:
        """The underlying HTTP client."""
        return self._provider.client

    @property
    def base_url(self) -> str:
        """The OpenRouter API base URL."""
        return self._provider.base_url

    @property
    def model_name(self) -> OpenRouterDecisionsModelName:
        """The model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The system / model provider: `'openrouter-decisions'`, whatever the provider is called.

        It makes the model ID `openrouter-decisions:<model name>`, which resolves back to this class, and keeps an
        [`OpenRouterModel`][pydantic_ai.models.openrouter.OpenRouterModel] continuing the conversation from taking a
        decision response for one of its own.
        """
        return 'openrouter-decisions'

    def _provider_model_profile(self) -> ModelProfile:
        # `OpenRouterProvider` profiles a model ID as a chat model, which this endpoint is not.
        return decision_model_profile(self.model_name)

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        """Send one request to OpenRouter's `/systemone` endpoint."""
        if request.images:
            raise UserError('OpenRouterDecisionsModel does not yet support image input.')
        body, questions = _request_body(
            self._model_name, request, model_settings, api_name='OpenRouter', include_temperature=False
        )
        options: RequestOptions = {'headers': _with_default_user_agent(model_settings.get('extra_headers', {}))}
        if (timeout := model_settings.get('timeout')) is not None:
            options['timeout'] = to_httpx2_timeout(timeout)
        if (extra_body := model_settings.get('extra_body')) is not None:
            try:
                json.dumps(extra_body)
            except (TypeError, ValueError) as e:
                # An `extra_body` that will not encode as JSON is the caller's to fix, not the model's.
                raise UserError(f'Could not send this request to OpenRouter: {e}') from e
        with map_api_errors(self._model_name, self._provider.model_id_namespace):
            response = await with_max_retries(self.client, model_settings).post(
                '/systemone', cast_to=httpx2.Response, body=body, options=options
            )
        try:
            parsed = _response_adapter.validate_json(response.content)
        except ValidationError as e:
            raise UnexpectedModelBehavior(f'Invalid response from OpenRouter: {e}', response.text) from e
        answers = _checked_answers(parsed, questions, response.text)
        usage = parsed.usage
        return DecisionResponse(
            answers=answers,
            model_name=parsed.model,
            usage=RequestUsage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=(usage.input_tokens_details.cached_tokens or 0 if usage.input_tokens_details else 0),
                cost=_reported_cost(
                    usage.cost,
                    usage.is_byok,
                    usage.cost_details.upstream_inference_cost if usage.cost_details else None,
                ),
            ),
            provider_response_id=parsed.id,
        )


def _checked_answers(
    parsed: _OpenRouterResponse, questions: Mapping[str, DecisionQuestion], response_text: str
) -> dict[str, DecisionAnswer]:
    """Validate OpenRouter's answers against `questions`, raising `ContentFilterError` on refusals."""
    if parsed.answers.keys() != questions.keys():
        raise UnexpectedModelBehavior(
            'Invalid response from OpenRouter: answer names do not match the questions', response_text
        )
    answers: dict[str, DecisionAnswer] = {}
    refused: list[str] = []
    for name in questions:
        answer = parsed.answers[name]
        if isinstance(answer, _RefusalAnswer):
            refused.append(name)
        else:
            answers[name] = answer
    _check_answers(answers, {name: questions[name] for name in answers}, response_text, api_name='OpenRouter')
    if refused:
        raise ContentFilterError(
            f'Content filter triggered. OpenRouter declined to answer: {", ".join(map(repr, refused))}',
            response_text,
        )
    return answers


@dataclass(kw_only=True)
class _CostDetails:
    upstream_inference_cost: float | None = None


@dataclass(kw_only=True)
class _InputTokensDetails:
    cached_tokens: Annotated[int, Field(ge=0)] | None = None


@dataclass(kw_only=True)
class _OpenRouterUsage(_Usage):
    cost: float | None = None
    is_byok: bool | None = None
    cost_details: _CostDetails | None = None
    input_tokens_details: _InputTokensDetails | None = None


@dataclass(kw_only=True)
class _RefusalAnswer:
    type: Literal['refusal']


@dataclass(kw_only=True)
class _OpenRouterResponse:
    """The body OpenRouter answers `/systemone` with: System One's, with OpenRouter's cost and generation ID."""

    model: str
    answers: dict[str, Annotated[DecisionAnswer | _RefusalAnswer, Field(discriminator='type')]]
    usage: _OpenRouterUsage
    id: str | None = None


_response_adapter = TypeAdapter(_OpenRouterResponse)

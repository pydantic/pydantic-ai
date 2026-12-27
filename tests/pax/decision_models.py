"""Stub decision models, and plugin hosts with the `run.decision_model` setting, for the plugins that read it."""

import io

from pydantic import BaseModel, JsonValue
from rich.console import Console

from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models import Model
from pydantic_ai.models.decision import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionModel,
    DecisionModelSettings,
    DecisionRequest,
    DecisionResponse,
    NoulAnswer,
    NoulQuestion,
)
from pydantic_ai.models.system_one import SystemOneModel
from pydantic_ai.providers.system_one import SystemOneProvider
from pydantic_ai_pax.plugins import LoadedPlugin, Plugin, PluginHost, Transcript, collect

NAME = 'system-one:nimble'


class StubDecisionModel(DecisionModel[None]):
    """Answers yes with 0.8, and picks the first option with 0.7, the rest sharing what is left."""

    max_choice_options = 26
    max_score_levels = 26

    @property
    def model_name(self) -> str:
        return 'stub'

    @property
    def system(self) -> str:
        return 'stub'

    @property
    def base_url(self) -> str:
        return 'http://decisions.example'

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        answers: dict[str, DecisionAnswer] = {}
        for name, question in request.questions.items():
            if isinstance(question, NoulQuestion):
                answers[name] = NoulAnswer(noul=0.8)
                continue
            assert isinstance(question, ChoiceQuestion)
            first, *rest = question.criteria
            probabilities = {first: 0.7, **{option: 0.3 / len(rest) for option in rest}}
            answers[name] = ChoiceAnswer(choice=first, confidence=0.4, probabilities=probabilities)
        return DecisionResponse(answers=answers, model_name=self.model_name)


class BrokenDecisionModel(StubDecisionModel):
    """Fails every request with `error`, by default an answer the run cannot read, counting the requests."""

    def __init__(self, error: Exception | None = None) -> None:
        super().__init__()
        self.error = error or UnexpectedModelBehavior('Invalid System One answer.')
        self.judged = 0

    async def decide(self, request: DecisionRequest, model_settings: DecisionModelSettings) -> DecisionResponse:
        self.judged += 1
        raise self.error


def http_judge() -> SystemOneModel:
    """A decision model with an HTTP client of its own, which entering and leaving it closes."""
    return SystemOneModel('nimble', provider=SystemOneProvider(base_url='http://decisions.example'))


def decision_host(
    name: str,
    *,
    decision_model: str | None,
    judge: Model | str,
    console: Console | None = None,
    conversation: Transcript | None = None,
    **settings: JsonValue,
) -> PluginHost[None]:
    """A host whose `run.decision_model` setting is `decision_model`, which resolves to `judge`."""

    async def resolve(model: str) -> Model | str:
        assert model == NAME
        return judge

    return PluginHost[None](
        name=name,
        console=console or Console(file=io.StringIO()),
        settings=dict(settings),
        conversation=conversation,
        setting=lambda key: {'run.decision_model': decision_model}[key],
        resolve_model=resolve,
    )


async def load_prepared(plugin: type[Plugin[BaseModel, None]], host: PluginHost[None]) -> LoadedPlugin[None]:
    """Load `plugin` as the loader does, `prepare` included."""
    loaded = plugin.from_host(host)
    await loaded.prepare()
    return collect(loaded)

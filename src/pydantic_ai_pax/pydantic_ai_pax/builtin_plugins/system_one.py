"""Ask a System One decision model about a text, and search code by behavior with it.

The built-in `system_one` plugin. While the `decision_model` setting names a model, such as
`system-one:nimble`, it adds the `system_one` tool and harness `SmartSearch` judged by that model, and the
`compaction` plugin puts harness `RelevanceCompaction` on it first in its chain. Unset, it adds nothing.
The model's endpoint and key are its `/model settings` (`base_url`, and `api_key` naming a `/keys` entry),
else `SYSTEM_ONE_BASE_URL` and `SYSTEM_ONE_API_KEY`.
"""

from collections.abc import Sequence
from typing import Annotated, TypeVar

from anyio import to_thread
from pydantic import Field, TypeAdapter

from pydantic_ai import Agent, Choices, ModelRetry, RunContext
from pydantic_ai.capabilities import AgentCapability, Toolset
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model, infer_model
from pydantic_ai.output import OutputSpec
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.smart_search import SmartSearch
from pydantic_ai_pax.plugins import DepsT, NoSettings, Plugin, PluginHost

DECISION_MODEL = 'decision_model'
"""The setting naming the decision model."""

_PROBABILITIES = TypeAdapter(dict[str, float])
OutputT = TypeVar('OutputT')


async def decision_model(host: PluginHost[DepsT]) -> Model | None:
    """The `decision_model` setting's model, built with its saved settings; `None` while unset.

    Built now, so a model with no endpoint raises `UserError` at load rather than on a later request.
    """
    try:
        name = host.setting(DECISION_MODEL)
    except KeyError:  # A host without Pax's settings, such as `open_stock_agent`'s.
        return None
    if not isinstance(name, str):
        return None
    model = await host.resolve_model(name)
    if isinstance(model, Model):
        return model
    try:
        return await to_thread.run_sync(infer_model, model)
    except UserError as exc:
        raise UserError(f'{exc} Or set base_url in /model settings {name}.') from None


def _agent(model: Model, output_type: OutputSpec[OutputT]) -> Agent[None, OutputT]:
    agent = Agent(model, output_type=output_type)
    # The text can be anything the agent read, so keep it out of global instrumentation, as harness judges do.
    agent.instrument = False
    return agent


def system_one_toolset(model: Model) -> FunctionToolset[DepsT]:
    """The `system_one` tool, answered by `model`."""

    async def system_one(
        ctx: RunContext[DepsT], text: str, question: str, options: list[str] | None = None
    ) -> dict[str, float]:
        """Ask a decision model a question about `text`, and get the probability of each answer.

        It answers in one fast request and writes nothing: use it for a judgment, such as whether a log shows
        a failure or which of several labels fits a text, not for anything that needs reasoning or prose.

        Args:
            ctx: The run, whose usage the request counts toward.
            text: What the question is about.
            question: A yes/no question, such as 'Does this log show a failure?', or with `options`,
                which one fits, such as 'Which team owns this ticket?'.
            options: Two or more answers to pick from; leave out for a yes/no question.
        """
        # The run's own limits, as each request counts toward its usage; without them, the run has none.
        limits = ctx.usage_limits or UsageLimits(request_limit=None)
        if options is None:
            yes = _agent(model, Annotated[float, Field(ge=0, le=1, description=question)])
            probability = (await yes.run(text, usage=ctx.usage, usage_limits=limits)).output
            return {'yes': probability, 'no': 1 - probability}
        if len(set(options)) < 2:
            raise ModelRetry('Give at least two options, or none for a yes/no question.')
        choice = _agent(model, Choices(options, description=question))
        result = await choice.run(text, usage=ctx.usage, usage_limits=limits)
        details = result.response.provider_details or {}
        return _PROBABILITIES.validate_python(details['probabilities']['response'])

    return FunctionToolset([system_one])


class SystemOnePlugin(Plugin[NoSettings, DepsT]):
    """`system_one` and `smart_search` on the `decision_model` setting's model, while it is set."""

    def __init__(self, host: PluginHost[DepsT], settings: NoSettings) -> None:
        super().__init__(host, settings)
        self.model: Model | None = None

    async def prepare(self) -> None:
        self.model = await decision_model(self.host)

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        if self.model is None:
            return ()
        return (SmartSearch[DepsT](model=self.model), Toolset[DepsT](system_one_toolset(self.model)))

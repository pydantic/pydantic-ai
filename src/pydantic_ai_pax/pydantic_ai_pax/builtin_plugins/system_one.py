"""Ask a decision model about a text, and search code by behavior with it.

The built-in `system_one` plugin. While the `run.decision_model` setting names a model, such as
`system-one:nimble` or `typesafe:jev-latest`, it adds the `system_one` tool and harness `SmartSearch` judged by that model. The
`compaction` plugin reads the same setting for harness `RelevanceCompaction`. Unset, it adds nothing.
A System One model's endpoint and key are its `/model settings` (`base_url`, and `api_key` naming a `/keys`
entry), else `SYSTEM_ONE_BASE_URL` and `SYSTEM_ONE_API_KEY`.
"""

from collections.abc import Sequence
from contextlib import AsyncExitStack
from typing import Annotated, TypeVar

from pydantic import Field, TypeAdapter

from pydantic_ai import Agent, AgentRunResult, Choices, ModelRetry, RunContext
from pydantic_ai.capabilities import AgentCapability, Toolset
from pydantic_ai.capabilities._internal_agent import parent_egress
from pydantic_ai.exceptions import (
    ModelAPIError,
    ToolFailed,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.framing import second_model_prompt
from pydantic_ai.models import Model
from pydantic_ai.output import OutputSpec
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness._judge import claim_request, claimed_request_limits
from pydantic_ai_harness._usage import has_request_room
from pydantic_ai_harness.smart_search import SmartSearch
from pydantic_ai_pax.models.decision_model import decision_model
from pydantic_ai_pax.plugins import DepsT, NoSettings, Plugin, PluginHost, SessionEnd

_PROBABILITIES = TypeAdapter(dict[str, float])
OutputT = TypeVar('OutputT')


async def _ask(
    model: Model, output_type: OutputSpec[OutputT], text: str, ctx: RunContext[DepsT]
) -> AgentRunResult[OutputT]:
    """One judgment of `text`, counted toward the run's usage and limits; a failure goes back to the model.

    Its request is claimed before it is sent, as harness judges claim theirs, so parallel calls share the run's
    `request_limit`, and one request is always left for the model's next step.
    """
    # One request per judgment: a retry would spend a request the run did not ask for.
    agent = Agent(model, output_type=output_type, retries=0)
    # The text can be anything the agent read, so keep it out of global instrumentation.
    agent.instrument = False
    if not has_request_room(ctx):
        raise ToolFailed('`system_one` failed: the run has no request left to spare for it.')
    try:
        claim_request(ctx)
        try:
            with second_model_prompt():
                return await agent.run(
                    text,
                    usage=ctx.usage,
                    usage_limits=claimed_request_limits(ctx.usage_limits),
                    capabilities=parent_egress(ctx),
                )
        finally:
            ctx.usage.requests -= 1  # The nested run counted its own request.
    except UserError as exc:  # Such as more options than the model takes.
        raise ModelRetry(str(exc)) from exc
    except (ModelAPIError, UnexpectedModelBehavior, UsageLimitExceeded) as exc:  # Such as a server that isn't running.
        raise ToolFailed(f'`system_one` failed: {type(exc).__name__}: {exc}') from exc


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
        if options is None:
            yes = await _ask(model, Annotated[float, Field(ge=0, le=1, description=question)], text, ctx)
            return {'yes': yes.output, 'no': 1 - yes.output}
        if len(set(options)) < 2:
            raise ModelRetry('Give at least two options, or none for a yes/no question.')
        result = await _ask(model, Choices(options, description=question), text, ctx)
        details = result.response.provider_details
        assert details is not None, 'a decision model reports the probabilities of a pick-one'
        return _PROBABILITIES.validate_python(details['probabilities']['response'])

    return FunctionToolset([system_one])


class SystemOnePlugin(Plugin[NoSettings, DepsT]):
    """`system_one` and `smart_search` on the `run.decision_model` setting's model, while it is set."""

    def __init__(self, host: PluginHost[DepsT], settings: NoSettings) -> None:
        super().__init__(host, settings)
        self.model: Model | None = None
        self._models = AsyncExitStack()

    async def prepare(self) -> None:
        self.model = await decision_model(self.host, self._models)

    async def on_session_end(self, event: SessionEnd) -> None:
        await self._models.aclose()

    def get_capabilities(self) -> Sequence[AgentCapability[DepsT]]:
        if self.model is None:
            return ()
        return (SmartSearch[DepsT](model=self.model), Toolset[DepsT](system_one_toolset(self.model)))

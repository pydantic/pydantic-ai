"""Functions whose parameters are only counted can be hinted with `TYPE_CHECKING`-only imports on Python 3.14+.

This module has no `from __future__ import annotations`, which would turn every hint into a string that
`inspect.signature` never evaluates.
"""

import sys
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Literal

import pytest

from pydantic_ai import Agent, Choice, Choices, FunctionToolset
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequest, StatePart, SystemPromptPart
from pydantic_ai.models.test import TestModel
from pydantic_graph import GraphBuilder, StepContext

from .realtime.test_webrtc import SAMPLE_SDP_OFFER, _SignalingModel  # pyright: ignore[reportPrivateUsage]

if TYPE_CHECKING:
    from decimal import Decimal

    from temporalio.workflow import ActivityConfig

    from pydantic_ai import DeferredToolRequests, DeferredToolResults, RunContext
    from pydantic_ai.agent import AbstractAgent
    from pydantic_ai.realtime import WebRTCAnswer
    from pydantic_ai.toolsets import AbstractToolset

    LazyInt = int

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 14), reason='an unquoted `TYPE_CHECKING`-only hint needs PEP 649'
)


def first_request(agent: Agent[None, str]) -> ModelRequest:
    request = agent.run_sync('Hello').all_messages()[0]
    assert isinstance(request, ModelRequest)
    return request


def test_system_prompt_function():
    agent = Agent(TestModel())

    @agent.system_prompt
    def system_prompt(ctx: RunContext) -> str:
        return f'Step {ctx.run_step}.'

    parts = first_request(agent).parts
    assert [part.content for part in parts if isinstance(part, SystemPromptPart)] == ['Step 0.']


def test_instructions_function():
    agent = Agent(TestModel())

    @agent.instructions
    def instructions(ctx: RunContext) -> str:
        return f'Step {ctx.run_step}.'

    assert first_request(agent).instructions == 'Step 1.'


def test_state_function():
    agent = Agent(TestModel())

    @agent.state(authority='operator')
    def mode(ctx: RunContext) -> str:
        return f'step {ctx.run_step}'

    parts = first_request(agent).parts
    assert [part.text for part in parts if isinstance(part, StatePart)] == ['step 1']


def test_output_validator_function():
    agent = Agent(TestModel(custom_output_text='done'))

    @agent.output_validator
    def validate(ctx: RunContext, output: str) -> str:
        return f'{output} at step {ctx.run_step}'

    assert agent.run_sync('Hello').output == 'done at step 1'


def test_deferred_tool_token_handler():
    tokens: list[str] = []

    def handler(ctx: RunContext, requests: DeferredToolRequests, token: str) -> DeferredToolResults:
        tokens.append(token)
        return requests.build_results(approve_all=True)

    agent = Agent(TestModel(), capabilities=[HandleDeferredToolCalls(handler=handler)])

    @agent.tool_plain(requires_approval=True)
    def delete_file() -> str:
        return 'deleted'

    assert agent.run_sync('Hello').output == '{"delete_file":"deleted"}'
    assert len(tokens) == 1


def test_callable_choice_value_requiring_arguments():
    def one(value: int) -> Decimal:
        return value  # pyright: ignore[reportReturnType]

    with pytest.raises(UserError, match='requires some'):
        Choice(value=one)


def test_callable_choice_value():
    def one() -> Decimal:
        return 1  # pyright: ignore[reportReturnType]

    agent = Agent(TestModel(), output_type=Choices({'one': Choice(value=one)}))

    assert agent.run_sync('Hello').output == 1


def test_hint_that_raises_another_error_is_left_to_the_caller():
    """Only a `NameError` is worked around: `Choice` keeps accepting a value whose hint raises a `TypeError`."""

    class Later:
        pass

    def pick(value: str | 'Later') -> object:  # pyright: ignore[reportGeneralTypeIssues]
        return value

    Choice(value=pick)


@pytest.mark.skipif(find_spec('temporalio') is None, reason='temporal not installed')
def test_temporalize_toolset_func():
    from pydantic_ai.durable_exec.temporal import TemporalAgent  # pyright: ignore[reportDeprecated]

    prepared: list[str | None] = []

    def prepare(
        toolset: AbstractToolset,
        activity_name_prefix: str,
        activity_config: ActivityConfig,
        tool_activity_config: dict[str, ActivityConfig | Literal[False]],
        deps_type: type[Any],
        run_context_type: type[Any],
        agent: AbstractAgent[object, Any] | None,
    ) -> AbstractToolset:
        prepared.append(toolset.id)
        return toolset

    toolset = FunctionToolset(id='tools')
    with pytest.warns(PydanticAIDeprecationWarning):
        TemporalAgent(Agent(TestModel(), name='lazy', toolsets=[toolset]), temporalize_toolset_func=prepare)  # pyright: ignore[reportDeprecated]

    assert 'tools' in prepared


async def test_graph_join_reducer():
    g = GraphBuilder(output_type=int)

    @g.step
    async def source(ctx: StepContext[None, None, None]) -> list[int]:
        return [1, 2]

    @g.step
    async def process(ctx: StepContext[None, None, int]) -> int:
        return ctx.inputs

    def add(current: LazyInt, inputs: LazyInt) -> int:
        return current + inputs

    total = g.join(add, initial=0)
    g.add(
        g.edge_from(g.start_node).to(source),
        g.edge_from(source).map().to(process),
        g.edge_from(process).to(total),
        g.edge_from(total).to(g.end_node),
    )

    assert await g.build().run() == 3


class LazyHintSignalingModel(_SignalingModel):
    async def answer_webrtc_offer(self, sdp_offer: str, **kwargs: Any) -> WebRTCAnswer:
        return await super().answer_webrtc_offer(sdp_offer, **kwargs)


async def test_realtime_model_answer_webrtc_offer_override():
    model = LazyHintSignalingModel()
    history = [ModelRequest.user_text_prompt('Earlier')]

    await Agent().realtime(model, message_history=history).answer_webrtc_offer(SAMPLE_SDP_OFFER)

    assert model.message_history

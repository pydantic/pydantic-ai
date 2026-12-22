"""Replay patches on AWS Lambda: a marker step for executions that take the patch, nothing for those that don't.

Lambda identifies each recorded operation by its position, so an execution recorded before a patch must replay
without the marker, or every later step would move one position along.
"""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator, Callable
from contextlib import nullcontext
from dataclasses import dataclass, field, fields

import pytest
from aws_durable_execution_sdk_python.config import StepConfig
from aws_durable_execution_sdk_python.context import DurableContext
from aws_durable_execution_sdk_python.lambda_service import Operation as SDKOperation
from aws_durable_execution_sdk_python.state import CheckpointedResult
from pydantic import BaseModel

from pydantic_ai import Agent, RunContext, capture_run_messages
from pydantic_ai.capabilities import AbstractCapability, ModelFallback
from pydantic_ai.durable_exec import _patches as patches
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ModelResponse, TextPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, run_durable
from tests.rejected_response_utils import ANNOUNCEMENT, ANSWER, always_announce, answer, is_announcement

from .conftest import FakeDurableContext

MARKER = 'pydantic_ai:patch:tests:replay_patch'
MARKER_FALLBACK = 'pydantic_ai:patch:pydantic_ai:model_fallback_judges_streamed_responses'
MARKER_STREAMED_TOOL_RESULTS = 'pydantic_ai:patch:pydantic_ai:streamed_tool_results'


@dataclass
class _AsksReplayPatch(AbstractCapability[None]):
    """Asks whether the run takes a patched path as it starts, as code that adds steps behind a patch would.

    `asks=False` stands in for the code before the patch, which never asked.
    """

    asks: bool = True
    answers: list[bool] = field(default_factory=list[bool])

    async def before_run(self, ctx: RunContext[None]) -> None:
        if self.asks:
            self.answers.append(await replay_patched(ctx, 'tests:replay_patch'))


def _agent(capability: _AsksReplayPatch) -> Agent[None, str]:
    return Agent(
        FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('done')]), model_name='fn'),
        name='patched',
        deps_type=type(None),
        capabilities=[capability, AWSLambdaDurability()],
    )


def test_an_execution_started_with_the_patch_records_the_marker_and_replays_it() -> None:
    capability = _AsksReplayPatch()
    agent = _agent(capability)

    first = FakeDurableContext()
    assert run_durable(lambda: agent.run('go'), context=first).output == 'done'
    assert capability.answers == [True]
    assert first.step_names == [MARKER, 'patched__model.request']

    capability.answers.clear()
    resumed = FakeDurableContext(journal=first.operations)
    assert run_durable(lambda: agent.run('go'), context=resumed).output == 'done'
    assert capability.answers == [True]
    # The marker and the model request both replayed from their checkpoints.
    assert resumed.invoked == []
    assert resumed.step_names == [MARKER, 'patched__model.request']


def test_an_execution_recorded_before_the_patch_replays_without_it() -> None:
    """Its next recorded operation is its own model request, so it keeps the old path and records no marker.

    Recording one would put the marker where the model request was recorded, which the fake rejects like newer SDKs
    do, and which older ones would silently replay as the model request's result.
    """
    capability = _AsksReplayPatch(asks=False)
    agent = _agent(capability)

    first = FakeDurableContext()
    assert run_durable(lambda: agent.run('go'), context=first).output == 'done'
    assert first.step_names == ['patched__model.request']

    capability.asks = True
    resumed = FakeDurableContext(journal=first.operations)
    assert run_durable(lambda: agent.run('go'), context=resumed).output == 'done'
    assert capability.answers == [False]
    assert resumed.invoked == []
    assert resumed.step_names == ['patched__model.request']


def test_an_execution_that_stopped_before_the_ask_takes_the_patch() -> None:
    """With nothing recorded at the point of the ask, the execution carries on along the new path."""
    capability = _AsksReplayPatch()
    agent = _agent(capability)

    resumed = FakeDurableContext(journal=[])
    assert run_durable(lambda: agent.run('go'), context=resumed).output == 'done'
    assert capability.answers == [True]
    assert resumed.step_names == [MARKER, 'patched__model.request']


def test_the_runs_of_an_invocation_share_one_marker() -> None:
    """The first run to ask records the answer; later runs in the same invocation get it without another step."""
    capability = _AsksReplayPatch()
    agent = _agent(capability)

    async def two_runs() -> list[str]:
        return [(await agent.run('go')).output, (await agent.run('go')).output]

    ctx = FakeDurableContext()
    assert run_durable(two_runs, context=ctx) == ['done', 'done']
    assert capability.answers == [True, True]
    assert ctx.step_names == [MARKER, 'patched__model.request', 'patched__model.request']


def test_a_recorded_answer_of_false_is_kept_for_later_runs() -> None:
    """A second run in a replayed invocation gets the first run's `False`, even with the marker's position free."""
    before = _AsksReplayPatch(asks=False)
    old_agent = _agent(before)

    first = FakeDurableContext()
    assert run_durable(lambda: old_agent.run('go'), context=first).output == 'done'

    capability = _AsksReplayPatch()
    agent = _agent(capability)

    async def two_runs() -> list[str]:
        return [(await agent.run('go')).output, (await agent.run('go')).output]

    resumed = FakeDurableContext(journal=first.operations)
    assert run_durable(two_runs, context=resumed) == ['done', 'done']
    assert capability.answers == [False, False]
    assert MARKER not in resumed.step_names


def test_the_patch_applies_outside_a_durable_handler() -> None:
    """Outside a durable execution nothing replays the run, so the patch applies without a marker."""
    capability = _AsksReplayPatch()
    assert _agent(capability).run_sync('go').output == 'done'
    assert capability.answers == [True]


def test_a_failed_marker_fails_later_asks_in_the_invocation() -> None:
    """The failed marker took its position, so asking again in this invocation would record it one position late."""

    class MarkerFails(FakeDurableContext):
        def step(
            self, func: Callable[..., object], name: str | None = None, config: StepConfig | None = None
        ) -> object:
            # The marker is the only step these runs reach: the first fails at it, the second before it.
            assert name == MARKER
            raise ValueError('checkpoint failed')

    capability = _AsksReplayPatch()
    agent = _agent(capability)

    async def ask_twice() -> str:
        with pytest.raises(ValueError, match='checkpoint failed'):
            await agent.run('go')
        with pytest.raises(RuntimeError, match="replay patch 'tests:replay_patch' failed earlier in this invocation"):
            await agent.run('go')
        return 'asked'

    assert run_durable(ask_twice, context=MarkerFails()) == 'asked'
    assert capability.answers == []


def test_a_context_that_cannot_peek_fails_readably() -> None:
    """A stand-in for `DurableContext` without `_peek_next_checkpoint` gets a clear error, not an `AttributeError`."""

    class CannotPeek:
        """Everything a `DurableStepContext` has, delegated to a fake, but no checkpoint lookup."""

        def __init__(self) -> None:
            self._fake = FakeDurableContext()

        def __getattr__(self, name: str) -> object:
            if name == '_peek_next_checkpoint':
                raise AttributeError(name)
            return getattr(self._fake, name)

    agent = _agent(_AsksReplayPatch())
    with pytest.raises(TypeError, match='CannotPeek has no `_peek_next_checkpoint`'):
        run_durable(lambda: agent.run('go'), context=CannotPeek())  # pyright: ignore[reportArgumentType]


def test_the_sdk_attributes_the_patch_relies_on() -> None:
    """`StepBridge._answer_patch` reads the private `DurableContext._peek_next_checkpoint` and the name of the operation
    it returns.

    If an SDK release renames them, this fails before an execution in flight across an upgrade replays wrong.
    """
    assert callable(getattr(DurableContext, '_peek_next_checkpoint', None))
    assert 'operation' in {f.name for f in fields(CheckpointedResult)}
    assert 'name' in {f.name for f in fields(SDKOperation)}


async def _drain_events(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
    async for _ in stream:
        pass


@pytest.mark.parametrize(
    'started_with_patch', [True, False], ids=['started with the patch', 'recorded before the patch']
)
def test_model_fallback_judging_a_streamed_response_is_gated_by_a_patch(
    monkeypatch: pytest.MonkeyPatch, started_with_patch: bool
) -> None:
    """Only an execution with the patch marker falls back from a streamed response `ModelFallback` rejected.

    An execution recorded while `ModelFallback` accepted streamed responses as is has a later step behind its first
    model request, so the code after the upgrade must accept the response too, with the warning it gave then. An
    execution with nothing recorded after the response takes the patch. Faking `replay_patched` off
    stands in for the code before the upgrade, which never asked it.
    """
    agent = Agent(
        FunctionModel(stream_function=always_announce, model_name='announcing'),
        name='fallback',
        deps_type=type(None),
        capabilities=[
            ModelFallback('answering', fallback_on=is_announcement),
            AWSLambdaDurability(
                event_stream_handler=_drain_events,
                models={'answering': FunctionModel(stream_function=answer, model_name='answering')},
            ),
        ],
    )
    expected = ANSWER if started_with_patch else ANNOUNCEMENT
    unjudged = nullcontext() if started_with_patch else pytest.warns(UserWarning, match='are not applied')

    async def before_the_patch(ctx: RunContext[None], patch_id: str) -> bool:
        return False

    async def two_runs() -> list[str]:
        # The second run records a step after the first's model request, where a replay of an execution that
        # accepted the response finds it when it asks, as a tool call or a later request would be.
        return [(await agent.run('go')).output, (await agent.run('go')).output]

    first = FakeDurableContext()
    with monkeypatch.context() as first_run, unjudged:
        if not started_with_patch:
            first_run.setattr(patches, 'replay_patched', before_the_patch)
        assert run_durable(two_runs, context=first) == [expected, expected]
    assert (MARKER_FALLBACK in first.step_names) == started_with_patch

    resumed = FakeDurableContext(journal=first.operations)
    with unjudged:
        assert run_durable(two_runs, context=resumed) == [expected, expected]
    assert resumed.invoked == []
    assert resumed.step_names == first.step_names


class _StreamedToolResultsOut(BaseModel):
    text: str


async def _streamed_tool_results_stream(
    messages: list[ModelMessage], _info: AgentInfo
) -> AsyncIterator[DeltaToolCalls]:
    if any(p.tool_name == 'final_result' for m in messages for p in m.parts if isinstance(p, ToolReturnPart)):
        yield {0: DeltaToolCall(name='final_result', json_args='{"text": "from model"}', tool_call_id='call-answer-2')}
        return
    yield {0: DeltaToolCall(name='side_step', json_args='{}', tool_call_id='call-side')}
    yield {1: DeltaToolCall(name='final_result', json_args='{"text": "done"}', tool_call_id='call-answer')}


def side_step() -> str:
    return 'side done'


@pytest.mark.parametrize(
    'started_with_patch', [True, False], ids=['started with the patch', 'recorded before the patch']
)
def test_streamed_tool_results_commit_is_gated_by_a_patch(
    monkeypatch: pytest.MonkeyPatch, started_with_patch: bool
) -> None:
    """Only an execution with the patch marker commits a streamed run's tool results into its history.

    An execution recorded before the patch captured the streamed history ending on the unanswered calls, so the
    continuation re-ran them where the patched code's continuation calls the model. The second run records a step
    after the first streamed run's response, where a replay of an execution recorded before the patch finds it when
    it asks. Faking `replay_patched` off stands in for the code before the patch, which never asked it.
    """
    agent = Agent(
        FunctionModel(stream_function=_streamed_tool_results_stream),
        name='streamed_tool_results',
        deps_type=type(None),
        output_type=_StreamedToolResultsOut,
        end_strategy='exhaustive',
        capabilities=[AWSLambdaDurability(event_stream_handler=_drain_events)],
    )
    agent.tool_plain(side_step)
    expected = 'from model' if started_with_patch else 'done'

    async def before_the_patch(ctx: RunContext[None], patch_id: str) -> bool:
        return False

    async def run_and_continue() -> str:
        with capture_run_messages() as captured:
            async with agent.run_stream('go') as result:
                await result.get_output()
        return (await agent.run(message_history=list(captured))).output.text

    async def two_runs() -> list[str]:
        return [await run_and_continue(), await run_and_continue()]

    first = FakeDurableContext()
    with monkeypatch.context() as first_run:
        if not started_with_patch:
            first_run.setattr(patches, 'replay_patched', before_the_patch)
        assert run_durable(two_runs, context=first) == [expected, expected]
    assert (MARKER_STREAMED_TOOL_RESULTS in first.step_names) == started_with_patch

    resumed = FakeDurableContext(journal=first.operations)
    assert run_durable(two_runs, context=resumed) == [expected, expected]
    assert resumed.invoked == []
    assert resumed.step_names == first.step_names

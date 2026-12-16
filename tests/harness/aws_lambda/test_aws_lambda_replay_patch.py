"""Replay patches on AWS Lambda: a marker step for executions that take the patch, nothing for those that don't.

Lambda identifies each recorded operation by its position, so an execution recorded before a patch must replay
without the marker, or every later step would move one position along.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields

import pytest
from aws_durable_execution_sdk_python.config import StepConfig
from aws_durable_execution_sdk_python.context import DurableContext
from aws_durable_execution_sdk_python.lambda_service import Operation as SDKOperation
from aws_durable_execution_sdk_python.state import CheckpointedResult

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec._patches import replay_patched
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, run_durable

from .conftest import FakeDurableContext

MARKER = 'pydantic_ai:patch:tests:replay_patch'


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

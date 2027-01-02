"""Durable execution for Pydantic AI agents on the Absurd engine."""

from __future__ import annotations

import asyncio

try:
    import absurd_sdk  # noqa: F401  # pyright: ignore[reportUnusedImport]
except ImportError as _import_error:
    raise ImportError(
        'Please install the `absurd-sdk` package to use the Absurd durability capability, '
        'you can use the `absurd` optional group -- `pip install "pydantic-ai-harness[absurd]"`'
    ) from _import_error

from collections import Counter
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar, Literal
from weakref import WeakKeyDictionary

from absurd_sdk import AsyncTaskContext, SuspendTask

from pydantic_ai.agent import EventStreamHandler, ParallelExecutionMode
from pydantic_ai.capabilities import WrapRunHandler
from pydantic_ai.durable_exec import (
    JSON_CODEC,
    BaseDurabilityCapability,
    DurabilityEngineSpec,
    UnitRunner,
    conversation_id_from_run_id,
)
from pydantic_ai.durable_exec._utils import has_retry_on_model_errors
from pydantic_ai.models import Model
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._durable import run_in_unit_scope, scoped_step_name

from .._non_retryable import retrying_model_errors
from .._replay_divergence import ReplayDivergenceError
from ._context import ENGINE_NAME, current_async_task_context
from ._external_events import AbsurdExternalEventWaiter
from ._operation_backend import AbsurdOperationBackend

AbsurdParallelExecutionMode = Literal['sequential', 'parallel_ordered_events']
"""Tool-call execution modes usable with Absurd: a subset of `ParallelExecutionMode`. `'parallel'` is
excluded because it emits tool events in completion order, which can differ on replay."""

_default_run_counts: WeakKeyDictionary[AsyncTaskContext, Counter[str]] = WeakKeyDictionary()
"""Agent runs that drew a default `run_id`, per agent name, in each attempt of a task."""


class _RecordingFailed:
    """Stands in for a replay patch answer whose recording failed in this attempt."""


_patch_answers: WeakKeyDictionary[AsyncTaskContext, dict[str, asyncio.Task[bool] | bool | _RecordingFailed]] = (
    WeakKeyDictionary()
)
"""Each replay patch's answer, per patch ID, in each attempt of a task, shared by the agent runs in it.

While it's being recorded, the recording task stands in for it, so a run that asks meanwhile waits for it rather than
recording a second marker. The task keeps the context it runs in, and with it the attempt's task context, alive, so
once done it's replaced by its answer, or by a `_RecordingFailed`.
"""


def _has_unreached_checkpoints(task: AsyncTaskContext) -> bool:
    """Whether the task recorded a checkpoint that this attempt hasn't reached yet.

    Absurd loads every checkpoint the task recorded when an attempt starts, and names the `n`th step of a name
    `name#n` (the first just `name`), counting the steps this attempt has started per name. A step whose own name
    ends in `#<n>`, with `n` from 2, can't be told apart from the `n`th step of the rest, so it counts as reached
    when either is.
    """
    reached = task._step_name_counter  # pyright: ignore[reportPrivateUsage]
    for checkpoint_name in task._checkpoint_cache:  # pyright: ignore[reportPrivateUsage]
        if checkpoint_name in reached:
            continue
        name, separator, occurrence = checkpoint_name.rpartition('#')
        if not (separator and occurrence.isdigit() and 2 <= int(occurrence) <= reached.get(name, 0)):
            return True
    return False


async def _record_patch_answer(task: AsyncTaskContext, patch_id: str) -> bool:
    """Answer whether this task takes the patch, and record the answer, or read the one an earlier attempt recorded.

    Steps are found by name and occurrence, so a step the patch adds can take a recorded step's place. A task recorded
    past this point without the patch has checkpoints ahead of this attempt, and keeps its old path; a task with none
    ahead takes the new one. The answer is recorded under a name only this patch uses, which shifts no other step.
    """

    async def decide() -> bool:
        return not _has_unreached_checkpoints(task)

    return await task.step(f'pydantic_ai:patch:{patch_id}', decide)


def _settle_patch_answer(
    answers: dict[str, asyncio.Task[bool] | bool | _RecordingFailed], patch_id: str, recording: asyncio.Task[bool]
) -> None:
    # A failed recording may have taken the marker's occurrence already, so recording again in this attempt would
    # record it as `#2`, which a later attempt finds ahead of its own marker. The attempt fails instead, and the task's
    # next attempt records it in the marker's place.
    if recording.cancelled() or recording.exception() is not None:
        answers[patch_id] = _RecordingFailed()
    else:
        answers[patch_id] = recording.result()


@dataclass(init=False)
class AbsurdDurability(BaseDurabilityCapability[AgentDepsT]):
    """Capability that makes an agent durable by checkpointing its I/O into Absurd steps.

    Run the agent inside an async Absurd task handler: every model request, MCP call, and function
    or dynamic toolset tool call becomes a step, so a retried task resumes from the last completed
    step. The waits between polls of a background response or a `BatchModelRequests` batch are
    Absurd sleeps, which suspend the task until they're over. Outside a task the capability is
    transparent.

    Example:
        ```python {test="skip"}
        from absurd_sdk import AsyncAbsurd, AsyncTaskContext, JsonValue
        from pydantic_ai import Agent
        from pydantic_ai_harness.absurd import AbsurdDurability

        absurd = AsyncAbsurd('postgresql://localhost/absurd', queue_name='agents')
        agent = Agent('openai:gpt-5', name='analyst', capabilities=[AbsurdDurability()])


        @absurd.register_task(name='analyse')
        async def analyse(params: JsonValue, ctx: AsyncTaskContext) -> JsonValue:
            assert isinstance(params, dict)
            result = await agent.run(params['prompt'])
            return {'output': result.output}
        ```
    """

    engine_spec: ClassVar = DurabilityEngineSpec(
        engine_name=ENGINE_NAME,
        durable_unit_noun='step',
        durable_container_noun='task',
        codec=JSON_CODEC,
        wrapped_toolset_kinds=frozenset({'function', 'mcp', 'dynamic'}),
        toolset_lifecycles={'function': 'enter-never', 'mcp': 'enter-never', 'dynamic': 'enter-never'},
        unsupported_runtime_toolset_kinds=frozenset({'function', 'mcp', 'dynamic'}),
        control_flow_error_types=(SuspendTask,),
        # A retried run re-runs the task handler, which finds each step's checkpoint by name and occurrence count.
        replays_orchestrator_code=True,
        # Steps are numbered as they start, and a durable sleep, like a model error's `retry_after` wait,
        # suspends the task by ending the run.
        steps_identified_by_start_order=True,
        # An event wait or a durable sleep raises `SuspendTask`, which ends the run until Absurd wakes the task.
        _suspends_by_ending_run=True,
        # A replayed tool step whose arguments differ from the recorded call's fails the run.
        nondeterminism_error_types=(ReplayDivergenceError,),
    )
    # Absurd has no non-retryable error type, so a serialization failure retries under the task's `RetryStrategy`.
    # A failed step raises the body's error in the task handler, and a retried task runs it again, or raises the
    # journaled failure, which keeps what the body enqueued and emitted: the run gets them back from the error.
    _delivers_failed_unit_side_effects = True

    def __init__(
        self,
        *,
        models: Mapping[str, Model] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        name: str | None = None,
        parallel_execution_mode: AbsurdParallelExecutionMode = 'sequential',
    ) -> None:
        """Create an `AbsurdDurability` capability.

        Args:
            models: Optional additional models keyed by ID for runtime model switching via
                `agent.run(model='<id>')`. The agent's primary model is always registered as
                `'default'`; the ID is folded into the checkpoint step name so a replay resolves
                to the same model.
            event_stream_handler: Optional event stream handler. Model events are handled live
                inside the model-request step; each tool event is handled in its own checkpointed
                step.
            name: Unique agent name used as the prefix for every checkpoint step. Defaults to the
                agent's `name` when the capability is bound.
            parallel_execution_mode: Tool-call execution mode applied to every run. `'parallel'` is
                excluded; see `AbsurdParallelExecutionMode`.
        """
        super().__init__(models=models, event_stream_handler=event_stream_handler, name=name)
        self._parallel_execution_mode: ParallelExecutionMode = parallel_execution_mode

    @property
    def in_durable_context(self) -> bool:
        return current_async_task_context() is not None

    async def durable_sleep(self, seconds: float) -> None:
        """Wait with an Absurd sleep, which suspends the task until it's over, so no worker holds it meanwhile."""
        task_ctx = current_async_task_context()
        # Only called in the durable context, which guarantees a task.
        assert task_ctx is not None
        await task_ctx.sleep_for(scoped_step_name(f'{self.name}__sleep'), max(seconds, 0))

    async def can_scope_concurrent_units(self, ctx: RunContext[AgentDepsT]) -> bool:
        return True

    def isolates_tool_calls(self, ctx: RunContext[AgentDepsT]) -> bool:
        return self.in_durable_context

    def _run_scope(self, ctx: RunContext[AgentDepsT]) -> Hashable:
        # Tasks can each run a run with the same explicit ID.
        task = current_async_task_context()
        return (task.task_id if task is not None else None, ctx.run_id)

    async def dispatch_concurrent_unit(self, ctx: RunContext[AgentDepsT], key: str) -> UnitRunner | None:
        """Scope the steps the unit uses under `key`, so they're numbered apart from other concurrent work's."""
        return partial(run_in_unit_scope, key) if self.in_durable_context else None

    def get_default_run_id(self) -> str | None:
        task = current_async_task_context()
        # A run inside a step doesn't run again when the step is replayed, so it isn't counted.
        if task is None or self.in_durable_unit:
            return None
        counts = _default_run_counts.setdefault(task, Counter())
        index = counts[self.name]
        counts[self.name] += 1
        return f'{task.task_id}:{self.name}:{index}'

    async def _patched(self, patch_id: str) -> bool:
        task = current_async_task_context()
        # Only asked in the durable context, which guarantees a task.
        assert task is not None
        answers = _patch_answers.setdefault(task, {})
        answer = answers.get(patch_id)
        if isinstance(answer, bool):
            return answer
        if isinstance(answer, _RecordingFailed):
            raise RuntimeError(
                f'Recording the answer for replay patch {patch_id!r} failed earlier in this attempt of the task, '
                'so it can only be asked again when the task is retried.'
            )
        if answer is None:
            answer = answers[patch_id] = asyncio.ensure_future(_record_patch_answer(task, patch_id))
            answer.add_done_callback(partial(_settle_patch_answer, answers, patch_id))
        return await asyncio.shield(answer)

    def get_default_conversation_id(self, run_id: str) -> str | None:
        return conversation_id_from_run_id(run_id) if self.in_durable_context else None

    def get_durable_operation_backend(self) -> AbsurdOperationBackend:
        return AbsurdOperationBackend(agent_name=self.name, default_model_id=self.default_model_id)

    async def wrap_run(self, ctx: RunContext[AgentDepsT], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        """Apply the configured parallel-execution mode to every run."""
        agent = self.agent
        assert agent is not None
        assert ctx.root_capability is not None
        with (
            agent.parallel_tool_call_execution_mode(self._parallel_execution_mode),
            retrying_model_errors(has_retry_on_model_errors(ctx.root_capability)),
        ):
            return await super().wrap_run(ctx, handler=handler)

    def external_event_waiter(self) -> AbsurdExternalEventWaiter:
        """Wait for external events durably in a task, with an Absurd event that suspends it until it arrives."""
        return AbsurdExternalEventWaiter(self.name)

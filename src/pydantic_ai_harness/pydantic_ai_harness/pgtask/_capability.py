"""Durable execution for Pydantic AI agents on pgtask."""

from __future__ import annotations

try:
    import pgtask  # noqa: F401  # pyright: ignore[reportUnusedImport]
except ImportError as _import_error:
    raise ImportError(
        'Please install the `pgtask` package to use the pgtask durability capability, '
        'you can use the `pgtask` optional group -- `pip install "pydantic-ai-harness[pgtask]"`'
    ) from _import_error

import asyncio
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar, Literal

from pydantic_ai.agent import EventStreamHandler, ParallelExecutionMode
from pydantic_ai.capabilities import WrapRunHandler
from pydantic_ai.durable_exec import (
    BaseDurabilityCapability,
    DurabilityEngineSpec,
    UnitRunner,
    conversation_id_from_run_id,
)
from pydantic_ai.durable_exec._utils import has_retry_on_model_errors
from pydantic_ai.models import Model
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._durable import run_in_unit_scope

from .._non_retryable import retrying_model_errors
from .._replay_divergence import ReplayDivergenceError
from ._context import ENGINE_NAME, PatchAnswers, RecordingFailed, TaskSteps, TaskSuspended, current_task_steps
from ._external_events import PGTaskExternalEventWaiter
from ._operation_backend import PGTaskCodec, PGTaskOperationBackend

PGTaskParallelExecutionMode = Literal['sequential', 'parallel_ordered_events']
"""Tool-call execution modes usable with pgtask: a subset of `ParallelExecutionMode`. `'parallel'` is
excluded because a recurring step name is numbered in the order the steps are reached, which must be
the same on replay."""


async def _record_patch_answer(steps: TaskSteps, patch_id: str) -> bool:
    """Answer whether this task takes the patch, and record the answer, or read the one an earlier attempt recorded.

    A step is found by its name and occurrence, so a step the patch adds can take the place of a recorded step with the
    same name. A task can only have been recorded past this point without the patch if an earlier attempt ran the code
    before it, so the first attempt takes the patch. A later attempt that finds no answer recorded keeps the old path:
    either an earlier attempt passed this point without the patch, or one with it stopped before asking, and the old
    path still works then. A resume after a sleep or a signal is a new attempt too. The answer is recorded under a name
    only this patch uses, which shifts no other step.
    """

    async def decide() -> bool:
        return steps.task.attempt == 1

    # Unscoped: the first asker may be in any concurrent unit, and every unit must find the same marker.
    return await steps.step(f'pydantic_ai:patch:{patch_id}', decide, scoped=False)


def _settle_patch_answer(answers: PatchAnswers, patch_id: str, recording: asyncio.Task[bool]) -> None:
    # A failed recording took the marker's occurrence already, so recording again in this attempt would record it as
    # occurrence 1, which no later attempt finds. The attempt fails instead, and the task's next attempt records it in
    # the marker's place.
    if recording.cancelled() or recording.exception() is not None:
        answers[patch_id] = RecordingFailed()
    else:
        answers[patch_id] = recording.result()


@dataclass(init=False)
class PGTaskDurability(BaseDurabilityCapability[AgentDepsT]):
    """Capability that makes an agent durable by checkpointing its I/O into pgtask steps.

    Run the agent inside a pgtask task handler: every model request, MCP call, and function tool call
    becomes a step, so a retried task resumes from the last completed step. The waits between polls
    of a background response or a `BatchModelRequests` batch are pgtask sleeps, which suspend the
    task until they're over. Outside a task nothing is saved, but tool calls still follow
    `parallel_execution_mode`.

    Example:
        ```python {test="skip"}
        from pgtask import Task, TaskRegistry
        from pydantic_ai import Agent
        from pydantic_ai_harness.pgtask import PGTaskDurability

        tasks = TaskRegistry(queue_name='agents')
        agent = Agent('openai:gpt-5', name='analyst', capabilities=[PGTaskDurability()])


        @tasks.task('analyse')
        async def analyse(task: Task, payload: dict[str, str]) -> dict[str, str]:
            result = await agent.run(payload['prompt'])
            return {'output': result.output}
        ```
    """

    engine_spec: ClassVar = DurabilityEngineSpec(
        engine_name=ENGINE_NAME,
        durable_unit_noun='step',
        durable_container_noun='task',
        codec=PGTaskCodec(),
        wrapped_toolset_kinds=frozenset({'function', 'mcp', 'dynamic'}),
        # The first MCP step connects, so a replay whose MCP steps are all checkpointed never does.
        toolset_lifecycles={'function': 'enter-always', 'mcp': 'enter-in-durable-unit', 'dynamic': 'enter-never'},
        unsupported_runtime_toolset_kinds=frozenset({'function', 'mcp', 'dynamic'}),
        control_flow_error_types=(TaskSuspended,),
        # A retried run re-runs the task, and `TaskSteps` maps its steps to checkpoints in order.
        replays_orchestrator_code=True,
        # Steps are numbered as they start, and a durable sleep, like a model error's `retry_after` wait,
        # suspends the task by ending the run.
        steps_identified_by_start_order=True,
        # A signal wait or a durable sleep raises `TaskSuspended`, which ends the run until pgtask wakes the task.
        _suspends_by_ending_run=True,
        # A replayed tool step whose arguments differ from the recorded call's fails the run.
        nondeterminism_error_types=(ReplayDivergenceError,),
    )
    # pgtask has no non-retryable error type, so a serialization failure retries until `max_attempts` runs out.
    # A failed step raises the body's error in the task handler, and a retried task runs it again, or raises the
    # journaled failure, which keeps what the body enqueued and emitted: the run gets them back from the error.
    _delivers_failed_unit_side_effects = True

    def __init__(
        self,
        *,
        models: Mapping[str, Model] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        name: str | None = None,
        parallel_execution_mode: PGTaskParallelExecutionMode = 'sequential',
    ) -> None:
        """Create a `PGTaskDurability` capability.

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
                excluded; see `PGTaskParallelExecutionMode`.
        """
        super().__init__(models=models, event_stream_handler=event_stream_handler, name=name)
        self._parallel_execution_mode: ParallelExecutionMode = parallel_execution_mode

    @property
    def in_durable_context(self) -> bool:
        return current_task_steps() is not None

    async def durable_sleep(self, seconds: float) -> None:
        """Wait with a pgtask sleep, which suspends the task until it's over, so no worker holds it meanwhile."""
        steps = current_task_steps()
        # Only called in the durable context, which guarantees a task.
        assert steps is not None
        # pgtask rejects a negative delay.
        await steps.sleep_for(f'{self.name}__sleep', max(seconds, 0))

    async def _patched(self, patch_id: str) -> bool:
        steps = current_task_steps()
        # Only asked in the durable context, which guarantees a task.
        assert steps is not None
        answers = steps.patch_answers
        answer = answers.get(patch_id)
        if isinstance(answer, bool):
            return answer
        if isinstance(answer, RecordingFailed):
            raise RuntimeError(
                f'Recording the answer for replay patch {patch_id!r} failed earlier in this attempt of the task, '
                'so it can only be asked again when the task is retried.'
            )
        if answer is None:
            answer = answers[patch_id] = asyncio.ensure_future(_record_patch_answer(steps, patch_id))
            answer.add_done_callback(partial(_settle_patch_answer, answers, patch_id))
        return await asyncio.shield(answer)

    async def can_scope_concurrent_units(self, ctx: RunContext[AgentDepsT]) -> bool:
        return True

    def isolates_tool_calls(self, ctx: RunContext[AgentDepsT]) -> bool:
        return self.in_durable_context

    def _run_scope(self, ctx: RunContext[AgentDepsT]) -> Hashable:
        # Tasks can each run a run with the same explicit ID.
        steps = current_task_steps()
        return (steps.task.id if steps is not None else None, ctx.run_id)

    async def dispatch_concurrent_unit(self, ctx: RunContext[AgentDepsT], key: str) -> UnitRunner | None:
        """Scope the steps the unit uses under `key`, so they're numbered apart from other concurrent work's."""
        return partial(run_in_unit_scope, key) if self.in_durable_context else None

    def get_default_run_id(self) -> str | None:
        steps = current_task_steps()
        # A run inside a step doesn't run again when the step is replayed, so it isn't counted.
        if steps is None or self.in_durable_unit:
            return None
        return steps.next_run_id(self.name)

    def get_default_conversation_id(self, run_id: str) -> str | None:
        return conversation_id_from_run_id(run_id) if self.in_durable_context else None

    def get_durable_operation_backend(self) -> PGTaskOperationBackend:
        return PGTaskOperationBackend(agent_name=self.name, default_model_id=self.default_model_id)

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

    def external_event_waiter(self) -> PGTaskExternalEventWaiter:
        """Wait for external events durably in a task, with a pgtask signal that suspends it until it arrives."""
        return PGTaskExternalEventWaiter(self.name)

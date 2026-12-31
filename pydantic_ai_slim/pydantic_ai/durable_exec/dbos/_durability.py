from __future__ import annotations

import asyncio
import copy
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine, Hashable, Mapping
from contextlib import nullcontext
from contextvars import Context, ContextVar
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast
from weakref import WeakKeyDictionary

import anyio
from dbos import (
    DBOS,
    SetWorkflowID,
    SetWorkflowTimeout,
    _dbos as dbos_internals,  # pyright: ignore[reportPrivateUsage]
)
from dbos._context import DBOSContext, get_local_dbos_context
from dbos._error import (
    DBOSMaxStepRetriesExceeded,
    DBOSPatchNondeterminismError,
)
from dbos._serialization import DefaultSerializer
from pydantic import TypeAdapter, ValidationError

from pydantic_ai._cancel import provide_run_deadline
from pydantic_ai._enqueue import UnitSideEffects, unit_bodies_run_here
from pydantic_ai._usage_attribution import record_tool_call
from pydantic_ai._utils import now_utc, replace_no_init
from pydantic_ai.agent import EventStreamHandler, ParallelExecutionMode
from pydantic_ai.agent.abstract import AbstractAgent
from pydantic_ai.capabilities import SetToolMetadata
from pydantic_ai.capabilities.abstract import AbstractCapability, WrapRunHandler
from pydantic_ai.durable_exec._base import (
    REJECTED_EVENT_DISPATCH_PATCH,
    RUN_STREAM_DEFERRED_HANDLERS_PATCH,
    BaseDurabilityCapability,
    UnitRunner,
    capability_selects_child_workflow,
    conversation_id_from_run_id,
    selects_child_workflow,
    toolset_selects_child_workflow,
)
from pydantic_ai.durable_exec._operation import EventStreamHandlerParams, ToolsetCallToolId, ToolsetKind
from pydantic_ai.durable_exec._run_context import DurableRunContext
from pydantic_ai.durable_exec._toolset import (
    CallToolResult,
    DurableFunctionToolset,
    failed_unit_side_effects,
    guarding_run_context,
    holds_tool_instance_defaults,
    is_tool_return,
    record_child_workflow_usage,
    record_tool_call_result,
)
from pydantic_ai.durable_exec._workspace import DurableWorkspace
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import AgentStreamEvent, ModelResponseRejectedEvent
from pydantic_ai.models import Model
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition, matches_tool_selector
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset, ToolsetTool
from pydantic_ai.toolsets.function import FunctionToolsetTool

from ._agent import DBOSParallelExecutionMode
from ._concurrent_units import (
    run_handed_over_unit,
    run_unit,
    run_workflow_id,
    unit_workflow_id,
    units_patched,
    workflow_run_scope,
)
from ._external_events import DBOSExternalEventWaiter
from ._function_toolset import (
    ToolInstanceDefaultsGateToolset,
    dispatches_wrapped_capability_operations,
    patch_child_workflow_usage,
    patch_taken,
    patch_wrapped_capability_operations,
    patched_replay_stable_workspace_token,
    refuses_calls_to_withdrawn_tools,
    refuses_output_while_pending,
    rolls_up_child_workflow_usage,
)
from ._operation_backend import DBOSBoundOperation, DBOSOperationBackend, DBOSOperationConfig
from ._operation_names import DBOSOperationNamer
from ._spec import DBOS_ENGINE_SPEC
from ._utils import ChildWorkflowConfig, StepConfig, guard_enqueue_in_workflow, in_workflow_code, sleep_in_workflow

if TYPE_CHECKING:
    from dbos import StepReservation


_child_workflow_executions: WeakKeyDictionary[DBOSContext, dict[tuple[str | None, int, str | None], int]] = (
    WeakKeyDictionary()
)
"""Executions of each tool call's child workflow, per workflow execution, to give each its own child ID."""

_recorded_children_by_execution: WeakKeyDictionary[DBOSContext, dict[int, str | None]] = WeakKeyDictionary()
"""The child workflow ID recorded at each step position, per workflow execution, listed when it first runs a child."""

_children_taken: WeakKeyDictionary[DBOSContext, set[str]] = WeakKeyDictionary()
"""The child workflows that took a step position, per workflow execution, so no call waits for one to take another."""

_position_events: WeakKeyDictionary[DBOSContext, anyio.Event] = WeakKeyDictionary()
"""Set when a child workflow call takes a step position, per workflow execution, to wake the calls waiting for theirs."""

_default_run_ids_by_step: WeakKeyDictionary[DBOSContext, dict[int, int]] = WeakKeyDictionary()
"""Agent runs that drew a default `run_id` at each step position, per workflow execution.

Runs started concurrently (e.g. with `asyncio.gather`) resolve their IDs before either starts a step,
so they share a position and need the count to tell them apart.
"""


@dataclass(init=False, kw_only=True)
class DBOSDurability(BaseDurabilityCapability[AgentDepsT]):
    """Capability that makes an agent durable by routing I/O through DBOS steps.

    The capability routes model requests, MCP I/O, and optionally event-stream
    handling through DBOS steps when the agent runs inside a DBOS workflow. Call
    `agent.run()` inside your own `@DBOS.workflow` to make that run durable;
    outside a workflow the capability is transparent and the run is a normal,
    non-durable agent run.

    The capability discovers the agent's model, name, and toolsets
    automatically via `for_agent()`.

    Example:
        ```python {test="skip"}
        from pydantic_ai import Agent
        from pydantic_ai.durable_exec.dbos import DBOSDurability

        durability = DBOSDurability()
        agent = Agent('openai:gpt-5.6-sol', name='my_agent', capabilities=[durability])
        ```
    """

    engine_spec = DBOS_ENGINE_SPEC
    # No `tool_config_key`: DBOS takes no per-tool step config, and tool metadata other than
    # `{'dbos': {'child_workflow': ...}}` is ignored (as it was before this capability existed). It
    # can't be supported without changing durable history: a step is registered once per name, and
    # DBOS tool-call step names deliberately carry no tool name (every tool in a toolset shares one
    # step), so per-tool config would be first-tool-wins.

    # A step's error is raised in the workflow's process, and DBOS's default serializer pickles the one it records,
    # attributes included, so a recovery raises it with what the step enqueued and emitted too (see
    # `_failed_unit_side_effects` for other serializers).
    _delivers_failed_unit_side_effects = True

    def __init__(
        self,
        *,
        models: Mapping[str, Model] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        name: str | None = None,
        model_step_config: StepConfig | None = None,
        event_stream_handler_step_config: StepConfig | None = None,
        mcp_step_config: StepConfig | None = None,
        parallel_execution_mode: DBOSParallelExecutionMode = 'parallel_ordered_events',
        register_legacy_workflows: bool = False,
        ensure_workspace_on_start: bool = True,
    ):
        """Create a DBOSDurability capability.

        The agent's model, name, and toolsets are discovered automatically.

        Args:
            models: Optional additional models keyed by ID for runtime model
                switching. The agent's primary model is always registered as
                `'default'`. A `Model` instance can't be serialized across the
                step boundary, so a run-time model (via `agent.run(model=...)`
                / `agent.override(model=...)`, or swapped in by an outer capability)
                has to be registered here and referenced by key (or passed as the
                registered instance); an unregistered instance is rejected, because
                rebuilding it from its `model_id` would build a different model.
                Model-name strings never need registering: they cross as the string
                the caller wrote and are built inside the step by the agent's
                `resolve_model_id` capability chain, then `infer_model`. To build a
                specific instance inside the step from such a string — a custom
                provider, or per-user credentials carried on `deps` — use the
                [`ResolveModelId`][pydantic_ai.capabilities.ResolveModelId] capability.
            event_stream_handler: Optional event stream handler. Model events are handled
                live inside model-request steps, and each tool event is handled in its own
                event-handler step. Tool emissions reserve that step's position during `ctx.emit()`;
                the handler still runs at stream position, without blocking the emitter.
            name: Unique agent name used in the DBOS step names. Defaults to the agent's
                `name` when the capability is bound.
            model_step_config: DBOS step config for model request steps.
            event_stream_handler_step_config: DBOS step config for event stream handler steps.
            mcp_step_config: DBOS step config for MCP server steps.
            parallel_execution_mode: Tool-call execution mode applied for the duration
                of every run. Defaults to `'parallel_ordered_events'` so events
                replay deterministically. Set to `'sequential'` for strict ordering.
                A run with a workspace runs each tool call that runs alongside others in a workflow of
                its own.
            register_legacy_workflows: Register the workflow names used by the deprecated
                `DBOSAgent` so in-flight wrapper-era workflows can recover during migration.
            ensure_workspace_on_start: Whether to ensure the run's workspace before the first model
                request. Set to `False` to defer workspace creation until the first workspace operation;
                until the workspace is ensured (including for the entire run if the workspace is never
                touched), tool calls execute sequentially in the run's workflow so unrelated tools never
                create one, and a concurrent unit (such as a parallel input guardrail) cannot lazily
                ensure the parent run's workspace. Changing this reorders recorded steps, so in-flight
                workflows must finish first (or bump DBOS `application_version`). Cannot be combined
                with DBOS child-workflow tools on an agent with a workspace.
        """
        super().__init__(
            models=models,
            event_stream_handler=event_stream_handler,
            name=name,
            ensure_workspace_on_start=ensure_workspace_on_start,
        )
        self._model_step_config = model_step_config or {}
        self._event_stream_handler_step_config = event_stream_handler_step_config or {}
        self._mcp_step_config = mcp_step_config or {}
        self._parallel_execution_mode: ParallelExecutionMode = cast(ParallelExecutionMode, parallel_execution_mode)
        self._register_legacy_workflows = register_legacy_workflows
        # Populated by for_agent when the capability is attached to an agent.
        self._legacy_run_workflow: Any = None
        self._legacy_run_sync_workflow: Any = None
        self._operation_backend: DBOSOperationBackend | None = None
        self._event_step_reservations: dict[
            tuple[str | None, str | None], dict[int, deque[StepReservation | None]]
        ] = {}
        self._child_workflow_toolsets: dict[str, DurableFunctionToolset[AgentDepsT]] = {}
        self._concurrent_unit_workflow: Callable[[str], Coroutine[Any, Any, Any]] | None = None
        self._child_workflow_metadata_capability = False
        self._init_legacy_context_vars()

    def _init_legacy_context_vars(self) -> None:
        # A wrapper-era workflow recorded `event_stream_handler=` as a workflow input; the legacy
        # workflows stash it here so the model-request steps deliver model events to it live,
        # exactly like the wrapper's `ContextVar`-stashed per-run handler.
        self._legacy_run_event_stream_handler: ContextVar[EventStreamHandler[AgentDepsT] | None] = ContextVar(
            '_legacy_run_event_stream_handler', default=None
        )
        # Whether the current run entered through a legacy `{name}.run`/`{name}.run_sync` workflow,
        # whose recorded step sequence must be preserved on recovery.
        self._in_legacy_workflow: ContextVar[bool] = ContextVar('_in_legacy_workflow', default=False)

    def _effective_event_stream_handler(self) -> EventStreamHandler[AgentDepsT] | None:
        return self._legacy_run_event_stream_handler.get() or self._event_stream_handler

    def _validate_lazy_workspace(self, agent: AbstractAgent[AgentDepsT, Any]) -> None:
        if self._ensure_workspace_on_start or not agent.root_capability._has_get_workspace:  # pyright: ignore[reportPrivateUsage]
            return
        has_child_workflow_toolset = False

        def check_child_workflow_toolset(toolset: AbstractToolset[AgentDepsT]) -> None:
            nonlocal has_child_workflow_toolset
            if isinstance(toolset, FunctionToolset) and toolset_selects_child_workflow(toolset, 'dbos'):
                has_child_workflow_toolset = True

        for toolset in agent.toolsets:
            toolset.apply(check_child_workflow_toolset)
        if self._child_workflow_metadata_capability or has_child_workflow_toolset:
            raise UserError(
                '`ensure_workspace_on_start=False` cannot be combined with DBOS child-workflow tools on an agent '
                'with a workspace: child workflows reattach from their own workflow and require the workspace to '
                'be ensured before they start.'
            )

    def _bind_to_agent(self, agent: AbstractAgent[AgentDepsT, Any]) -> None:
        # Validate before registering any DBOS steps or workflows so a rejected agent leaves nothing behind.
        self._child_workflow_metadata_capability = False
        agent.root_capability.apply(self._detect_child_workflow_metadata)
        self._validate_lazy_workspace(agent)

        # `for_agent` shallow-copies the user's instance, so without fresh `ContextVar`s here,
        # one capability instance attached to several agents would leak one agent's per-run
        # legacy state into another's runs.
        self._init_legacy_context_vars()
        self._operation_backend = DBOSOperationBackend(
            agent_name=self.name,
            config=DBOSOperationConfig(
                model=self._model_step_config,
                event=self._event_stream_handler_step_config,
                tool=self._mcp_step_config,
            ),
        )
        self._event_step_reservations = {}
        self._bound_model_operations = self._bind_model_operations(
            self._operation_backend, model_id=None, model_name='default'
        )
        if self._event_stream_handler is not None:
            event = self._bind_event_operation(self._operation_backend)
            assert isinstance(event, DBOSBoundOperation)
            self._bound_event_operation = event

        self._concurrent_unit_workflow = None
        needs_units: list[bool] = []
        agent.root_capability.apply(
            lambda capability: needs_units.append(capability.durable_traits().runs_concurrent_work)
        )
        if any(needs_units) or agent.root_capability._has_get_workspace:  # pyright: ignore[reportPrivateUsage]
            # DBOS hashes registered workflows into the application version, so only agents that run units register one.

            @DBOS.workflow(name=f'{self.name}__concurrent_unit')
            async def concurrent_unit_workflow(run_workflow_id: str) -> Any:
                # DBOS hashes registered workflow source into the application version, so the body lives elsewhere.
                return await run_handed_over_unit(run_workflow_id)

            self._concurrent_unit_workflow = concurrent_unit_workflow

        # --- MCP toolset wrapping ---
        self._register_toolsets(agent)
        self._child_workflow_toolsets = {}
        for toolset in agent.toolsets:
            toolset.apply(self._register_child_workflow)

        if self._register_legacy_workflows:
            # A wrapper-era workflow recorded only model and MCP steps: `DBOSAgent` delivered model
            # events to the handler live inside the `__model.request_stream` step, and graph-level
            # events with a *direct* workflow-level handler call that consumed no step at all.
            # Legacy runs flag themselves via `_in_legacy_workflow` so `_dispatch_event_stream_event`
            # mirrors that delivery — routing graph events through the `__event_stream_handler` step
            # would insert step ids the recording doesn't have and fail recovery with
            # `DBOSUnexpectedStepError`.

            @DBOS.workflow(name=f'{self.name}.run')
            async def legacy_run_workflow(*args: Any, **kwargs: Any) -> AgentRunResult[Any]:
                handler = kwargs.pop('event_stream_handler', None)
                legacy_token = self._in_legacy_workflow.set(True)
                token = self._legacy_run_event_stream_handler.set(handler) if handler is not None else None
                try:
                    return await agent.run(*args, **kwargs)
                finally:
                    self._in_legacy_workflow.reset(legacy_token)
                    if token is not None:
                        self._legacy_run_event_stream_handler.reset(token)

            self._legacy_run_workflow = legacy_run_workflow

            @DBOS.workflow(name=f'{self.name}.run_sync')
            def legacy_run_sync_workflow(*args: Any, **kwargs: Any) -> AgentRunResult[Any]:
                handler = kwargs.pop('event_stream_handler', None)
                legacy_token = self._in_legacy_workflow.set(True)
                token = self._legacy_run_event_stream_handler.set(handler) if handler is not None else None
                try:
                    return agent.run_sync(*args, **kwargs)
                finally:
                    self._in_legacy_workflow.reset(legacy_token)
                    if token is not None:
                        self._legacy_run_event_stream_handler.reset(token)

            self._legacy_run_sync_workflow = legacy_run_sync_workflow

    @property
    def in_durable_context(self) -> bool:
        return in_workflow_code()

    async def durable_sleep(self, seconds: float) -> None:
        """Wait with `DBOS.sleep_async`, a recorded step, so recovery skips a completed wait."""
        await sleep_in_workflow(seconds)

    async def _hands_streamed_deferred_calls_to_handlers(self, ctx: RunContext[AgentDepsT]) -> bool:
        if not self.in_durable_context:
            return True
        try:
            return await DBOS.patch_async(RUN_STREAM_DEFERRED_HANDLERS_PATCH)
        except DBOSPatchNondeterminismError:
            # Another step in the workflow started during the probe, which recorded nothing. Recovery's probe
            # finds that step at this position, so it takes the same branch.
            return False

    async def _refuses_calls_to_withdrawn_tools(self, ctx: RunContext[AgentDepsT]) -> bool:
        return not self.in_durable_context or await refuses_calls_to_withdrawn_tools()

    async def _refuses_output_while_pending(self, ctx: RunContext[AgentDepsT]) -> bool:
        return not self.in_durable_context or await refuses_output_while_pending(in_tool=ctx.tool_call_id is not None)

    async def _patched(self, patch_id: str) -> bool:
        # `RunDurability._patched` only asks from workflow code. `DBOS.patch_async` looks at the step position the
        # marker would take: in a workflow recorded before the patch another step is there, so it answers `False`
        # and records nothing. The workflow's runs share the answer, as with Temporal's `workflow.patched`.
        return await patch_taken(patch_id)

    @property
    def in_durable_unit(self) -> bool:
        return DBOS.step_id is not None or super().in_durable_unit

    def get_default_run_id(self) -> str | None:
        if not self.in_durable_context:
            return None
        context = get_local_dbos_context()
        assert context is not None and context.workflow_id is not None
        step = context.function_id + 1
        runs = _default_run_ids_by_step.setdefault(context, {})
        index = runs.get(step, 0)
        runs[step] = index + 1
        # The first run at a position keeps the ID it had before concurrent runs were told apart.
        return f'{context.workflow_id}:{step}' if index == 0 else f'{context.workflow_id}:{step}:{index}'

    def get_default_conversation_id(self, run_id: str) -> str | None:
        return conversation_id_from_run_id(run_id) if self.in_durable_context else None

    async def get_run_start_time(self, run_id: str) -> datetime | None:
        if not self.in_durable_context:
            return None

        # Recorded as a step, so a recovered workflow counts the run's `timeout=` from when it first started.
        # A coroutine function, so DBOS records the step without blocking the event loop.
        async def run_start_time() -> datetime:
            return now_utc()

        return await DBOS.run_step_async({'name': f'{self.name}.run_start_time'}, run_start_time)

    async def _replay_stable_token(self, ctx: RunContext[AgentDepsT]) -> str | None:
        # A workflow recorded before the patch has its `ensure` step where the probe looks, so it recovers
        # without the token step, as it was recorded.
        if not self.in_durable_context or not await patched_replay_stable_workspace_token():
            return None

        # Recorded as a step, so a recovered workflow hands its `ensure` the token the first attempt had.
        async def workspace_create_token() -> str:
            return uuid.uuid4().hex

        return await DBOS.run_step_async({'name': f'{self.name}.workspace_create_token'}, workspace_create_token)

    def _durable_run_context(self, ctx: RunContext[AgentDepsT]) -> RunContext[AgentDepsT]:
        # A DBOS step degrades to a plain inline call outside a workflow, where enqueueing is
        # safe, so only guard once actually inside a workflow.
        return guard_enqueue_in_workflow(ctx)

    def get_durable_operation_backend(self) -> DBOSOperationBackend:
        assert self._operation_backend is not None
        return self._operation_backend

    def get_wrapper_toolset(self, toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        wrapped = super().get_wrapper_toolset(toolset)
        swapped = False

        def swap(ts: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
            nonlocal swapped
            replacement = self._child_workflow_toolset(ts) or ts
            if isinstance(ts, FunctionToolset) and holds_tool_instance_defaults(ts):
                replacement = ToolInstanceDefaultsGateToolset(replacement, function_toolset=ts)
            swapped = swapped or replacement is not ts
            return replacement

        replaced = (wrapped or toolset).visit_and_replace(swap)
        return replaced if swapped else wrapped

    def _child_workflow_toolset(self, ts: AbstractToolset[AgentDepsT]) -> DurableFunctionToolset[AgentDepsT] | None:
        """The wrapper that dispatches `ts`'s `child_workflow` tools; toolsets without them stay unwrapped, as before."""
        if not isinstance(ts, FunctionToolset):
            return None
        if not self._child_workflow_metadata_capability and not toolset_selects_child_workflow(ts, 'dbos'):
            return None
        child = self._child_workflow_toolsets.get(ts._explicit_id or '')  # pyright: ignore[reportPrivateUsage]
        if child is not None and child.wrapped is ts:
            return child
        return DurableFunctionToolset(
            ts,
            in_durable_context=in_workflow_code,
            call_tool_operation=_reject_unregistered_child_workflow,
            resolve_tool_config=_child_workflow_config,
            lifecycle='enter-always',
        )

    def _detect_child_workflow_metadata(self, capability: AbstractCapability[AgentDepsT]) -> None:
        # `SetToolMetadata` can select tools in any toolset, so it enables child workflows for all of them.
        if capability_selects_child_workflow(capability, 'dbos'):
            self._child_workflow_metadata_capability = True

    def _register_child_workflow(self, toolset: AbstractToolset[AgentDepsT]) -> None:
        """Register the DBOS workflow that runs `toolset`'s tools with `child_workflow` metadata."""
        toolset_id = toolset._explicit_id  # pyright: ignore[reportPrivateUsage]
        if (
            not isinstance(toolset, FunctionToolset)
            or toolset_id is None
            or toolset_id in self._child_workflow_toolsets
            or not (self._child_workflow_metadata_capability or toolset_selects_child_workflow(toolset, 'dbos'))
        ):
            # DBOS hashes registered workflows into the application version, so only opted-in toolsets register one.
            return
        operation_name = DBOSOperationNamer(self.name).operation_name(
            ToolsetCallToolId('function', toolset_id=toolset_id)
        )

        @DBOS.workflow(name=f'{operation_name}__child_workflow')
        async def call_tool_workflow(*args: Any) -> CallToolResult:
            # DBOS hashes registered workflow source into the application version, so the body lives elsewhere.
            return await self._call_tool_in_child_workflow(toolset, *args)

        async def call_tool_operation(
            name: str,
            tool_args: dict[str, Any],
            *,
            ctx: RunContext[AgentDepsT],
            tool: ToolsetTool[AgentDepsT],
            config: Mapping[str, Any],
        ) -> Any:
            assert isinstance(tool, FunctionToolsetTool)  # `_child_workflow_config` admits only these
            args = (
                name,
                tool_args,
                tool.tool_def,
                tool.original_name,
                # DBOS runs the child in this process with the objects passed to it, so a run that adds the
                # child's recorded usage hands it a copy, or it would count that usage twice.
                DurableRunContext.serialize_run_context(
                    replace_no_init(ctx, usage=copy.copy(ctx.usage)) if rolls_up_child_workflow_usage() else ctx
                ),
                ctx.deps,
            )
            # The child workflow rebuilds its run context, so its tool delivered no events live here.
            async with self._delivering_failed_unit_side_effects(ctx, run_here=set()):
                payload = await _call_child_workflow(
                    call_tool_workflow, args, ctx=ctx, timeout=config.get('workflow_timeout_sec')
                )
            return await self._recorded_tool_result(payload, ctx, run_here=set())

        self._child_workflow_toolsets[toolset_id] = DurableFunctionToolset(
            toolset,
            in_durable_context=in_workflow_code,
            call_tool_operation=call_tool_operation,
            resolve_tool_config=_child_workflow_config,
            lifecycle='enter-always',
            durable_registrations=[call_tool_workflow],
        )

    async def _call_tool_in_child_workflow(
        self,
        toolset: FunctionToolset[AgentDepsT],
        tool_name: str,
        tool_args: dict[str, Any],
        tool_def: ToolDefinition,
        original_name: str | None,
        serialized_ctx: dict[str, Any],
        deps: Any,
    ) -> CallToolResult:
        ctx = DurableRunContext.restore(serialized_ctx, deps=deps, agent=self._agent, engine_spec=self.engine_spec)
        if ctx.workspace.attached:
            # Workspace calls are steps of the child workflow, so parallel tools replay their own results.
            ctx.workspace = DurableWorkspace(ctx.workspace, durability=self, ctx=ctx)
        # The tool was prepared in the parent, against the full run context.
        tool = toolset.tool_for_tool_def(tool_def, ctx=ctx, original_name=original_name)
        # A recovered child doesn't run inside the parent's run, so nested runs inherit its deadline from `ctx`.
        with (
            provide_run_deadline(ctx.deadline) if ctx.deadline is not None else nullcontext(),
            self._tool_run_context_scope(ctx) as durable_ctx,
        ):
            return await record_child_workflow_usage(
                durable_ctx, record_tool_call_result(toolset.call_tool(tool_name, tool_args, durable_ctx, tool))
            )

    def _toolset_base_config(self, kind: ToolsetKind) -> StepConfig:
        return self._mcp_step_config

    def _toolset_in_durable_context(self) -> bool:
        # DBOS steps degrade to inline calls outside a workflow, preserving the wrapper-era lifecycle.
        return True

    def _prepare_event_dispatch(self, ctx: RunContext[AgentDepsT], event: AgentStreamEvent) -> None:
        reservations = self._event_step_reservations.get((DBOS.workflow_id, ctx.run_id))
        if reservations is not None:
            # Reserve in buffer order, before immediate listeners can yield or emit another event.
            reservation = None
            if ctx.tool_call_id is not None and self.in_durable_context:
                reservation = DBOS.reserve_step()
            reservations.setdefault(id(event), deque()).append(reservation)

    async def _dispatch_event_stream_event(self, ctx: RunContext[AgentDepsT], event: AgentStreamEvent) -> None:
        if self._in_legacy_workflow.get():
            # Wrapper-era recordings contain no `__event_stream_handler` steps (the wrapper called
            # the handler directly in workflow code), so a legacy run must do the same to keep the
            # recorded step sequence replayable. The handler runs at workflow level here, not inside
            # a step, so the enqueue guard doesn't apply — matching how the wrapper delivered it.
            handler = self._effective_event_stream_handler()
            assert handler is not None
            await handler(ctx, self._single_event_stream(event))
            return
        if isinstance(event, ModelResponseRejectedEvent):
            try:
                patched = await DBOS.patch_async(REJECTED_EVENT_DISPATCH_PATCH)
            except DBOSPatchNondeterminismError:
                # Another step in the workflow started during the probe, which recorded nothing. Recovery's probe
                # finds that step at this position, so it takes the same branch.
                patched = False
            if not patched:
                return
        reservations = self._event_step_reservations.get((DBOS.workflow_id, ctx.run_id))
        if reservations is not None and (pending := reservations.get(id(event))):
            reservation = pending.popleft()
            if not pending:
                del reservations[id(event)]
            if reservation is not None:
                event_operation = self._bound_event_operation
                assert isinstance(event_operation, DBOSBoundOperation)
                await event_operation.call_reserved(reservation, EventStreamHandlerParams(event, run_context=ctx))
                return
        await super()._dispatch_event_stream_event(ctx, event)

    def _rolls_up_child_workflow_usage(self) -> bool:
        return rolls_up_child_workflow_usage()

    def _failed_unit_side_effects(self, error: Exception) -> UnitSideEffects | None:
        # A step that used up its retries raises DBOS's own error, with each attempt's: the last one is the step's
        # outcome, and the earlier attempts' side effects are dropped with them, as a retried attempt's are.
        if isinstance(error, DBOSMaxStepRetriesExceeded) and error.errors:
            error = error.errors[-1]
        if not _pickles_recorded_errors():
            # Another serializer records an error by its message, name, code and data only, so a recovery would
            # raise it without them: drop them on the first run too, as before.
            failed_unit_side_effects(error)
            return None
        return super()._failed_unit_side_effects(error)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        # Probed here, before the run installs its dispatchers, as `_dispatches_wrapped_capability_operations_in_run`
        # is asked then and can't await: no hook can dispatch before that. The run resolves its capabilities'
        # `for_run` concurrently, so a sibling's could start a DBOS step during the probe; `_patch_once` then takes the
        # unpatched branch and records nothing
        # (`test_dbos_wrapped_capability_operations_dispatch_behind_a_patch[probe interrupted]`). Whether that happens
        # depends on scheduling, so recovering such a run can take the other branch than the original did. That needs
        # a sibling `for_run` that starts a DBOS step of its own after an await.
        if self._stand_in_capability_ids and self.in_durable_context:
            await patch_wrapped_capability_operations()
        return await super().for_run(ctx)

    def _dispatches_wrapped_capability_operations_in_run(self, ctx: RunContext[AgentDepsT]) -> bool:
        return not self.in_durable_context or dispatches_wrapped_capability_operations()

    # --- Capability hooks ---

    def isolates_tool_calls(self, ctx: RunContext[AgentDepsT]) -> bool:
        # Only where a tool's steps are known to interleave with another's: workspace calls are steps. Other parallel
        # tools keep running in the run's workflow, as documented.
        return self.in_durable_context and ctx.workspace.attached and self._concurrent_unit_workflow is not None

    async def prepare_tools(self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        """In a workflow recorded before units, with a workspace and child-workflow tools, run other tools alone.

        DBOS numbers steps as they start, so steps from concurrent tools could replay into the wrong call.
        """
        tool_defs = await super().prepare_tools(ctx, tool_defs)
        if not (self._child_workflow_toolsets and self.in_durable_context and ctx.workspace.attached):
            return tool_defs
        if await self._units_patched():
            return tool_defs
        assert ctx.root_capability is not None
        set_metadata: list[SetToolMetadata[AgentDepsT]] = []

        def collect(capability: AbstractCapability[AgentDepsT]) -> None:
            if isinstance(capability, SetToolMetadata):
                set_metadata.append(capability)

        # The run's capability tree, whose `SetToolMetadata` wrappers routing sees.
        ctx.root_capability.apply(collect)
        return [
            tool_def
            if await self._runs_in_child_workflow(ctx, tool_def, set_metadata)
            else replace(tool_def, sequential=True)
            for tool_def in tool_defs
        ]

    async def prepare_output_tools(
        self, ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        return await self.prepare_tools(ctx, await super().prepare_output_tools(ctx, tool_defs))

    async def _runs_in_child_workflow(
        self, ctx: RunContext[AgentDepsT], tool_def: ToolDefinition, set_metadata: list[SetToolMetadata[AgentDepsT]]
    ) -> bool:
        if tool_def.toolset_id not in self._child_workflow_toolsets:
            return False
        # `SetToolMetadata` wraps the toolset outside this hook, so merge its metadata as routing will see it.
        metadata = tool_def.metadata or {}
        for capability in reversed(set_metadata):
            if await matches_tool_selector(capability.tools, ctx, replace(tool_def, metadata=metadata)):
                metadata = {**metadata, **capability.metadata}
        return selects_child_workflow(metadata, 'dbos')

    def _has_own_units(self, tool_def: ToolDefinition) -> bool:
        # A tool that runs in a child workflow of its own already has its own steps; only a registered toolset's do.
        return tool_def.toolset_id in self._child_workflow_toolsets and selects_child_workflow(
            tool_def.metadata, 'dbos'
        )

    async def can_scope_concurrent_units(self, ctx: RunContext[AgentDepsT]) -> bool:
        if (owner := self._unit_owner(ctx)) is not self:
            return owner is not None and await owner.can_scope_concurrent_units(ctx)
        return not self.in_durable_context or await self._units_patched()

    def _unit_owner(self, ctx: RunContext[AgentDepsT]) -> DBOSDurability[Any] | None:
        """The durability whose unit workflow runs this one's units: its own, else that of the run dispatching them.

        A `DynamicWorkflow` delegate built with nothing that needs units dispatches through its orchestrator's.
        """
        if self._concurrent_unit_workflow is not None:
            return self
        run = DBOSDurability.from_run_context(ctx)
        return run if run is not None and run is not self and run._concurrent_unit_workflow is not None else None

    def _run_scope(self, ctx: RunContext[AgentDepsT]) -> Hashable:
        # Workflows can each run a run with the same explicit ID, as event reservations allow for.
        return (run_workflow_id(), ctx.run_id)

    async def _units_patched(self) -> bool:
        """Whether this workflow runs concurrent work in units: not one recorded before them, nor a legacy one."""
        return (
            self._concurrent_unit_workflow is not None and not self._in_legacy_workflow.get() and await units_patched()
        )

    def _execution_container_id(self) -> str | None:
        return DBOS.workflow_id if self.in_durable_context else None

    async def dispatch_concurrent_unit(self, ctx: RunContext[AgentDepsT], key: str) -> UnitRunner | None:
        """Reserve the unit's step and run it in a workflow of its own, whose ID is derived from the run's and `key`.

        See `run_unit`. In a workflow recorded before units, the unit runs in the run's workflow, as it did then.
        """
        if (owner := self._unit_owner(ctx)) is not self:
            return await owner.dispatch_concurrent_unit(ctx, key) if owner is not None else None
        if not self.in_durable_context or not await self._units_patched():
            return None
        workflow = self._concurrent_unit_workflow
        assert workflow is not None
        return partial(run_unit, workflow, unit_workflow_id(key), DBOS.reserve_step(), f'{self.name}__concurrent_unit')

    async def _run_dispatched_tool_call(
        self, ctx: RunContext[AgentDepsT], run: UnitRunner, body: Callable[[], Awaitable[Any]]
    ) -> Any:
        ran: list[bool] = []

        async def record() -> CallToolResult:
            ran.append(True)
            # `ctx` is the call's own, which the tool receives, so guarding it records what the tool enqueues.
            with guarding_run_context(ctx, unit_noun='tool call workflow', container_noun='workflow'):
                return await record_tool_call_result(body())

        # The unit's workflow records the tool call's result, with what it enqueued and emitted, so a replay of the
        # unit re-applies them as a step's would.
        with unit_bodies_run_here() as run_here:
            # Queued and emitted as the tool's own call would have, not as this capability.
            async with self._delivering_failed_unit_side_effects(replace(ctx, _capability=None), run_here):
                payload = await run(record)
        if not ran and is_tool_return(payload):
            # The body counts a successful call as it returns; a replay skipped it.
            record_tool_call(ctx.usage)
        # Queued and emitted as the tool's own call would have, not as this capability.
        return await self._recorded_tool_result(payload, replace(ctx, _capability=None), run_here=run_here)

    async def wrap_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        handler: WrapRunHandler,
    ) -> AgentRunResult[Any]:
        """Apply the configured parallel-execution mode to every run."""
        agent = self._agent
        if agent is None:  # pragma: no cover
            return await handler()
        mode = self._parallel_execution_mode
        in_workflow = self.in_durable_context and not self._in_legacy_workflow.get()
        # A workflow recorded before units runs tools that make several workspace steps each alone, unless
        # child-workflow tools run alongside them (see `prepare_tools`).
        if (
            self.in_durable_context
            and ctx.workspace.attached
            and not self._child_workflow_toolsets
            and not await self._units_patched()
        ):
            mode = 'sequential'
        key = (DBOS.workflow_id, ctx.run_id)
        reserve_events = (
            self.in_durable_context and self._event_stream_handler is not None and not self._in_legacy_workflow.get()
        )
        if reserve_events:
            self._event_step_reservations[key] = {}
        try:
            if self._child_workflow_toolsets and self.in_durable_context:
                await patch_child_workflow_usage()
            with (
                workflow_run_scope(DBOS.workflow_id or '') if in_workflow else nullcontext(),
                agent.parallel_tool_call_execution_mode(mode),
            ):
                return await super().wrap_run(ctx, handler=handler)
        finally:
            if reserve_events:
                self._event_step_reservations.pop(key)

    def external_event_waiter(self) -> DBOSExternalEventWaiter:
        """Wait for external events durably, with a DBOS message the workflow receives with `DBOS.recv_async`."""
        return DBOSExternalEventWaiter(self.name)


_child_workflow_config_adapter = TypeAdapter(ChildWorkflowConfig)


def _pickles_recorded_errors() -> bool:
    """Whether DBOS records a step's or a child workflow's error with its default serializer, which keeps its attributes.

    A custom serializer, such as DBOS's portable JSON one, records only the error's message, name, code and data.
    """
    # Read without `_get_dbos_instance()`, which DBOS may drop: a missing instance or serializer means the default.
    serializer = getattr(getattr(dbos_internals, '_dbos_global_instance', None), '_serializer', None)
    return serializer is None or isinstance(serializer, DefaultSerializer)


def _child_workflow_config(tool: ToolsetTool[Any] | None, name: str) -> ChildWorkflowConfig | Literal[False]:
    if tool is None or not selects_child_workflow(tool.tool_def.metadata, 'dbos'):
        return False
    config = (tool.tool_def.metadata or {})['dbos']
    if len(config) != 1:
        raise UserError(f'Tool {name!r} has invalid DBOS metadata: `child_workflow` must be the only key.')
    try:
        child_config = _child_workflow_config_adapter.validate_python(config['child_workflow'])
    except ValidationError as e:
        raise UserError(f'Invalid DBOS `ChildWorkflowConfig` in tool {name!r} metadata: {e}') from e
    if not (isinstance(tool, FunctionToolsetTool) and tool.is_async):
        raise UserError(
            f'DBOS metadata for tool {name!r} selects a child workflow, but only async function tools can run as one.'
        )
    return child_config


async def _call_child_workflow(
    workflow: Callable[..., Coroutine[Any, Any, CallToolResult]],
    args: tuple[Any, ...],
    *,
    ctx: RunContext[Any],
    timeout: float | None,
) -> CallToolResult:
    """Run a tool call's child workflow, with an ID derived from the run and tool call, at its own step position.

    DBOS records a child at the parent's next step position, and hands a recovered call whatever child is recorded
    at the position it takes. Parallel calls can reach their positions in another order on recovery, so a call
    waits while the next position holds another call's child: that call takes it in turn, and each call takes the
    position its own child was recorded at, or a new one. The parent's history stays the same on every execution.
    DBOS takes the position of the child's `DBOS.getResult` step together with its start, when `workflow` is called,
    so only start positions need ordering.
    """
    parent_id = DBOS.workflow_id
    context = get_local_dbos_context()
    assert parent_id is not None and context is not None
    # A capability can execute a tool call more than once, and each execution gets a child of its own.
    executions = _child_workflow_executions.setdefault(context, {})
    call_key = (ctx.run_id, ctx.run_step, ctx.tool_call_id)
    execution = executions.get(call_key, 0)
    executions[call_key] = execution + 1
    siblings_prefix = f'{parent_id}-{ctx.run_id}-{ctx.run_step}-'
    child_id = f'{siblings_prefix}{execution}-{ctx.tool_call_id}'

    recorded = await _recorded_children(context, parent_id)
    taken = _children_taken.setdefault(context, set())
    while (
        (sibling := recorded.get(context.function_id + 1)) is not None
        and sibling != child_id
        # Only a parallel call of the same run step can take the position in turn. Any other recorded child keeps
        # DBOS's positional match: a child started before child IDs were derived, or under a `run_id` that changed.
        and sibling.startswith(siblings_prefix)
        and sibling not in taken
    ):
        await _position_events.setdefault(context, anyio.Event()).wait()
    # The child takes the next position when `workflow` is called, with no wait before it, so wake the waiting
    # calls now: they run once this call waits for its child, after it took the position.
    taken.add(child_id)
    _position_events.pop(context, anyio.Event()).set()
    with SetWorkflowID(child_id), SetWorkflowTimeout(timeout) if timeout is not None else nullcontext():
        return await workflow(*args)


async def _recorded_children(context: DBOSContext, parent_id: str) -> dict[int, str | None]:
    """The child workflow ID recorded at each of the parent's step positions before this workflow execution.

    Listed once per workflow execution, when it first runs a child workflow. A position recorded since then was
    recorded by the call that took it, with its own child.
    """
    recorded = _recorded_children_by_execution.get(context)
    if recorded is None:
        # DBOS has no public way to read from workflow code without recording a step, so this reads outside it.
        steps = await asyncio.create_task(
            DBOS.list_workflow_steps_async(parent_id, load_output=False, shard_key=context.shard_key),
            context=Context(),
        )
        recorded = _recorded_children_by_execution.setdefault(
            context, {step['function_id']: step['child_workflow_id'] for step in steps}
        )
    return recorded


async def _reject_unregistered_child_workflow(
    name: str, tool_args: dict[str, Any], *, ctx: RunContext[Any], tool: ToolsetTool[Any], config: Mapping[str, Any]
) -> Any:
    raise UserError(
        f'Tool {name!r} selects a DBOS child workflow, but its toolset has no registered child workflow. '
        'Give the `FunctionToolset` a unique `id`, and select the child workflow before the agent is constructed: '
        "in the tool's metadata (for the agent's own tools, `Agent(tools=[Tool(..., metadata=...)])` rather than a "
        'later `@agent.tool`), or with a `SetToolMetadata` capability.'
    )

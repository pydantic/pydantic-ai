from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, cast
from uuid import uuid4

from prefect import task
from prefect.context import FlowRunContext, TaskRunContext
from prefect.utilities.hashing import hash_objects

from pydantic_ai._request_settings import resolve_request_settings
from pydantic_ai._utils import now_utc
from pydantic_ai.agent import EventStreamHandler
from pydantic_ai.capabilities.abstract import _RunIdInputsFactory  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.durable_exec._base import BaseDurabilityCapability, conversation_id_from_run_id
from pydantic_ai.durable_exec._codec import IDENTITY_CODEC
from pydantic_ai.durable_exec._operation import (
    DurableOperationId,
    ToolsetCallToolId,
    ToolsetKind,
    ToolsetValidateToolArgumentsId,
)
from pydantic_ai.durable_exec._operation_backend import DurableOperationBackend
from pydantic_ai.durable_exec._spec import DurabilityEngineSpec
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import ToolsetTool

from ._cache_policies import _cacheable_value  # pyright: ignore[reportPrivateUsage]
from ._external_events import PrefectExternalEventWaiter
from ._model import _stamp_response_provenance  # pyright: ignore[reportPrivateUsage]
from ._operation_backend import PrefectOperationBackend, PrefectOperationConfig
from ._request_settings import dispatch_request_settings, dispatched_request_settings
from ._sequence import next_flow_sequence
from ._toolset import with_non_retryable_errors
from ._types import TaskConfig, default_task_config


@dataclass(init=False, kw_only=True)
class PrefectDurability(BaseDurabilityCapability[AgentDepsT]):
    """Capability that makes an agent durable by routing I/O through Prefect tasks.

    Built on the declarative base: the base owns toolset/model/event assembly, and this
    capability contributes the Prefect operation backend, transparency gate, and task configuration.
    """

    engine_spec = DurabilityEngineSpec(
        engine_name='Prefect',
        durable_unit_noun='task',
        durable_unit_plural='tasks',
        durable_container_noun='flow',
        codec=IDENTITY_CODEC,  # object-passing: Prefect serializes/caches internally
        unsupported_runtime_toolset_kinds=frozenset({'function', 'mcp', 'dynamic'}),
        wrapped_toolset_kinds=frozenset({'function', 'mcp', 'dynamic'}),
        toolset_lifecycles={'function': 'enter-always', 'mcp': 'enter-in-durable-unit', 'dynamic': 'enter-never'},
        tool_call_result_upgrade_lenient=True,  # cached payloads may predate value-wrapping
        journal_discovery=True,
        sequential_tools_in_durable_context=False,
        tool_config_key='prefect',
        # A flow run's task results are cached by input, so a retried flow doesn't replay its code by position.
        replays_orchestrator_code=False,
    )

    def _may_reask_unit_usage_patch(self) -> bool:
        # The base `_patched` answers `True` without recording anything, so asking again records nothing.
        return True

    def _current_usage_flow_run_id(self) -> str | None:
        flow_context = FlowRunContext.get()
        if flow_context is None or flow_context.flow_run is None:
            return None
        return str(flow_context.flow_run.id)

    # Tasks are keyed by their inputs, so a flow run an earlier release left in flight takes the new task as it
    # would a tool call it hadn't made yet.
    _records_wrapper_toolset_leaves = True
    # An event stream handler's task is keyed by its event, a `ModelResponseRejectedEvent` included.
    _times_streamed_responses = True

    def __init__(
        self,
        *,
        models: Mapping[str, Model] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        name: str | None = None,
        event_stream_handler_task_config: TaskConfig | None = None,
        model_task_config: TaskConfig | None = None,
        mcp_task_config: TaskConfig | None = None,
        tool_task_config: TaskConfig | None = None,
    ):
        """Create a PrefectDurability capability.

        The agent's model, name, and toolsets are discovered automatically.

        Args:
            models: Optional additional models keyed by ID for runtime model
                switching. The agent's primary model is always registered as
                `'default'`. A `Model` instance can't be serialized across the
                task boundary, so a run-time model (via `agent.run(model=...)`
                / `agent.override(model=...)`, or swapped in by an outer capability)
                has to be registered here and referenced by key (or passed as the
                registered instance); an unregistered instance is rejected, because
                rebuilding it from its `model_id` would build a different model.
                Model-name strings never need registering: they cross as the string
                the caller wrote and are built inside the task by the agent's
                `resolve_model_id` capability chain, then `infer_model`. To build a
                specific instance inside the task from such a string — a custom
                provider, or per-user credentials carried on `deps` — use the
                [`ResolveModelId`][pydantic_ai.capabilities.ResolveModelId] capability.
            event_stream_handler: Optional event stream handler. Model events are handled
                live inside model-request tasks, and tool events are handled in per-event tasks.
            name: Unique agent name used in the Prefect task names. Defaults to the agent's
                `name` when the capability is bound.
            event_stream_handler_task_config: Prefect task config for event stream handler tasks.
            model_task_config: Prefect task config for model request tasks.
            mcp_task_config: Prefect task config for MCP server tasks.
            tool_task_config: Default Prefect task config for tool call tasks. Per-tool
                overrides are configured via tool metadata, e.g.
                `@my_toolset.tool(metadata={'prefect': TaskConfig(...)})` (or `False` to skip
                task wrapping), or via the
                [`SetToolMetadata`][pydantic_ai.capabilities.SetToolMetadata] capability.
        """
        super().__init__(models=models, event_stream_handler=event_stream_handler, name=name)
        # Model and event-handler tasks compose the same non-retryable condition as tool tasks.
        self._model_task_config = with_non_retryable_errors(default_task_config | (model_task_config or {}))
        self._mcp_task_config = default_task_config | (mcp_task_config or {})
        self._tool_task_config = default_task_config | (tool_task_config or {})
        self._event_stream_handler_task_config = with_non_retryable_errors(
            default_task_config | (event_stream_handler_task_config or {})
        )

    # --- Behavioral hooks ---

    @property
    def in_durable_context(self) -> bool:
        return FlowRunContext.get() is not None

    @property
    def in_durable_unit(self) -> bool:
        return TaskRunContext.get() is not None or super().in_durable_unit

    def get_default_run_id(self) -> str | None:
        """Return an ID using the legacy flow-counter policy, or `None` outside a flow.

        This synchronous hook is retained for existing overrides. An override delegating to
        `super()` keeps the counter policy and its arrival-order dependence.
        Standard agent runs use cached random IDs instead; read the actual ID from
        [`RunContext.run_id`][pydantic_ai.tools.RunContext.run_id] or the run result's `run_id`.
        """
        context = FlowRunContext.get()
        if context is None:
            return None
        assert context.flow_run is not None
        return f'{context.flow_run.id}:{next_flow_sequence(context, "pydantic_ai:default_run_id")}'

    async def _get_default_run_id_for_inputs(self, get_inputs: _RunIdInputsFactory) -> str | None:
        # An existing subclass's public override remains authoritative, including a None result.
        if type(self).get_default_run_id is not PrefectDurability.get_default_run_id:
            return self.get_default_run_id()
        context = FlowRunContext.get()
        if context is None:
            return None
        assert context.flow_run is not None
        digest = hash_objects(_cacheable_value({'agent': self.name, **get_inputs()}), raise_on_failure=True)
        assert digest is not None
        # Keep the input digest internal: a public digest could verify guesses of sensitive inputs.
        # Reserve the ordinal before awaiting so identical concurrent calls have distinct cache keys.
        key = f'pydantic_ai:default_run_id:{digest}'
        sequence = next_flow_sequence(context, key)

        @task
        async def default_run_id(sequence_key: str, sequence: int) -> str:
            return str(uuid4())

        return await default_run_id.with_options(name=f'{self.name}__default_run_id', **default_task_config)(
            key, sequence
        )

    def get_default_conversation_id(self, run_id: str) -> str | None:
        return conversation_id_from_run_id(run_id) if self.in_durable_context else None

    async def get_run_start_time(self, run_id: str) -> datetime | None:
        context = FlowRunContext.get()
        if context is None:
            return None
        # A cached task keyed by the run's ID, so a flow retry counts the run's `timeout=` from when it
        # first started, even when concurrent runs reach this point in a different order. The counter
        # tells apart runs in one flow that reuse an ID; Prefect rebuilds it in the same order on retry.
        key = f'pydantic_ai:run_start_time:{run_id}'
        sequence = next_flow_sequence(context, key)

        @task
        async def run_start_time(sequence_key: str, sequence: int) -> datetime:
            return now_utc()

        return await run_start_time.with_options(name=f'{self.name}__run_start_time', **default_task_config)(
            key, sequence
        )

    def external_event_waiter(self) -> PrefectExternalEventWaiter:
        """Wait for external events durably, with a flow run input the flow polls for."""
        return PrefectExternalEventWaiter(self.name)

    async def _replay_stable_token(self, ctx: RunContext[AgentDepsT]) -> str | None:
        # Only a `DurableWorkspace` asks, and it exists only inside a flow.
        context = FlowRunContext.get()
        assert context is not None
        # A cached task keyed by the run's ID and the flow run, like the run start time, so a flow retry hands
        # its `ensure` the token the first attempt drew, and another flow run with the same `run_id` draws its own.
        # The counter assumes runs in one flow that reuse an ID reach `ensure` in the same order on retry.
        key = f'pydantic_ai:workspace_create_token:{ctx.run_id}'
        sequence = next_flow_sequence(context, key)

        @task
        async def workspace_create_token(sequence_key: str, sequence: int) -> str:
            return uuid4().hex

        return await workspace_create_token.with_options(
            name=f'{self.name}__workspace_create_token', **default_task_config
        )(key, sequence)

    def get_durable_operation_backend(self) -> DurableOperationBackend[TaskConfig]:
        def tool_config(
            operation_id: DurableOperationId, tool: object | None, tool_name: str
        ) -> TaskConfig | Literal[False]:
            assert isinstance(operation_id, ToolsetCallToolId | ToolsetValidateToolArgumentsId)
            kind = operation_id.toolset_kind
            config = self._build_resolve_tool_config(self._toolset_base_config(kind))(
                cast(ToolsetTool[Any] | None, tool), tool_name
            )
            return cast(TaskConfig | Literal[False], config)

        return PrefectOperationBackend(
            config=PrefectOperationConfig(
                model=self._model_task_config,
                event=self._event_stream_handler_task_config,
                capability=default_task_config,
                tool=self._tool_task_config,
                resolve_tool=tool_config,
            ),
            event_sequence_key=f'pydantic_ai_event_sequence:{self.name}',
        )

    # --- Config knobs ---

    def _toolset_base_config(self, kind: ToolsetKind) -> Any:
        return self._mcp_task_config if kind == 'mcp' else self._tool_task_config

    def _normalize_unit_config(self, config: Any) -> Any:
        return with_non_retryable_errors(config)

    def _stamp_response(self, response: ModelResponse, messages: list[ModelMessage]) -> None:
        _stamp_response_provenance(response, messages)

    @asynccontextmanager
    async def _model_request_dispatch_scope(self, ctx: RunContext[AgentDepsT], model: Model) -> AsyncGenerator[None]:
        # Prefect computes the task's cache key before the task runs, so the settings are resolved here, in the flow,
        # for the key to include their digest, and handed to the task without becoming one of its parameters.
        with dispatch_request_settings(await resolve_request_settings(ctx, model)):
            yield

    async def _unit_request_settings(self, ctx: RunContext[AgentDepsT], model: Model) -> ModelSettings | None:
        dispatched = dispatched_request_settings()
        # Every model request task is dispatched in `_model_request_dispatch_scope`, in the flow's process.
        assert dispatched is not None
        return dispatched.settings

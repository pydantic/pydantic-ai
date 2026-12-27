from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast

from temporalio import activity, workflow
from temporalio.workflow import ActivityConfig

from pydantic_ai import FunctionToolset, ToolsetTool
from pydantic_ai.durable_exec._engine_support import dump_json_function_args
from pydantic_ai.durable_exec._toolset import (
    CallToolResult,
    DurableFunctionToolset,
    ToolConfig,
    holds_tool_instance_defaults,
    listing_tools_before_tool_instance_defaults,
    unwrap_tool_call_result,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets.function import FunctionToolsetTool

from ._activity_execution import execute_activity
from ._payload_converter import record_activity_result
from ._run_context import TemporalRunContext, activity_run_context
from ._toolset import (
    CallToolParams,
    call_tool_in_activity,
    heartbeating,
    resolve_tool_activity_config,
    tool_result_payload_errors,
)

if TYPE_CHECKING:
    from pydantic_ai.agent.abstract import AbstractAgent

_TOOL_INSTANCE_DEFAULTS_PATCH = 'pydantic_ai:function_toolset_defaults_on_tool_instances'
"""`workflow.patched()` ID marking histories in which `FunctionToolset` applied its `sequential` and `defer_loading` to `Tool` instances."""


@contextmanager
def gate_tool_instance_defaults(toolset: FunctionToolset[AgentDepsT]) -> Generator[None]:
    """List `toolset`'s `Tool` instances without the `sequential` and `defer_loading` a `FunctionToolset` set on them, in histories recorded before it did.

    A sequential or deferred tool changes which activities the workflow schedules, so those histories
    replay only without them.
    """
    if holds_tool_instance_defaults(toolset) and not workflow.patched(_TOOL_INSTANCE_DEFAULTS_PATCH):
        with listing_tools_before_tool_instance_defaults():
            yield
    else:
        yield


def temporalize_function_toolset(
    toolset: FunctionToolset[AgentDepsT],
    *,
    activity_name_prefix: str,
    activity_config: ActivityConfig,
    tool_activity_config: dict[str, ActivityConfig | Literal[False]],
    deps_type: type[AgentDepsT],
    run_context_type: type[TemporalRunContext[AgentDepsT]] = TemporalRunContext[AgentDepsT],
    agent: AbstractAgent[AgentDepsT, Any] | None = None,
) -> DurableFunctionToolset[AgentDepsT]:
    async def call_tool_activity(params: CallToolParams, deps: AgentDepsT) -> CallToolResult:
        async with heartbeating():
            with activity_run_context(run_context_type, params.serialized_run_context, deps=deps, agent=agent) as ctx:
                try:
                    if params.tool_def is not None:
                        # Rebuild the tool from the definition the workflow prepared, so a tool's `prepare`
                        # function isn't run a second time here against the activity's limited run context.
                        tool = toolset.tool_for_tool_def(params.tool_def, ctx=ctx, original_name=params.original_name)
                    else:
                        # Only reachable for an activity scheduled by a worker predating `tool_def` on these
                        # params; re-prepare so in-flight executions still complete across the upgrade.
                        tool = (await toolset.get_tools(ctx))[params.name]
                except KeyError as exc:
                    raise UserError(
                        f'Tool {params.name!r} not found in toolset {toolset.id!r}. '
                        'Removing or renaming tools during an agent run is not supported with Temporal.'
                    ) from exc
                return record_activity_result(
                    await call_tool_in_activity(toolset, params.name, params.tool_args, ctx, tool)
                )

    call_tool_activity.__annotations__['deps'] = deps_type
    registered_activity = activity.defn(name=f'{activity_name_prefix}__toolset__{toolset.id}__call_tool')(
        call_tool_activity
    )

    def resolve_tool_config(tool: ToolsetTool[Any] | None, name: str) -> ToolConfig:
        config = resolve_tool_activity_config(tool, name, tool_activity_config)
        if config is False:
            assert isinstance(tool, FunctionToolsetTool)
            if not tool.is_async:
                raise UserError(
                    f'Temporal activity config for tool {name!r} has been explicitly set to `False` (activity disabled by `durable=False`, its Temporal metadata or `tool_activity_config`), '
                    'but non-async tools are run in threads which are not supported outside of an activity. Make the tool function async instead.'
                )
        return config

    async def call_tool_operation(
        name: str,
        tool_args: dict[str, Any],
        *,
        ctx: RunContext[AgentDepsT],
        tool: ToolsetTool[AgentDepsT],
        config: Mapping[str, Any],
    ) -> Any:
        merged_config = cast(
            'ActivityConfig',
            {
                'summary': f'call tool: {toolset.id}:{name}',
                **activity_config,
                **config,
            },
        )
        with tool_result_payload_errors(name):
            result = await execute_activity(
                activity=registered_activity,
                args=[
                    CallToolParams(
                        name=name,
                        # `PydanticAIPayloadConverter` dumps with `to_json`, which dumps by alias by default.
                        tool_args=dump_json_function_args(toolset, tool, tool_args, by_alias=True, round_trip=True),
                        serialized_run_context=run_context_type.serialize_run_context(ctx),
                        tool_def=tool.tool_def,
                        # A `prepare` function can expose a tool under a different name than the toolset
                        # holds it under; the activity needs the latter to find the function to call.
                        original_name=tool.original_name if isinstance(tool, FunctionToolsetTool) else None,
                    ),
                    ctx.deps,
                ],
                **merged_config,
            )
        return unwrap_tool_call_result(result)

    return DurableFunctionToolset(
        toolset,
        in_durable_context=workflow.in_workflow,
        listing_in_durable_context=partial(gate_tool_instance_defaults, toolset),
        call_tool_operation=call_tool_operation,
        resolve_tool_config=resolve_tool_config,
        lifecycle='enter-outside-durable',
        durable_registrations=[registered_activity],
        durable_config=activity_config,
    )


TemporalFunctionToolset = DurableFunctionToolset

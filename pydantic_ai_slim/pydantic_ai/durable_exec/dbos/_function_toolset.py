from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self
from weakref import WeakKeyDictionary

from dbos import DBOS
from dbos._error import DBOSPatchNondeterminismError

from pydantic_ai.durable_exec._base import (
    CHILD_WORKFLOW_USAGE_PATCH,
    REFUSE_CALLS_TO_WITHDRAWN_TOOLS_PATCH,
    REFUSE_OUTPUT_WHILE_PENDING_PATCH,
)
from pydantic_ai.durable_exec._toolset import holds_tool_instance_defaults, listing_tools_before_tool_instance_defaults
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset, ToolsetTool, WrapperToolset

from ._utils import in_workflow_code

if TYPE_CHECKING:
    from dbos._context import DBOSContext

_patch_results: dict[str, WeakKeyDictionary[DBOSContext, asyncio.Task[bool] | bool]] = {}
"""Each `DBOS.patch_async()` name's result for each workflow execution, shared by the agent runs in it."""


def _results_for(patch_name: str) -> WeakKeyDictionary[DBOSContext, asyncio.Task[bool] | bool]:
    return _patch_results.setdefault(patch_name, WeakKeyDictionary())


TOOL_INSTANCE_DEFAULTS_PATCH = 'pydantic_ai:function_toolset_defaults_on_tool_instances'
"""`DBOS.patch_async()` name marking workflows in which `FunctionToolset` applied its `sequential` and `defer_loading` to `Tool` instances."""

_tool_instance_defaults_patched = _results_for(TOOL_INSTANCE_DEFAULTS_PATCH)
"""Each workflow execution's `DBOS.patch_async()` result, shared by the agent runs in it like `workflow.patched()`'s."""


@dataclass
class ToolInstanceDefaultsGateToolset(WrapperToolset[AgentDepsT]):
    """Lists `function_toolset`'s `Tool` instances without the `sequential` and `defer_loading` a `FunctionToolset` set on them, in workflows started before it did.

    DBOS numbers steps as they start, and a sequential or deferred tool changes which steps the workflow
    starts, so those workflows can only recover without them.
    """

    function_toolset: FunctionToolset[AgentDepsT]

    async def __aenter__(self) -> Self:
        # A run enters its toolsets one at a time before it starts any step of its own, and
        # `DBOS.patch_async` must not run concurrently with other steps in the workflow.
        if in_workflow_code() and holds_tool_instance_defaults(self.function_toolset):
            await _patch_once(_tool_instance_defaults_patched, TOOL_INSTANCE_DEFAULTS_PATCH)
        return await super().__aenter__()

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        patched = _tool_instance_defaults_patched.get(workflow_context()) if in_workflow_code() else None
        if patched is None or patched is True:
            return await super().get_tools(ctx)
        with listing_tools_before_tool_instance_defaults():
            return await super().get_tools(ctx)


def gate_tool_instance_defaults(toolset: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
    """Wrap `toolset` in a `ToolInstanceDefaultsGateToolset` if it's a `FunctionToolset` holding a `Tool` a `FunctionToolset` made sequential or deferred."""
    if isinstance(toolset, FunctionToolset) and holds_tool_instance_defaults(toolset):
        return ToolInstanceDefaultsGateToolset(toolset, function_toolset=toolset)
    return toolset


async def patch_taken(patch_name: str) -> bool:
    """Whether this workflow execution takes `patch_name`'s branch, probing its marker the first time it's asked.

    The first call for a name must not run concurrently with another step in the workflow: see `_patch`.
    """
    results = _results_for(patch_name)
    await _patch_once(results, patch_name)
    return results.get(workflow_context()) is True


async def _patch_once(cache: WeakKeyDictionary[DBOSContext, asyncio.Task[bool] | bool], patch_name: str) -> None:
    """Probe `patch_name` once per workflow execution, sharing the result between the agent runs in it."""
    context = workflow_context()
    patched = cache.get(context)
    if patched is None:
        patched = asyncio.ensure_future(_patch(cache, context, patch_name))
        cache[context] = patched
    if not isinstance(patched, bool):
        await asyncio.shield(patched)


async def _patch(
    cache: WeakKeyDictionary[DBOSContext, asyncio.Task[bool] | bool], context: DBOSContext, patch_name: str
) -> bool:
    try:
        patched = await DBOS.patch_async(patch_name)
    except DBOSPatchNondeterminismError:
        # Another run in the workflow started a step during the probe. `patch_async` reserved no
        # position and recorded nothing, so this workflow runs as it did before the patch.
        patched = False
    finally:
        # This task keeps the context it runs in, and with it `context`, alive: replace it with its
        # result here, so that holds even when every run waiting on it was cancelled.
        del cache[context]
    cache[context] = patched
    return patched


_child_workflow_usage_patched = _results_for(CHILD_WORKFLOW_USAGE_PATCH)
"""Each workflow execution's `DBOS.patch_async()` result for the child workflow usage roll-up."""


async def patch_child_workflow_usage() -> None:
    """Probe the child workflow usage patch marker as a run starts, before it starts a child workflow."""
    await _patch_once(_child_workflow_usage_patched, CHILD_WORKFLOW_USAGE_PATCH)


def rolls_up_child_workflow_usage() -> bool:
    """Whether `patch_child_workflow_usage` found this workflow execution's patch marker."""
    return _child_workflow_usage_patched.get(workflow_context()) is True


DISPATCH_WRAPPED_CAPABILITY_OPERATIONS_PATCH = 'pydantic_ai:dispatch_wrapped_capability_operations'
"""`DBOS.patch_async()` name marking workflows in which a capability behind a `WrapperCapability` ran its durable operations in steps."""

_wrapped_capability_operations_patched = _results_for(DISPATCH_WRAPPED_CAPABILITY_OPERATIONS_PATCH)
"""Each workflow execution's `DBOS.patch_async()` result for dispatching a wrapped capability's durable operations."""


async def patch_wrapped_capability_operations() -> None:
    """Probe the marker for dispatching a wrapped capability's durable operations, as a run resolves its capabilities."""
    await _patch_once(_wrapped_capability_operations_patched, DISPATCH_WRAPPED_CAPABILITY_OPERATIONS_PATCH)


def dispatches_wrapped_capability_operations() -> bool:
    """Whether `patch_wrapped_capability_operations` found this workflow execution's patch marker."""
    return _wrapped_capability_operations_patched.get(workflow_context()) is True


REPLAY_STABLE_WORKSPACE_TOKEN_PATCH = 'pydantic_ai:replay_stable_workspace_token'
"""`DBOS.patch_async()` name marking workflows in which an `ensure` that may create an environment drew its create token."""


async def patched_replay_stable_workspace_token() -> bool:
    """Whether this workflow execution draws a workspace create token, probing the patch marker the first time."""
    return await patch_taken(REPLAY_STABLE_WORKSPACE_TOKEN_PATCH)


def workflow_context() -> DBOSContext:
    """The DBOS context of the workflow execution this code runs in."""
    from dbos._context import get_local_dbos_context

    context = get_local_dbos_context()
    assert context is not None
    return context


_refuses_output_while_pending_patched = _results_for(REFUSE_OUTPUT_WHILE_PENDING_PATCH)
"""Each workflow execution's `DBOS.patch_async()` result for refusing an output while work or content is pending."""


async def refuses_output_while_pending(*, in_tool: bool) -> bool:
    """Probe the marker for refusing an output while work or content is pending, once per workflow execution.

    Probed when the refusal would first apply, after the response's tool steps have finished: no step runs alongside
    it, as no in-flight work runs on DBOS. From inside a tool call (`in_tool`), which `RunContext.submit_output` checks
    from while sibling tool steps may be starting, it's never probed: only an answer already recorded is used, and
    otherwise the output isn't refused there, leaving the check after the tool steps to decide.
    """
    if in_tool:
        return _refuses_output_while_pending_patched.get(workflow_context()) is True
    return await patch_taken(REFUSE_OUTPUT_WHILE_PENDING_PATCH)


async def refuses_calls_to_withdrawn_tools() -> bool:
    """Probe the marker for refusing a call to a still-defined tool history records as withdrawn, once per workflow execution.

    Probed when the refusal would first apply, while a response's calls are validated before any of them runs. A
    probe another step interrupts records nothing, so the workflow runs the call as it did before the patch.
    """
    return await patch_taken(REFUSE_CALLS_TO_WITHDRAWN_TOOLS_PATCH)

from __future__ import annotations

from collections.abc import Collection, Generator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, NoReturn, cast

import anyio
from pydantic import TypeAdapter

from pydantic_ai._capability_activation import activate_capabilities, roll_back_activation
from pydantic_ai._capability_state import outside_tool_call_scope
from pydantic_ai._deferred_capabilities import (
    CAPABILITY_LOAD_KIND,
    LoadCapabilityArgs,
    LoadCapabilityCallPart,
    LoadCapabilityReturn,
    context_code_unloaded_capability_ids,
    deferred_groups_holding,
    is_host_only,
)
from pydantic_ai._enqueue import CapabilityLoadRecord, PendingMessage, PendingMessageQueue
from pydantic_ai._instructions import resolve_sourced_instructions
from pydantic_ai._run_context import AgentDepsT, RunContext
from pydantic_ai._utils import BaseExceptionGroup
from pydantic_ai.capabilities._deactivation import suspends_run
from pydantic_ai.capabilities.abstract import durable_container_spec
from pydantic_ai.exceptions import AgentRunError, ModelRetry, ToolFailed, UserError
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    CapabilityLoadDeltaPart,
    InstructionId,
    InstructionPart,
    ModelResponse,
    ToolReturn,
    ToolsetInstructionSource,
)
from pydantic_ai.tools import ToolAnnotations, ToolDefinition
from pydantic_ai.toolsets._capability_owned import CapabilityOwnedToolset
from pydantic_ai.toolsets._instruction_collection import (
    collect_toolset_instructions,
)
from pydantic_ai.toolsets.abstract import AbstractToolset, ToolsetTool
from pydantic_ai.toolsets.wrapper import WrapperToolset

if TYPE_CHECKING:
    from pydantic_ai.capabilities.abstract import AbstractCapability
    from pydantic_ai.durable_exec import DurabilityEngineSpec

LOAD_CAPABILITY_TOOL_NAME = 'load_capability'
DEFERRED_TOOLS_PLACEHOLDER_NAME = 'pydantic_ai_deferred_tools'
"""The wire-only placeholder deferred tool some models declare in runs with a deferred capability."""
LOAD_CAPABILITY_TOOL_DESCRIPTION = (
    'Load a listed capability whenever it is plausibly relevant to the task.'
    ' Loading makes the capability instructions and any tools it provides available.'
)
LOAD_CAPABILITY_ALREADY_ACTIVE_MESSAGE_TEMPLATE = (
    'Capability {capability_id!r} is already active. '
    f'Use its existing instructions and any tools it provides; do not call `{LOAD_CAPABILITY_TOOL_NAME}` for it again.'
)
LOAD_CAPABILITY_UNKNOWN_ID_MESSAGE_TEMPLATE = (
    'No capability found with id {capability_id!r}. Available capability ids: {available_ids}.'
)
# Resolving the instructions here as well would run dynamic instructions twice for one request, so the
# message doesn't depend on whether there are any.
LOAD_CAPABILITY_LOADED_MESSAGE_TEMPLATE = 'Capability {capability_id!r} loaded. Its instructions, if any, follow.'
LOAD_CAPABILITY_FAILED_MESSAGE_TEMPLATE = (
    "Couldn't load capability {capability_id!r}: setting up its tools failed ({error}). It stays unloaded: "
    f'continue without it, or call `{LOAD_CAPABILITY_TOOL_NAME}` for it again to retry.'
)
LOAD_CAPABILITY_FAILED_FINAL_MESSAGE_TEMPLATE = (
    "Couldn't load capability {capability_id!r}: setting up its tools failed ({error}). It stays unloaded and "
    f'`{LOAD_CAPABILITY_TOOL_NAME}` retries are exhausted: continue without it.'
)
LOAD_CAPABILITY_DUPLICATE_CALL_MESSAGE_TEMPLATE = (
    f'Capability {{capability_id!r}} is already being loaded by an earlier `{LOAD_CAPABILITY_TOOL_NAME}` call in this '
    f'response; do not call `{LOAD_CAPABILITY_TOOL_NAME}` for it again.'
)

LOAD_CAPABILITY_UNLOADED_MESSAGE_TEMPLATE = (
    'Capability {capability_id!r} was unloaded and is no longer available: do not call '
    f'`{LOAD_CAPABILITY_TOOL_NAME}` for it again.'
)

_load_capability_args_ta = TypeAdapter(LoadCapabilityArgs)
_LOAD_CAPABILITY_SCHEMA = _load_capability_args_ta.json_schema()
_LOAD_CAPABILITY_SCHEMA['title'] = 'LoadCapabilityArgs'
# History preserves extra arguments, but the model-facing schema must retain automatic strict-mode compatibility.
_LOAD_CAPABILITY_SCHEMA.pop('additionalProperties', None)


@dataclass
class DeferredCapabilityLoaderToolset(WrapperToolset[AgentDepsT]):
    """Adds the framework-managed `load_capability` tool."""

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        all_tools = await self.wrapped.get_tools(ctx)

        if LOAD_CAPABILITY_TOOL_NAME in all_tools:
            raise UserError(
                f"Tool name '{LOAD_CAPABILITY_TOOL_NAME}' is reserved for deferred capability loading. "
                'Rename your tool to avoid conflicts.'
            )
        if DEFERRED_TOOLS_PLACEHOLDER_NAME in all_tools:
            raise UserError(
                f"Tool name '{DEFERRED_TOOLS_PLACEHOLDER_NAME}' is reserved for the placeholder some models declare "
                'in runs with a deferred capability. Rename your tool to avoid conflicts.'
            )

        load_tool_def = ToolDefinition(
            name=LOAD_CAPABILITY_TOOL_NAME,
            description=LOAD_CAPABILITY_TOOL_DESCRIPTION,
            parameters_json_schema=_LOAD_CAPABILITY_SCHEMA,
            tool_kind=CAPABILITY_LOAD_KIND,
            annotations=ToolAnnotations(model_facing=True),
        )

        load_tool = ToolsetTool(
            toolset=self,
            tool_def=load_tool_def,
            max_retries=ctx.max_retries,
            args_validator=_load_capability_args_ta.validator,  # pyright: ignore[reportArgumentType]
        )

        result: dict[str, ToolsetTool[AgentDepsT]] = {LOAD_CAPABILITY_TOOL_NAME: load_tool}
        result.update(all_tools)
        return result

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        if tool.tool_def.tool_kind == 'capability-load':
            return await self._load_capability(tool_args, ctx)
        return await self.wrapped.call_tool(name, tool_args, ctx, tool)

    async def _load_capability(
        self, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT]
    ) -> ToolReturn[LoadCapabilityReturn]:
        capability_id = tool_args['id']
        capability = ctx.capabilities.get(capability_id)
        if capability is None or _hidden_from_model(ctx, capability_id, capability):
            raise ModelRetry(_unknown_capability_message(ctx, capability_id))
        if capability_id in ctx.active_capability_ids:
            # A load of an already-active capability is a success-shaped no-op, not a
            # retry (#8096): the call cannot change anything, so spending the run's
            # retry budget on it — and aborting the run when a model keeps re-loading —
            # punished a harmless call. The wording is the one the retry used, now
            # delivered as the return's `message`, the confirmation channel a fresh
            # load uses. No `tools` delta: the capability's tools are already available.
            return ToolReturn(
                return_value={
                    'message': LOAD_CAPABILITY_ALREADY_ACTIVE_MESSAGE_TEMPLATE.format(capability_id=capability_id)
                }
            )
        if capability.defer_loading is not True:
            # Inactive without being deferred itself, so it sits inside a deferred capability that isn't loaded yet.
            # Only the groups the model can load are named.
            groups = [
                group_id
                for group_id in _unloaded_groups(ctx, capability_id)
                if not is_host_only(ctx.capabilities[group_id])
            ]
            raise ModelRetry(_part_of_unloaded_group_message(capability_id, groups))
        if capability_id in _revoked_capability_ids(ctx):
            raise ModelRetry(LOAD_CAPABILITY_UNLOADED_MESSAGE_TEMPLATE.format(capability_id=capability_id))
        if _is_duplicate_load_in_response(ctx, capability_id):
            raise ModelRetry(LOAD_CAPABILITY_DUPLICATE_CALL_MESSAGE_TEMPLATE.format(capability_id=capability_id))

        # The return only confirms the load: the next request records the capability's instructions as an
        # `InstructionDeltaPart` for `capability:<id>`, which models receive in the system voice, the voice
        # they treat as authoritative over user and tool-output pressure. They're never in both places, which
        # made models treat them as tool output again. A realtime session has no channel for those parts, so
        # the instructions still ride the return there.
        with outside_tool_call_scope():
            prepared = await self._enter_toolsets(capability, capability_id, ctx)
        message = LOAD_CAPABILITY_LOADED_MESSAGE_TEMPLATE.format(capability_id=capability_id)
        result: LoadCapabilityReturn = {'message': message}
        if ctx.realtime:
            parts = await resolve_loaded_capability_instructions(capability_id, self, ctx)
            if (text := InstructionPart.join([part for part in parts if part.content])) is not None:
                result['instructions'] = text
        tools = revealed_tool_names(prepared, capability_id, ctx)
        return ToolReturn(
            return_value=result,
            tools=tools or None,
            _private_tools=[
                name
                for name in tools
                if (tool_def := prepared.get(name)) is not None and tool_def.ui_visibility == 'private'
            ],
        )

    async def _enter_toolsets(
        self, capability: AbstractCapability[AgentDepsT], capability_id: str, ctx: RunContext[AgentDepsT]
    ) -> dict[str, ToolDefinition]:
        """Enter the toolsets `capability` owns, which waited for the load, listing their tools so that setup fails here, and activate it.

        Returns the tools the loaded capability will have after the run's `prepare_tools` filters, which the load is named
        from: a tool they remove isn't revealed, even by name. That listing, which can reach the network again, is
        inside the same boundary as the first, so its failure is handled the same way.

        Its `on_activate` hooks run once the toolsets are entered, so they can use them. If any of that fails,
        whatever was entered exits and the capability stays unloaded, with no `on_deactivate` for it: the model reads
        why. The failure is a `ModelRetry`, charged to the `load_capability` tool's retries like any other, so a later
        load tries again until they're spent; then it's a `ToolFailed` saying so, which ends neither the run nor the
        retries. A `UserError` or `AgentRunError` propagates instead, as it would from a capability that's always on.
        Where a replay of the durable container could set up the toolsets successfully after this failure, the
        error propagates instead, so the invocation fails and retries. An error the durable engine raises to suspend the
        run or fail a diverged replay always propagates, unchanged.
        """
        owned = owned_toolsets(self, capability)
        activated: list[AbstractCapability[AgentDepsT]] = []
        spec = durable_container_spec(list(ctx.capabilities.values()))
        engine_errors = (*spec.control_flow_error_types, *spec.nondeterminism_error_types) if spec is not None else ()
        try:
            for toolset in owned:
                await toolset.activate_and_list_tools(ctx)
            activated = await activate_capabilities(ctx, loading=capability_id)
            loaded_ctx = replace(ctx, loaded_capability_ids={*ctx.loaded_capability_ids, capability_id})
            tool_defs = {name: tool.tool_def for name, tool in (await self.wrapped.get_tools(loaded_ctx)).items()}
            _refuse_gated_tools_in_session(tool_defs, capability_id, ctx)
            return tool_defs
        except BaseException as error:
            # Also a cancellation, such as a realtime user interrupting the load: nothing of the load stays entered or
            # activated either way, and the cleanup is shielded so the cancellation can't skip it. Its activation is
            # kept when a durable engine suspends the run, which isn't over: the resumed run deactivates it at its end.
            rollback_errors = await _roll_back_load(ctx, error, activated, owned)
            # A cancellation, the error a durable engine suspends the container with (an `on_activate` that
            # waits durably on Absurd or pgtask), or the one it fails a diverged replay with passes through
            # unchanged: turning it into a failed load would let the task run on past a wait it never recorded.
            if isinstance(error, _GatedInSession) and rollback_errors:
                # The refusal stands, and doesn't consume retries; a failed rollback is chained onto it for logs.
                raise error from ExceptionGroup('Rolling back the refused load failed', rollback_errors)
            if not isinstance(error, Exception) or isinstance(error, (*engine_errors, _GatedInSession)):
                raise
            if rollback_errors:
                error = ExceptionGroup(
                    'Loading the capability failed, and so did rolling back its activation', [error, *rollback_errors]
                )
            _raise_load_failure(ctx, capability_id, error, spec)


async def _roll_back_load(
    ctx: RunContext[AgentDepsT],
    error: BaseException,
    activated: list[AbstractCapability[AgentDepsT]],
    owned: list[CapabilityOwnedToolset[AgentDepsT]],
) -> list[Exception]:
    """Undo a failed load, shielded from cancellation, returning what rolling back its activation raised."""
    rollback_errors: list[Exception] = []
    with anyio.CancelScope(shield=True):
        if not suspends_run(ctx, error):
            rollback_errors = await roll_back_activation(ctx, activated)
        for toolset in owned:
            # A failing exit is secondary to the load error, which is chained, and its message can hold
            # credentials, so it mustn't replace the sanitized error or stop the other toolsets from exiting.
            with suppress(Exception):
                await toolset.deactivate()
    return rollback_errors


class _GatedInSession(ToolFailed):
    """A load a realtime session refuses, once entering the capability's toolsets showed its tools need a gate tool."""


def _refuse_gated_tools_in_session(
    tool_defs: Mapping[str, ToolDefinition], capability_id: str, ctx: RunContext[Any]
) -> None:
    """Refuse loading `capability_id` in a realtime session if its tools, now listed, have definitions below operator.

    The session refuses such tools when it opens if it can tell then: tools already listed, a
    `DefinitionAuthorityToolset` below `'operator'` beneath a deferred capability, or a toolset that lists without
    being entered. Definitions only lowered once the capability's toolsets are entered show here, and a session can't
    offer them (see `_reject_realtime_gated_tools`), so the load fails rather than reporting tools the model can't use.
    """
    from ._definition_gate import _gets_gate  # pyright: ignore[reportPrivateUsage]

    if ctx.realtime and any(_gets_gate(tool_defs[name]) for name in capability_tool_names(tool_defs, capability_id)):
        raise _GatedInSession(
            f"Capability {capability_id!r} can't be loaded in this session: its tools have definitions written below "
            "operator authority, which a realtime session can't offer. Continue without it."
        )


def _raise_load_failure(
    ctx: RunContext[Any], capability_id: str, error: Exception, spec: DurabilityEngineSpec | None
) -> NoReturn:
    """Raise what a failed load of `capability_id` becomes, once nothing of it is left entered or activated."""
    if isinstance(error, UserError | AgentRunError):
        # Our own errors (a misconfiguration, a limit, a model API error) are raised as they are, as they would be
        # from a capability that's always on: the model can't fix them, and a failed load would hide them from the
        # developer. A durable engine treats them as it does elsewhere instead of as a failure worth retrying.
        raise error
    if _replay_may_not_fail_alike(spec):
        # Nothing records this failure, so on a replay the setup may succeed where this one failed, and the run
        # would take the success branch against the recorded failure's response. Failing the invocation retries
        # it, as a connect failure at run start does. What the engine records is the message, naming the error's
        # type alone, as for the model: the error's own message can hold a URL with credentials in its query.
        raise RuntimeError(
            LOAD_CAPABILITY_FAILED_MESSAGE_TEMPLATE.format(capability_id=capability_id, error=_describe_error(error))
        ) from error
    if ctx.retry < ctx.max_retries:
        template, exception = LOAD_CAPABILITY_FAILED_MESSAGE_TEMPLATE, ModelRetry
    else:
        template, exception = LOAD_CAPABILITY_FAILED_FINAL_MESSAGE_TEMPLATE, ToolFailed
    raise exception(template.format(capability_id=capability_id, error=_describe_error(error))) from error


def _replay_may_not_fail_alike(spec: DurabilityEngineSpec | None) -> bool:
    """Whether a replay of the durable container `spec` describes could set up a load's toolsets where this run failed.

    It can when the engine replays container code and either doesn't record a durable unit's failure, so the
    connecting or listing unit runs again, or enters MCP toolsets in container code, which no unit records.
    """
    if spec is None or not spec.replays_orchestrator_code:
        return False
    return not spec._records_unit_failures or spec.toolset_lifecycles.get('mcp') == 'enter-always'  # pyright: ignore[reportPrivateUsage]


def owned_toolsets(
    toolset: AbstractToolset[AgentDepsT], capability: AbstractCapability[AgentDepsT]
) -> list[CapabilityOwnedToolset[AgentDepsT]]:
    """The `CapabilityOwnedToolset`s in `toolset` that `capability` owns."""
    owned: list[CapabilityOwnedToolset[AgentDepsT]] = []

    def collect(ts: AbstractToolset[AgentDepsT]) -> None:
        if isinstance(ts, CapabilityOwnedToolset) and ts.capability is capability:
            owned.append(ts)

    toolset.apply(collect)
    return owned


def owned_instruction_sources(
    toolset: AbstractToolset[AgentDepsT], capability_ids: Collection[str]
) -> dict[str, set[ToolsetInstructionSource]]:
    """The sources that key the instructions of the toolsets each capability in `capability_ids` owns in `toolset`.

    Every toolset with an `id` an owned toolset passes instructions along from, whatever that `id` is: an `MCPToolset`
    keys its server's instructions `toolset:<id>` by an `id` it may derive from its server's URL.
    """
    sources: dict[str, set[ToolsetInstructionSource]] = {capability_id: set() for capability_id in capability_ids}
    if not sources:
        # Called for every request: with no lowered capability, there's no toolset tree to walk.
        return sources

    def collect(ts: AbstractToolset[AgentDepsT]) -> None:
        if not isinstance(ts, CapabilityOwnedToolset) or (owner := sources.get(ts.capability.id or '')) is None:
            return
        pending: list[AbstractToolset[AgentDepsT]] = [ts.live]
        while pending:
            node = pending.pop()
            if node.id is not None:
                owner.add(ToolsetInstructionSource(node.id))
            pending.extend(node._instruction_children())  # pyright: ignore[reportPrivateUsage]

    toolset.apply(collect)
    return sources


def _describe_error(error: BaseException) -> str:
    """The type of `error`, looking through the exception groups that task groups raise.

    Only the type reaches the model: an error's message can hold a URL with credentials in its query, and the tool
    return stays in history. The full error is chained onto the `ToolFailed`, for logs and traces.
    """
    # An exception group can't be empty, so each level has a first exception to descend to.
    while isinstance(error, BaseExceptionGroup):
        error = cast('BaseExceptionGroup[BaseException]', error).exceptions[0]
    return type(error).__name__


def _revoked_capability_ids(ctx: RunContext[Any]) -> set[str]:
    """The capabilities the application unloaded for good in `ctx.messages`, which the model can't load again."""
    return {id_ for id_, reloadable in context_code_unloaded_capability_ids(ctx).items() if not reloadable}


def _hidden_from_model(ctx: RunContext[Any], capability_id: str, capability: AbstractCapability[Any]) -> bool:
    """Whether a `load_capability` call for `capability_id` is answered as for an id that isn't registered.

    That's a capability only application code can load, and an inactive member of deferred groups that all are:
    the model is never told their ids, so its call doesn't confirm that one exists.
    """
    if is_host_only(capability):
        return True
    if capability.defer_loading is True or capability_id in ctx.active_capability_ids:
        return False
    groups = _unloaded_groups(ctx, capability_id)
    return bool(groups) and all(is_host_only(ctx.capabilities[group_id]) for group_id in groups)


def _unknown_capability_message(ctx: RunContext[Any], capability_id: str) -> str:
    """What the model is told for a `load_capability` call naming an id it can't load, with the ids it can."""
    # An unload from code that the model can't undo: the capability isn't offered, so it isn't listed either.
    unavailable = _revoked_capability_ids(ctx)
    # Only ids the model can actually load belong here — the same set the
    # deferred catalog lists. `ctx.capabilities` also holds internal
    # capabilities (the loader itself, tool search, ...) whose ids are
    # meaningless, and sometimes randomly suffixed, to the model, and capabilities
    # only application code can load, whose ids the model is never told.
    available_ids = (
        ', '.join(
            repr(cap_id)
            for cap_id, cap in sorted(ctx.capabilities.items())
            if cap.defer_loading is True and not is_host_only(cap) and cap_id not in unavailable
        )
        or 'none'
    )
    return LOAD_CAPABILITY_UNKNOWN_ID_MESSAGE_TEMPLATE.format(capability_id=capability_id, available_ids=available_ids)


async def resolve_loaded_capability_instructions(
    capability_id: str, toolset: AbstractToolset[AgentDepsT], ctx: RunContext[AgentDepsT]
) -> list[InstructionPart]:
    """Resolve the instruction parts a loaded capability delivers, each addressed beneath its block `capability:<id>`.

    That's the capability's own instructions, sourced through `_collect_instructions` as they would be if it
    were eager, followed by those of the toolsets it owns in `toolset`. A loaded capability is delivered as
    one block named after its registry id, which a capability without an `id` of its own also has, so every
    part is re-keyed beneath that block, keeping its `name`. The `load_capability` return and every later
    request resolve the same parts, so the block only changes when the instructions do.
    """
    return await resolve_capability_block_instructions(ctx.capabilities[capability_id], capability_id, toolset, ctx)


async def resolve_capability_block_instructions(
    capability: AbstractCapability[AgentDepsT],
    block_id: str,
    toolset: AbstractToolset[AgentDepsT],
    ctx: RunContext[AgentDepsT],
    *,
    own: bool = True,
) -> list[InstructionPart]:
    """Resolve everything `capability` tells the model as one block, each part addressed beneath `capability:<block_id>`.

    That's the capability's own instructions, sourced through `_collect_instructions`, followed by those of the
    toolsets it owns in `toolset`, keeping each part's `name`. A loaded capability's block and that of a capability
    below operator authority are both delivered through history this way.
    """
    # Without `own`, an overriding wrapper or container replaced the capability's own instructions: only its toolsets'.
    sourced = capability._collect_instructions() if own else []  # pyright: ignore[reportPrivateUsage]
    parts = await resolve_sourced_instructions(sourced, ctx)

    for ts in owned_toolsets(toolset, capability):
        # Attributed to the capability, as `CapabilityOwnedToolset.get_instructions` would: what the toolset enqueues
        # while resolving them is held to the capability's authority.
        parts.extend(await collect_toolset_instructions(ts.live, ctx._attributed_to(capability)))  # pyright: ignore[reportPrivateUsage]

    # What a gate tool of the capability's calls, below `'operator'`: its catalog, with the rest of a block that is
    # itself below `'operator'`. An operator block never carries it: the catalog is stated at its own authority.
    if capability._effective_authority != 'operator':  # pyright: ignore[reportPrivateUsage]
        from ._definition_gate import gate_catalogs

        for group, catalog, _ in await gate_catalogs(toolset, ctx):
            if group.owner is capability:
                parts.append(catalog)

    source = CapabilityInstructionSource(block_id)
    return [replace(part, id=InstructionId(source, name=part.name)) for part in parts]


@dataclass(frozen=True)
class _LoadWindow:
    """A capability hook a model request follows, where a load from code takes effect on that request.

    That's `before_run`, `before_model_request`, and `after_model_request` on a response the run makes another
    request after: see `capability_load_window`.
    """

    queue: list[PendingMessage] | None
    """The `RunContext.pending_messages` of the run the hook runs for: a run nested in the hook has its own."""
    response: ModelResponse | None
    """The response an `after_model_request` hook is handling, whose own `load_capability` calls decide a load."""
    continues_suspended: bool = False
    """Whether the request being prepared only continues a suspended response, or the response an `after_model_request`
    hook is handling is suspended, which an unload can't reach."""


_load_window: ContextVar[_LoadWindow | None] = ContextVar('_load_window', default=None)


@contextmanager
def capability_load_window(
    queue: list[PendingMessage] | None, *, response: ModelResponse | None = None, continues_suspended: bool = False
) -> Generator[None]:
    """Mark the hooks of the run with `queue` running inside as a place `ctx.load_capability()` works.

    `queue` is the run's `RunContext.pending_messages`, compared by identity, so a run nested in the hook follows its
    own rules; a realtime session's isn't a `PendingMessageQueue`, and loading there raises its own error. For
    `after_model_request`, the agent graph only opens the window when another request follows `response`.
    """
    token = _load_window.set(_LoadWindow(queue, response, continues_suspended))
    try:
        yield
    finally:
        _load_window.reset(token)


def load_capability(capability: str | AbstractCapability[AgentDepsT], ctx: RunContext[AgentDepsT]) -> bool:
    """Load a deferred capability from code; see [`RunContext.load_capability`][pydantic_ai.tools.RunContext.load_capability]."""
    window, in_tool_call, pending_messages, capability_id = _place_for_change(capability, ctx, 'load_capability')

    # An unload queued for it that nothing has delivered yet is undone: it stays loaded, and nothing is recorded.
    if pending_messages.cancel_capability_unload(capability_id):
        return True
    if capability_id in ctx.active_capability_ids or _model_loads(
        ctx, window, capability_id, in_tool_call=in_tool_call
    ):
        return False
    if ctx.capabilities[capability_id].defer_loading is not True:
        # Inactive without being deferred itself, so it sits inside a deferred capability that isn't loaded yet.
        raise UserError(_part_of_unloaded_group_message(capability_id, _unloaded_groups(ctx, capability_id)))

    # Recorded without a `load_capability` call, which the request may have no tool for: a
    # `CapabilityLoadDeltaPart` naming the capability. Its toolsets aren't listed until it's active, so the run
    # adds the `ToolAvailabilityDeltaPart` revealing its tools where the load is applied, as a model's load leaves
    # one after its return. The request it's recorded on then states the capability's instructions, as after a
    # model's load.
    records: list[CapabilityLoadRecord] = [
        CapabilityLoadDeltaPart(loaded=[capability_id], tool_call_id=ctx.tool_call_id)
    ]
    # Delivered with the request being prepared (from `before_model_request`) or the next one; if a tool call's step
    # ends the run instead (a tool call needs approval or is deferred, or output is produced), the load is dropped
    # rather than forcing a request. `False` if an earlier or parallel call already queued it.
    return pending_messages.append_capability_load(capability_id, records)


def unload_capability(
    capability: str | AbstractCapability[AgentDepsT], ctx: RunContext[AgentDepsT], *, reloadable: bool = True
) -> bool:
    """Unload a deferred capability from code; see [`RunContext.unload_capability`][pydantic_ai.tools.RunContext.unload_capability]."""
    window, in_tool_call, pending_messages, capability_id = _place_for_change(capability, ctx, 'unload_capability')
    if window is not None and window.continues_suspended:
        # The continuation completes a response the provider already has, and the tool calls it comes back with are
        # dispatched without the queue being drained, so the unload would silently not apply to them.
        raise UserError(
            "`ctx.unload_capability()` can't unload a capability while continuing a suspended response; "
            'unload it from the next step.'
        )
    if ctx.capabilities[capability_id].defer_loading is not True:
        raise UserError(_not_deferred_message(ctx.capabilities, capability_id, 'unload'))
    if capability_id not in ctx.loaded_capability_ids and _model_loads(
        ctx, window, capability_id, in_tool_call=in_tool_call
    ):
        # Only loaded once the model's call succeeds, at the end of the step. One for a capability already loaded is a
        # no-op that mustn't veto the unload.
        return False
    # Delivered with the request being prepared or the next one, like a load. A load of the capability that's still
    # queued is cancelled instead. One only application code can load is never reloadable by the model, so the
    # model isn't told it can load it again, and a client's load can't undo the unload either.
    return pending_messages.append_capability_unload(
        capability_id,
        loaded=capability_id in ctx.loaded_capability_ids,
        reloadable=reloadable and not is_host_only(ctx.capabilities[capability_id]),
        # As the model was last given them: the capability's `prepare_tools`, which stops running with the unload,
        # had its say over the step's tools. In the order they were offered in, which the record's hash covers.
        tool_defs=[tool_def for tool_def in ctx.tools.values() if tool_def.capability_id == capability_id],
    )


def host_load_capability(
    capability: str | AbstractCapability[Any],
    capabilities: Mapping[str, AbstractCapability[Any]],
    queue: PendingMessageQueue,
) -> bool:
    """Load a deferred capability from application code; see [`AgentRun.load_capability`][pydantic_ai.run.AgentRun.load_capability].

    Queued like a load from `ctx.load_capability()`, as a `CapabilityLoadDeltaPart` naming the capability, and marked
    as the application's, so the run also applies it before the calls of the response it's handling.
    """
    capability_id = _host_changeable_capability_id(capability, capabilities, 'load')
    return queue.append_capability_load(capability_id, [CapabilityLoadDeltaPart(loaded=[capability_id])], host=True)


def host_unload_capability(
    capability: str | AbstractCapability[Any],
    capabilities: Mapping[str, AbstractCapability[Any]],
    queue: PendingMessageQueue,
    *,
    reloadable: bool,
) -> bool:
    """Unload a deferred capability from application code; see [`AgentRun.unload_capability`][pydantic_ai.run.AgentRun.unload_capability].

    Queued without the tool definitions the model was last given, which the run resolves where it records the unload,
    as for an unload from `before_run`. One only application code can load is never reloadable by the model.
    """
    capability_id = _host_changeable_capability_id(capability, capabilities, 'unload')
    return queue.append_capability_unload(
        capability_id,
        loaded=None,
        reloadable=reloadable and not is_host_only(capabilities[capability_id]),
        host=True,
    )


def _host_changeable_capability_id(
    capability: str | AbstractCapability[Any],
    capabilities: Mapping[str, AbstractCapability[Any]],
    verb: Literal['load', 'unload'],
) -> str:
    """The id of the deferred `capability` the application loads or unloads, or a `UserError` if it can't."""
    capability_id = _registered_capability_id(capability, capabilities)
    if capabilities[capability_id].defer_loading is not True:
        raise UserError(_not_deferred_message(capabilities, capability_id, verb))
    return capability_id


_ChangeMethod = Literal['load_capability', 'unload_capability']
"""The `RunContext` method that changes which capabilities are loaded."""

_CHANGE_VERBS: dict[_ChangeMethod, str] = {'load_capability': 'Load', 'unload_capability': 'Unload'}


def _place_for_change(
    capability: str | AbstractCapability[AgentDepsT], ctx: RunContext[AgentDepsT], method: _ChangeMethod
) -> tuple[_LoadWindow | None, bool, PendingMessageQueue, str]:
    """Where `ctx.<method>()` records its change: the hook window it's in, whether a tool call, the queue, the id.

    Only where a model request follows that the change can ride along with: from `before_run`, ahead of the
    first request; from `before_model_request`, on the request being prepared; from `after_model_request` on a
    response whose tool calls the run executes, or while a tool call is handled, on the next request. After a
    final model response, it would have to force an extra model turn.
    """
    window = _load_window.get()
    if window is not None and window.queue is not ctx.pending_messages:
        window = None
    in_tool_call = window is None and ctx.tool_call_id is not None
    pending_messages = _queue_for_load(ctx, window, in_tool_call=in_tool_call, method=method)
    return window, in_tool_call, pending_messages, _registered_capability_id(capability, ctx.capabilities)


def _model_loads(
    ctx: RunContext[AgentDepsT], window: _LoadWindow | None, capability_id: str, *, in_tool_call: bool
) -> bool:
    """Whether the model's own `load_capability` calls in the response being handled load `capability_id`.

    The one being executed during a tool call, or the one `after_model_request` is handling. Before a request, the
    last response's calls have already run. Never for a capability only application code can load, whose
    `load_capability` call is answered as an unknown id.
    """
    if is_host_only(ctx.capabilities[capability_id]):
        return False
    if in_tool_call:
        return bool(_executing_load_calls(ctx, capability_id))
    assert window is not None
    return window.response is not None and bool(_load_calls_in(window.response, capability_id))


def _queue_for_load(
    ctx: RunContext[AgentDepsT], window: _LoadWindow | None, *, in_tool_call: bool, method: _ChangeMethod
) -> PendingMessageQueue:
    """The run's queue a change from here is recorded on, or a `UserError` where `ctx.<method>()` can't change one."""
    if window is None and not in_tool_call:
        raise UserError(
            f'`ctx.{method}()` can only be called where a model request follows: from a `before_run` or '
            '`before_model_request` hook, from `after_model_request` on a response with tool calls the run executes, '
            'from a tool function, or from a tool hook such as `after_tool_execute`.'
        )
    tool_manager = ctx.tool_manager
    pending_messages = ctx.pending_messages
    # Durable engines swap the run's queue for a guard inside an activity, step, or task. Checked
    # first: a Temporal activity's context raises on most other fields, including `ctx.realtime`'s.
    if (in_tool_call and tool_manager is None) or not isinstance(pending_messages, PendingMessageQueue):
        raise UserError(
            f'`ctx.{method}()` is not supported inside a durable execution activity, step, or task, '
            'whose recorded result is replayed without re-running your code. '
            f'{_CHANGE_VERBS[method]} the capability from a tool hook such as `after_tool_execute` instead.'
        )
    if ctx.realtime:
        raise UserError(f'`ctx.{method}()` is not supported in a realtime session.')
    if in_tool_call:
        assert tool_manager is not None
        tool_def = tool_manager.get_tool_def(ctx.tool_name) if ctx.tool_name is not None else None
        if tool_def is not None and tool_def.kind == 'output':
            raise UserError(f'`ctx.{method}()` cannot be called from an output tool, which ends the run.')
    return pending_messages


def _registered_capability_id(
    capability: str | AbstractCapability[Any], capabilities: Mapping[str, AbstractCapability[Any]]
) -> str:
    """The id `capability` is registered under in this run's `capabilities`, or a `UserError` if it isn't registered."""
    if isinstance(capability, str):
        capability_id = capability
    elif capability.id is not None and capability.id in capabilities:
        # By `id` rather than identity, so a per-run copy made by `for_run` still resolves.
        capability_id = capability.id
    else:
        # A capability without an explicit `id` is registered under a derived one.
        capability_id = next((key for key, cap in capabilities.items() if cap is capability), None)
        if capability_id is None:
            raise UserError(
                f'Capability {type(capability).__name__}(id={capability.id!r}) is not registered in this run.'
            )
    if capability_id not in capabilities:
        raise UserError(f'No capability with id {capability_id!r} is registered in this run.')
    return capability_id


def _unloaded_groups(ctx: RunContext[Any], capability_id: str) -> list[str]:
    """The unloaded deferred capabilities the inactive, non-deferred `capability_id` loads with."""
    groups = deferred_groups_holding(ctx.capabilities, ctx.capabilities[capability_id])
    return [group_id for group_id in groups if group_id not in ctx.loaded_capability_ids]


def _part_of_unloaded_group_message(capability_id: str, groups: list[str]) -> str:
    """Say which unloaded deferred capabilities, `groups`, the inactive, non-deferred `capability_id` loads with."""
    names = ' or '.join(repr(group_id) for group_id in groups)
    return (
        f'Capability {capability_id!r} is part of deferred capability {names} and loads with it. Load {names} instead.'
    )


def _not_deferred_message(
    capabilities: Mapping[str, AbstractCapability[Any]], capability_id: str, verb: Literal['load', 'unload']
) -> str:
    """Say why `capability_id` can't be loaded or unloaded: it isn't deferred, or it's part of a deferred group."""
    groups = deferred_groups_holding(capabilities, capabilities[capability_id])
    if groups:
        names = ' or '.join(repr(group_id) for group_id in groups)
        return (
            f'Capability {capability_id!r} is part of deferred capability {names} and {verb}s with it. '
            f'{verb.capitalize()} {names} instead.'
        )
    return f"Capability {capability_id!r} is not deferred, so it is always active and can't be {verb}ed."


def _is_duplicate_load_in_response(ctx: RunContext[Any], capability_id: str) -> bool:
    """Whether an earlier call in the response being executed already loads `capability_id`.

    A load only counts as loaded once its return reaches history at the end of the step, so sibling
    calls for the same id in one response can't see each other through `active_capability_ids`.
    Ownership is instead derived from the response itself — the last one in history, whose calls are
    the ones executing — in model call order, like `_prune_duplicate_tool_reveals` gives the first
    call to name a tool its reveal, so which call delivers the instructions doesn't depend on task
    scheduling.
    """
    owner_tool_call_id = next(
        (part.tool_call_id for part in _executing_load_calls(ctx, capability_id)), ctx.tool_call_id
    )
    return owner_tool_call_id != ctx.tool_call_id


def _executing_load_calls(ctx: RunContext[Any], capability_id: str) -> list[LoadCapabilityCallPart]:
    """The `load_capability` calls for `capability_id` in the response being executed, the last one in history."""
    response = next((message for message in reversed(ctx.messages) if isinstance(message, ModelResponse)), None)
    return _load_calls_in(response, capability_id) if response is not None else []


def _load_calls_in(response: ModelResponse, capability_id: str) -> list[LoadCapabilityCallPart]:
    """The `load_capability` calls for `capability_id` in `response`."""
    return [
        part
        for part in response.parts
        if isinstance(part, LoadCapabilityCallPart) and part.capability_id == capability_id
    ]


def capability_tool_names(tool_defs: Mapping[str, ToolDefinition], capability_id: str) -> list[str]:
    """The tools a load of `capability_id` reveals, the same for a model's load and a load from code."""
    return sorted(name for name, tool_def in tool_defs.items() if tool_def.capability_id == capability_id)


def revealed_tool_names(
    tool_defs: Mapping[str, ToolDefinition], capability_id: str, ctx: RunContext[AgentDepsT]
) -> list[str]:
    """The tools a load of `capability_id` reveals, listed under the gate, as the model sees them.

    A tool whose definition is below `'operator'` is revealed as its gate tool, once.
    """
    from ._definition_gate import visible_tool_names

    names = capability_tool_names(tool_defs, capability_id)
    return visible_tool_names([tool_defs[name] for name in names], ctx)

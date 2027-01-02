from __future__ import annotations

import copy
import functools
import hashlib
import inspect
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager, nullcontext
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Generic,
    Literal,
    Protocol,
    Self,
    TypeAlias,
    assert_never,
    cast,
    get_args,
)

import anyio
from pydantic import Discriminator, Field, Tag, ValidationError
from pydantic_core import PydanticCustomError, PydanticSerializationError, to_jsonable_python

from pydantic_ai import AbstractToolset, FunctionToolset, ToolsetTool, WrapperToolset
from pydantic_ai._agent_graph import build_validation_context
from pydantic_ai._cancel import RunCancellation
from pydantic_ai._capability_state import CapabilityState, CapabilityStateValues, StateCopies, StateT
from pydantic_ai._compaction_requests import (
    CompactionRequests,
    RequestedCompaction,
    _StoredRequest,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai._enqueue import (
    EnqueueGuard,
    RecordedSideEffects,
    UnitSideEffects,
    _DeferredRequest,  # pyright: ignore[reportPrivateUsage]
    recorded_unit_side_effects,
    recording_unit_side_effects,
    unit_state_copies,
)
from pydantic_ai._run_context import ToolNamePath, guarding_tool_call, with_tool_name_path, without_tool_name_path
from pydantic_ai._utils import is_str_dict
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    ModelRetry,
    RunCancelled,
    RunTimedOut,
    ToolFailed,
    UserError,
)
from pydantic_ai.messages import (
    _USER_CONTENT_TYPES,  # pyright: ignore[reportPrivateUsage]
    InstructionPart,
    ToolReturn,
    ToolReturnContent,
    UserContent,
    _RecordsContentFiles,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.tools import (
    AgentDepsT,
    RunContext,
    ToolDefinition,
    ToolDefinitionKind,
    _without_toolset_sequential_defer_loading,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai.toolsets.external import TOOL_SCHEMA_VALIDATOR
from pydantic_ai.toolsets.function import FunctionToolsetTool
from pydantic_ai.usage import RunUsage

from ._codec import JSON_CODEC
from ._engine_support import revalidate_function_args
from ._operation import ToolsetCallToolParams

if TYPE_CHECKING:
    from pydantic_ai.agent.abstract import AbstractAgent
    from pydantic_ai.capabilities.abstract import AbstractCapability
    from pydantic_ai.mcp import MCPToolset

    from ._spec import DurabilityEngineSpec

DurableConfig: TypeAlias = Mapping[str, Any]
ToolConfig: TypeAlias = DurableConfig | Literal[False]
Lifecycle: TypeAlias = Literal['enter-outside-durable', 'enter-always', 'enter-never', 'enter-in-durable-unit']
Instructions: TypeAlias = str | InstructionPart | Sequence[str | InstructionPart] | None


class CallToolOperation(Protocol):
    async def __call__(
        self,
        name: str,
        tool_args: dict[str, Any],
        *,
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
        config: DurableConfig,
    ) -> Any: ...


"""Runs one tool call inside the engine's durable unit (activity/step/task)."""
ResolveToolConfig: TypeAlias = Callable[[ToolsetTool[Any] | None, str], ToolConfig]
"""Resolve a tool's per-tool durable config: a config mapping to merge, or `False` to run the tool inline.

Engines that restrict inline execution enforce it here, where the engine's own error
wording is available (e.g. Temporal requires async tools and forbids inline MCP tools).
"""
ValidationContextResolver: TypeAlias = Callable[[RunContext[Any]], Any]


def _serializable_validation_input(value: Any) -> Any:
    try:
        return to_jsonable_python(value)
    except PydanticSerializationError:
        try:
            representation = repr(value)
        except Exception:
            representation = '<repr failed>'
        return {'type': f'{type(value).__module__}.{type(value).__qualname__}', 'repr': representation}


def unit_validation_context(ctx: RunContext[Any]) -> Any:
    """The validation context to validate tool arguments with inside a durable unit.

    A context rebuilt without an agent (a toolset used on its own, outside an agent) has no
    `validation_context` setting to rebuild from, so its arguments validate without one.
    """
    if ctx.agent is None and 'validation_context' not in ctx.__dict__:
        return None
    return ctx.validation_context


def validation_context_from_agent(agent: AbstractAgent[Any, Any] | None) -> ValidationContextResolver:
    """Rebuild a run's validation context inside a serialized durable unit."""

    def resolve(ctx: RunContext[Any]) -> Any:
        spec = agent._get_validation_context() if agent is not None else None  # pyright: ignore[reportPrivateUsage]
        return build_validation_context(spec, ctx)

    return resolve


@dataclass(kw_only=True)
class DynamicToolInfo:
    """Serializable tool information returned from dynamic tool discovery."""

    tool_def: ToolDefinition
    max_retries: int
    has_args_validator: bool = False
    """Whether the tool's validator needs its own unit; false decodes older recorded payloads."""


@dataclass(kw_only=True)
class DiscoveredDynamicTool(ToolsetTool[AgentDepsT]):
    """A dynamic toolset's tool as the run discovered it, carrying a fingerprint of the dynamic toolset's own definition.

    The fingerprint rides on the tool rather than in state the run keeps by name, because the wrappers between the
    run and the durable toolset (`prepare_tools`, prefixes, combined toolsets) hand it down with `replace()`, which
    keeps it, while the definition they hand down may be one they changed.
    """

    discovered_fingerprint: str
    """The `tool_def_fingerprint` of the discovered definition."""


def discovered_fingerprint_of(tool: ToolsetTool[Any]) -> str | None:
    """The fingerprint of the definition a dynamic toolset returned for `tool` at discovery, if the run kept one."""
    return tool.discovered_fingerprint if isinstance(tool, DiscoveredDynamicTool) else None


@dataclass(kw_only=True)
class DynamicToolsResult:
    """Serializable result of the dynamic toolset's tool discovery operation.

    Instructions are collected in the same durable unit (and thus against the same resolution and entry of
    the inner toolset) as the tools. For an MCP-backed dynamic toolset this keeps discovery to a single
    entry of the server rather than one for tools and another for instructions; the second entry would add
    a redundant `initialize` round-trip whose `notifications/initialized` races teardown.
    """

    tools: dict[str, DynamicToolInfo]
    instructions: Instructions


class RunHeldToolset(Generic[AgentDepsT]):
    """A toolset held entered for one durable run, entered lazily inside a durable unit.

    Each durable unit used to enter (and, for a dynamic toolset, build) its own toolset and tear it
    down again, so anything the toolset cached — such as
    [`MCPToolset.cache_tools`][pydantic_ai.mcp.MCPToolset.cache_tools] — was discarded before the
    next unit could use it, and an MCP server saw a fresh session per unit. The run holds one
    instead: the first durable unit that needs it enters it, where the engine's own retry policy
    covers a failed connection, and the run exits it at the end. That is the lifecycle a non-durable
    run gives a toolset.

    A toolset attached to the agent is the same object in the container and in the unit, so the run
    holds that toolset itself. A [`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset] built with
    `per_run_step=False` is resolved once by the run, which then holds what it resolved: resolving is
    not connecting — an `MCPToolset` opens nothing until it is entered — but the factory, and the
    `for_run` of the toolset it returns, are arbitrary user code that runs in the durable container
    rather than in a unit, so I/O inside them is not checkpointed and re-runs when the container
    replays. Like the capability factories that have always run there, they have to be deterministic
    given the run's dependencies and leave their I/O to the units — which is what the engine docs
    tell users.

    Only used where the durable unit runs in the same process as the container. Engines that
    serialize the run context across the boundary never see one and each unit enters its own, as
    they always have. A dynamic toolset is held only when its operations use the default
    [`ParameterTransports`][pydantic_ai.durable_exec.ParameterTransports] transports, which hand each
    unit the run's own context.
    """

    def __init__(self, id: str, toolset: AbstractToolset[AgentDepsT]):
        self.id = id
        """The toolset `id` a durable unit looks it up by."""
        self.toolset = toolset
        self._entered = False
        self._step: tuple[int, AbstractToolset[AgentDepsT]] | None = None

    @functools.cached_property
    def _lock(self) -> anyio.Lock:
        # Created on first use so it binds to the running event loop, and so parallel tool-call
        # units in one run step can't both enter the toolset.
        return anyio.Lock()

    async def entered(self) -> AbstractToolset[AgentDepsT]:
        """Return the toolset the run holds, entering it the first time a unit needs it."""
        async with self._lock:
            if not self._entered:
                await self.toolset.__aenter__()
                # Only mark it entered once `__aenter__` succeeded, so a failed connection is
                # retried by the next unit rather than leaving a toolset nothing will exit.
                self._entered = True
            return self.toolset

    async def stepped(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        """Return the toolset the run holds, entered and prepared for `ctx`'s run step.

        The first unit of a step prepares it, from what the previous step prepared, and the step's other
        units reuse that: a non-durable run prepares its toolsets once per step, and parallel tool-call
        units must not prepare one shared toolset over each other's preparation.
        """
        toolset = await self.entered()
        async with self._lock:
            if self._step is None or self._step[0] != ctx.run_step:
                previous = toolset if self._step is None else self._step[1]
                self._step = (ctx.run_step, await previous.for_run_step(ctx))
            return self._step[1]

    async def aclose(self, *args: Any) -> None:
        """Exit the toolset at the end of the run, if any unit entered it.

        Takes the run's own `__aexit__` arguments: the units that used the toolset each returned
        long ago, so how the run ended is the only thing that can tell a toolset whether to roll
        back or commit what it did.
        """
        async with self._lock:
            if self._entered:
                self._entered = False
                self._step = None
                await self.toolset.__aexit__(*args)


def _run_held_toolset(
    toolset: AbstractToolset[AgentDepsT], ctx: RunContext[AgentDepsT]
) -> RunHeldToolset[AgentDepsT] | None:
    """The toolset this run holds for this one, if it's reachable from this durable unit.

    The run context holds them without their dependencies type, which is the run's own.
    """
    held = ctx._run_held_toolsets  # pyright: ignore[reportPrivateUsage]
    if held is None or toolset.id is None:
        return None
    return cast('RunHeldToolset[AgentDepsT] | None', held.get(toolset.id))


@asynccontextmanager
async def toolset_for_unit(
    toolset: AbstractToolset[AgentDepsT], ctx: RunContext[AgentDepsT]
) -> AsyncGenerator[AbstractToolset[AgentDepsT]]:
    """Yield the toolset to run one durable unit against.

    Reuses the toolset the run holds entered when the unit can reach it, and otherwise resolves and
    enters one for this unit alone — the only option when the unit may run in another process, and
    what every unit did before run-held toolsets existed.
    """
    if (held := _run_held_toolset(toolset, ctx)) is not None:
        yield await held.entered()
        return
    run_toolset = await toolset.for_run(ctx)
    async with run_toolset:
        yield run_toolset


@asynccontextmanager
async def stepped_toolset_for_unit(
    toolset: AbstractToolset[AgentDepsT], ctx: RunContext[AgentDepsT]
) -> AsyncGenerator[AbstractToolset[AgentDepsT]]:
    """Yield the toolset to run one durable unit against, prepared for the unit's run step."""
    if (held := _run_held_toolset(toolset, ctx)) is not None:
        yield await held.stepped(ctx)
        return
    async with toolset_for_unit(toolset, ctx) as run_toolset:
        yield await run_toolset.for_run_step(ctx)


async def get_dynamic_tools(toolset: AbstractToolset[AgentDepsT], ctx: RunContext[AgentDepsT]) -> DynamicToolsResult:
    """Resolve a dynamic toolset and collect its tools and instructions in a single entry.

    Falls back to resolving the toolset for this unit alone when the run's own resolved toolset
    isn't reachable, so replay/recovery in a fresh process stays deterministic.
    """
    async with stepped_toolset_for_unit(toolset, ctx) as run_toolset:
        tools = await run_toolset.get_tools(ctx)
        instructions = await run_toolset.get_instructions(without_tool_name_path(ctx))
        return DynamicToolsResult(
            tools={
                name: DynamicToolInfo(
                    tool_def=tool.tool_def,
                    max_retries=tool.max_retries,
                    has_args_validator=tool.args_validator_func is not None,
                )
                for name, tool in tools.items()
            },
            instructions=instructions,
        )


async def _dynamic_tool(
    toolset: AbstractToolset[AgentDepsT],
    run_toolset: AbstractToolset[AgentDepsT],
    name: str,
    tool_def: ToolDefinition | None,
    ctx: RunContext[AgentDepsT],
    discovered_fingerprint: str | None,
) -> ToolsetTool[AgentDepsT]:
    """The tool to call, rebuilt from the definition the discovery unit recorded when there is one.

    A toolset that can build the tool from its definition alone answers without listing its tools;
    the default implementation lists them, as this always did.
    """
    try:
        if tool_def is None:
            tool = (await run_toolset.get_tools(ctx))[name]
        else:
            tool = await run_toolset.get_tool_for_tool_def(tool_def, ctx)
    except KeyError as e:  # pragma: no cover
        raise UserError(
            f'Tool {name!r} not found in dynamic toolset {toolset.id!r}. '
            'The dynamic toolset function may have returned a different toolset than expected.'
        ) from e
    if discovered_fingerprint is not None and tool.tool_def != tool_def:
        # A toolset that builds the tool from the dispatched definition itself, like `MCPToolset`, rebuilt nothing.
        _check_rebuilt_tool_def(toolset, tool.tool_def, discovered_fingerprint)
    if tool_def is None:
        return tool
    tool = replace(tool, tool_def=tool_def)
    if isinstance(tool, FunctionToolsetTool):
        tool = replace(tool, timeout=tool_def.timeout)
    return tool


def tool_def_fingerprint(tool_def: ToolDefinition) -> str:
    """A fingerprint of what a run decides a tool call on: whether it needs approval or is deferred, and its arguments.

    `capability_id` is left out on purpose: wrappers outside the dynamic toolset stamp it, so it isn't part of what the
    factory decides, and the raw definitions compared on both sides don't carry it.
    """
    return _fingerprint(tool_def.kind, tool_def.parameters_json_schema)


def _fingerprint(kind: ToolDefinitionKind, parameters_json_schema: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        to_jsonable_python({'kind': kind, 'parameters_json_schema': parameters_json_schema}),
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _check_rebuilt_tool_def(
    toolset: AbstractToolset[Any], rebuilt: ToolDefinition, discovered_fingerprint: str
) -> None:
    """Refuse a tool the unit rebuilt differently from the one the dynamic toolset returned at discovery.

    The factory reruns in the unit with the call's context, so it can return a different same-named tool than it did
    at discovery: one that needs approval the run never asked for, or that takes other arguments. Both sides are the
    dynamic toolset's own definitions, before any wrapper outside it (such as a `prepare_tools`) changed the one the
    run dispatched, so a wrapper's change never refuses a call.
    """
    if tool_def_fingerprint(rebuilt) == discovered_fingerprint:
        return
    # Only a hash of the discovered definition crosses the boundary, but its `kind` is one of a few values: if one of
    # them matches with the rebuilt schema, only the `kind` changed.
    discovered_kind = next(
        (
            kind
            for kind in get_args(ToolDefinitionKind)
            if _fingerprint(kind, rebuilt.parameters_json_schema) == discovered_fingerprint
        ),
        None,
    )
    difference = (
        '`parameters_json_schema` differs'
        if discovered_kind is None
        else f'`kind` is {rebuilt.kind!r} rather than {discovered_kind!r}'
    )
    raise UserError(
        f'Tool {rebuilt.name!r} in dynamic toolset {toolset.id!r} was rebuilt inside the durable unit differently '
        f'from the definition it was discovered with: {difference}. The dynamic toolset function returned a different '
        'tool for the call than at discovery, so the call was refused rather than run under a definition it does not '
        'match. Make the function return the same tool for a given name regardless of call-time context such as '
        '`ctx.usage`, which differs between discovery and the call.'
    )


async def call_dynamic_tool(
    toolset: AbstractToolset[AgentDepsT],
    name: str,
    tool_args: dict[str, Any],
    ctx: RunContext[AgentDepsT],
    *,
    tool_def: ToolDefinition | None = None,
    discovered_fingerprint: str | None = None,
) -> Any:
    """Resolve a dynamic toolset, re-validate the tool args, and call the tool.

    The args were only parsed (not validated) on the workflow/flow side, where the real tool
    isn't available; validation happens here against the resolved tool's own validator.
    """
    async with stepped_toolset_for_unit(toolset, ctx) as run_toolset:
        tool = await _dynamic_tool(toolset, run_toolset, name, tool_def, ctx, discovered_fingerprint)
        tool_ctx = without_tool_name_path(ctx)
        args = tool.args_validator.validate_python(tool_args, context=unit_validation_context(tool_ctx))
        return await run_toolset.call_tool(name, args, tool_ctx, tool)


async def validate_dynamic_tool_args(
    toolset: AbstractToolset[AgentDepsT],
    name: str,
    tool_args: dict[str, Any],
    ctx: RunContext[AgentDepsT],
    *,
    tool_def: ToolDefinition | None = None,
    discovered_fingerprint: str | None = None,
) -> None:
    """Resolve a dynamic toolset and validate arguments against its real tool."""
    async with stepped_toolset_for_unit(toolset, ctx) as run_toolset:
        tool = await _dynamic_tool(toolset, run_toolset, name, tool_def, ctx, discovered_fingerprint)
        await validate_tool_args(tool, tool_args, without_tool_name_path(ctx))


async def validate_tool_args(
    tool: ToolsetTool[AgentDepsT],
    tool_args: dict[str, Any],
    ctx: RunContext[AgentDepsT],
) -> None:
    """Schema-validate arguments and run the tool's validator inside a durable unit."""
    args = tool.args_validator.validate_python(tool_args, context=unit_validation_context(ctx))
    await run_args_validator(tool, args, ctx)


async def run_args_validator(tool: ToolsetTool[AgentDepsT], args: dict[str, Any], ctx: RunContext[AgentDepsT]) -> None:
    """Run a tool's validator on already schema-validated arguments."""
    args_validator_func = tool.args_validator_func
    if args_validator_func is None:
        raise UserError(
            f'Tool {tool.tool_def.name!r} has no `args_validator`. '
            'The dynamic toolset function may have returned a different toolset than expected.'
        )
    result = args_validator_func(ctx, **args)
    if inspect.isawaitable(result):
        await result


@dataclass(kw_only=True)
class _CarriesUsage:
    # Set only by a tool call's child workflow, and left out of the payload otherwise, so other results record as
    # they did before it existed.
    usage_delta: Annotated[RunUsage | None, Field(exclude_if=lambda usage: usage is None)] = field(
        default=None, compare=False
    )


@dataclass(kw_only=True)
class _CarriesSideEffects(_CarriesUsage):
    side_effects: RecordedSideEffects = field(default=None, compare=False)


@dataclass
class _ApprovalRequired(_CarriesSideEffects):
    metadata: dict[str, Any] | None = None
    _: KW_ONLY
    kind: Literal['approval_required'] = 'approval_required'


@dataclass
class _CallDeferred(_CarriesSideEffects):
    metadata: dict[str, Any] | None = None
    _: KW_ONLY
    # Left out of the payload unless it is a question, so plain deferrals journal as they did before it existed.
    call_kind: Annotated[Literal['external', 'question'], Field(exclude_if=lambda kind: kind == 'external')] = (
        'external'
    )
    kind: Literal['call_deferred'] = 'call_deferred'


@dataclass
class _ModelRetry(_CarriesSideEffects):
    message: str
    _: KW_ONLY
    kind: Literal['model_retry'] = 'model_retry'


@dataclass
class _ValidationErrorDetail:
    type: str
    _: KW_ONLY
    loc: list[str | int]
    msg: str
    input: Any


@dataclass
class _ValidationError(_CarriesSideEffects):
    title: str
    _: KW_ONLY
    errors: list[_ValidationErrorDetail]
    kind: Literal['validation_error'] = 'validation_error'


@dataclass
class _ToolFailed(_CarriesSideEffects):
    message: str
    _: KW_ONLY
    kind: Literal['tool_failed'] = 'tool_failed'


@dataclass
class _RunCancelled(_CarriesSideEffects):
    # A sub-agent run awaited inside the tool cancelled itself; `_ToolCallProcessor._call_tool`
    # turns the re-raised exception into a failed tool return, as it does in-process.
    message: str
    _: KW_ONLY
    timed_out: bool = False
    kind: Literal['run_cancelled'] = 'run_cancelled'


def _result_discriminator(value: Any) -> str:
    if isinstance(value, ToolReturn) or (is_str_dict(value) and value.get('kind') == 'tool-return'):
        return 'tool-return'
    return 'content'


_ToolReturnResult = Annotated[
    Annotated[ToolReturn, Tag('tool-return')] | Annotated[ToolReturnContent, Tag('content')],
    Discriminator(_result_discriminator),
]


@dataclass
class _ToolReturn(_RecordsContentFiles, _CarriesSideEffects):
    """Legacy wire shape retained for decoding in-flight durable executions."""

    _content_field: ClassVar[str] = 'result'

    result: _ToolReturnResult
    _: KW_ONLY
    kind: Literal['tool_return'] = 'tool_return'


@dataclass
class _ToolContentResult(_RecordsContentFiles, _CarriesSideEffects):
    # Emitted only when a user dict's `kind` collides with `'tool-return'`. Workers predating this
    # variant cannot decode it, but those payloads already failed to round-trip there; ordinary
    # results deliberately retain the legacy `tool_return` shape for rolling upgrades.
    _content_field: ClassVar[str] = 'result'

    result: ToolReturnContent
    _: KW_ONLY
    kind: Literal['tool_content_result'] = 'tool_content_result'


@dataclass
class _RawContentItem:
    """A `ToolReturn.content` item that isn't `UserContent`, kept as the tool returned it."""

    value: Any
    _: KW_ONLY
    kind: Literal['raw_content_item'] = 'raw_content_item'


def _content_item_discriminator(value: Any) -> str:
    if isinstance(value, _RawContentItem) or (is_str_dict(value) and value.get('kind') == 'raw_content_item'):
        return 'raw'
    return 'content'


_ContentItem = Annotated[
    Annotated[UserContent, Tag('content')] | Annotated[_RawContentItem, Tag('raw')],
    Discriminator(_content_item_discriminator),
]


@dataclass
class _ToolReturnWithRawContentResult(_RecordsContentFiles):
    """The fields of a `ToolReturn` whose `content` holds items that aren't `UserContent`."""

    # As on `ToolReturn`: only files in `return_value` may rebuild a file-shaped mapping there, not ones in
    # `content` or `metadata`.
    _content_field: ClassVar[str] = 'return_value'

    return_value: ToolReturnContent
    _: KW_ONLY
    content: list[_ContentItem]
    metadata: Any = None
    tools: list[str] | None = None
    _private_tools: Annotated[list[str], Field(exclude_if=lambda private: not private)] = field(
        default_factory=lambda: [], repr=False
    )


@dataclass
class _ToolReturnWithRawContent(_RecordsContentFiles, _CarriesSideEffects):
    # Emitted only for a `ToolReturn` whose `content` holds an item that isn't `UserContent`. Loading
    # `ToolReturn.content` validates each item as `UserContent`, which would turn a dict shaped like a file
    # part into that part; this keeps such items as the tool returned them, so the run sees the same
    # `content` as a plain run: rejected, unless a tool-execution hook repairs it. Workers predating this
    # variant can't decode it, so they can't replay or resume a run that recorded it; every other result
    # keeps its existing shape.
    _content_field: ClassVar[str] = 'result'

    result: _ToolReturnWithRawContentResult
    _: KW_ONLY
    kind: Literal['tool_return_with_raw_content'] = 'tool_return_with_raw_content'


def _record_tool_return(result: ToolReturn[Any]) -> _ToolReturn | _ToolReturnWithRawContent:
    content = result.content
    if (
        isinstance(content, str)
        or not isinstance(content, Sequence)
        or all(isinstance(item, _USER_CONTENT_TYPES) for item in content)
    ):
        return _ToolReturn(result=result)
    return _ToolReturnWithRawContent(
        result=_ToolReturnWithRawContentResult(
            return_value=result.return_value,
            content=[item if isinstance(item, _USER_CONTENT_TYPES) else _RawContentItem(item) for item in content],
            metadata=result.metadata,
            tools=result.tools,
            _private_tools=result._private_tools,  # pyright: ignore[reportPrivateUsage]
        )
    )


def _tool_return_with_raw_content(result: _ToolReturnWithRawContentResult) -> ToolReturn[Any]:
    return ToolReturn(
        result.return_value,
        content=[item.value if isinstance(item, _RawContentItem) else item for item in result.content],
        metadata=result.metadata,
        tools=result.tools,
        _private_tools=result._private_tools,  # pyright: ignore[reportPrivateUsage]
    )


CallToolResult = Annotated[
    _ApprovalRequired
    | _CallDeferred
    | _ModelRetry
    | _ValidationError
    | _ToolReturn
    | _ToolContentResult
    | _ToolReturnWithRawContent
    | _ToolFailed
    | _RunCancelled,
    Discriminator('kind'),
]
"""The recorded result of a tool call operation, with control-flow signals (`ApprovalRequired`,
`CallDeferred`, `ModelRetry`, `ToolFailed`, validation errors) carried as data.

Pass it to your codec as the result type. Don't construct or match on its variants, which are
private. Payloads journaled by earlier versions stay loadable.
"""


async def wrap_tool_call_result(coro: Awaitable[Any]) -> CallToolResult:
    # Records exactly the exceptions in `TOOL_CALL_OUTCOMES`, whose capability state changes a tool call outside
    # durable execution writes back too.
    try:
        result = await coro
        if isinstance(result, ToolReturn):
            return _record_tool_return(cast(ToolReturn[Any], result))
        if is_str_dict(result) and result.get('kind') == 'tool-return':
            return _ToolContentResult(result=result)
        return _ToolReturn(result=result)
    except ApprovalRequired as exc:
        return _ApprovalRequired(metadata=exc.metadata)
    except CallDeferred as exc:
        return _CallDeferred(metadata=exc.metadata, call_kind=exc.kind)
    except ModelRetry as exc:
        return _ModelRetry(message=exc.message)
    except ToolFailed as exc:
        return _ToolFailed(message=exc.message)
    except RunCancelled as exc:
        return _RunCancelled(message=exc.message, timed_out=isinstance(exc, RunTimedOut))
    except ValidationError as exc:
        return _ValidationError(
            title=exc.title,
            errors=[
                _ValidationErrorDetail(
                    type=detail['type'],
                    loc=list(detail['loc']),
                    msg=detail['msg'],
                    input=_serializable_validation_input(detail.get('input')),
                )
                for detail in exc.errors(include_url=False, include_context=False)
            ],
        )


FAILED_UNIT_SIDE_EFFECTS_KEY = '_pydantic_ai_failed_unit_side_effects'
"""The attribute, and the key of the wire detail, that carries what a unit's body enqueued and emitted before it raised."""


@contextmanager
def carrying_unit_side_effects() -> Generator[UnitSideEffects]:
    """Record what the durable unit body inside enqueues and emits, and carry it on an error the body raises too.

    Outside durable execution, a message a tool enqueued before it raised still reaches the model when the run
    recovers from the error, such as with an `on_tool_execute_error` hook. So does an event it emitted. A unit whose
    body raises has no result to carry them in, so the error carries them instead (see `failed_unit_side_effects`),
    and the container delivers them before it raises the error. What the body changed of `tool_access='copy'`
    capability state isn't carried: like the rest of a failed body's changes to the run, it's dropped.
    """
    with recording_unit_side_effects() as effects:
        try:
            yield effects
        except Exception as error:
            # Only this body's own record may reach the container: drop one the error already carries, such as one
            # put on it by hand, which could hold an event attributed to another capability.
            while failed_unit_side_effects(error) is not None:
                pass
            if (effects.enqueued or effects.emitted or effects.compaction_requests) and (
                payload := _failed_unit_payload(effects)
            ) is not None:
                setattr(error, FAILED_UNIT_SIDE_EFFECTS_KEY, payload)
            raise


def _failed_unit_payload(effects: UnitSideEffects) -> Any | None:
    """`effects` as a JSON value, so they survive an engine pickling the error or sending it to another process.

    `None` when they can't be dumped as JSON, such as an event with a field holding an arbitrary object or a value that
    refers to itself: the body's own error is raised unchanged, without them, rather than replaced by the dump's error.
    """
    try:
        return JSON_CODEC.dump(UnitSideEffects, effects)
    except Exception:
        # Whatever the dump raises, including a field serializer's own error, the body's error wins.
        return None


def failed_unit_side_effects(error: BaseException) -> Any | None:
    """What the durable unit body that raised `error` enqueued and emitted, as the JSON value `carrying_unit_side_effects` set.

    Looked up on `error` and the errors it was raised from, as an engine may raise its own error from the body's.
    Taken off the error, so a container delivers them once, and an enclosing unit that the error goes on to end
    carries its own.
    """
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if (payload := current.__dict__.get(FAILED_UNIT_SIDE_EFFECTS_KEY)) is not None:
            delattr(current, FAILED_UNIT_SIDE_EFFECTS_KEY)
            return payload
        current = current.__cause__
    return None


def load_failed_unit_side_effects(payload: Any) -> UnitSideEffects:
    """The messages and events a `failed_unit_side_effects` payload holds.

    Never capability state: a failed body's changes to it are dropped (see `carrying_unit_side_effects`).
    """
    return replace(JSON_CODEC.load(UnitSideEffects, payload), capability_state={})


async def record_tool_call_result(coro: Awaitable[Any]) -> CallToolResult:
    """Run a tool call's durable unit body like `wrap_tool_call_result`, carrying what it enqueues and emits.

    The container applies them with `apply_unit_side_effects` before it unwraps the result, or before it raises the
    error the body raised (see `carrying_unit_side_effects`).
    """
    with carrying_unit_side_effects() as effects:
        result = await wrap_tool_call_result(coro)
    return replace(result, side_effects=effects) if effects else result


def has_usage(usage: RunUsage) -> bool:
    """Whether `usage` counts anything, including requests whose tokens the provider didn't report."""
    return usage.has_values() or bool(usage.unmeasured_requests)


async def record_child_workflow_usage(ctx: RunContext[Any], coro: Awaitable[CallToolResult]) -> CallToolResult:
    """Run a tool call in its child workflow, carrying what it adds to `ctx.usage` in its recorded result."""
    # A custom run context may not carry `usage` across the boundary, and reading it would then raise.
    usage: RunUsage | None = ctx.__dict__.get('usage')
    if usage is None:
        return await coro
    usage_before = copy.copy(usage)
    result = await coro
    usage_delta = usage - usage_before
    if has_usage(usage_delta):
        return replace(result, usage_delta=usage_delta)
    return result


def tool_call_usage_delta(result: CallToolResult) -> RunUsage | None:
    """What a tool call's child workflow added to its usage, or `None` for a result that carries none."""
    return result.usage_delta if isinstance(result, _CarriesUsage) else None


def tool_call_side_effects(result: CallToolResult) -> UnitSideEffects | None:
    """What a tool call's recorded result carries, or `None` for a raw result an engine recorded before results were wrapped."""
    return result.side_effects if isinstance(result, _CarriesSideEffects) else None


async def apply_unit_side_effects(ctx: RunContext[Any], effects: UnitSideEffects | None, *, run_here: set[str]) -> None:
    """Queue the messages and emit the events a durable unit's recorded result carries, in container code.

    Called with the result of every unit that records them, on the first run and on every replay alike, so
    the run sees the same messages and events either way. Messages are queued first, then events, each in
    the order the unit made them, before the unit's result is returned or raised: a tool that enqueues and
    then raises `ModelRetry` still delivers its message, as it would outside durable execution. A message
    goes through `ctx` as the unit's own call would have, so it's held to the calling capability's
    authority. Parallel tool calls' units complete in an order a replay doesn't reproduce, so a tool call's
    messages are queued in the order of the calls in the model response, not the order the units complete.

    What the unit changed of `tool_access='copy'` capability state is written back first, so a conflicting change
    raises before anything else is applied.

    `run_here` holds the executions of unit bodies that ran in this process during the call (see
    `unit_bodies_run_here`). Such a body delivered its events live, so they aren't emitted again. Otherwise an
    event the unit already checked and attributed is published as it is, and one from a context rebuilt
    outside the run is checked and attributed through `ctx` first.
    """
    if effects is None:
        return
    if effects.capability_state:
        run_state = ctx._run_state  # pyright: ignore[reportPrivateUsage]
        root_capability = ctx.root_capability
        assert run_state is not None and root_capability is not None, (
            'a durable unit carries capability state only from a run'
        )
        run_state.apply_writes(root_capability, effects.capability_state)
    call_order = ctx._tool_call_order()  # pyright: ignore[reportPrivateUsage]
    for pending in effects.enqueued:
        ctx._queue_pending(pending, call_order=call_order)  # pyright: ignore[reportPrivateUsage]
    if effects.compaction_deferred is not None:
        requests = ctx._compaction_requests  # pyright: ignore[reportPrivateUsage]
        assert requests is not None and ctx.tool_call_id is not None, 'only a tool call defers a decision'
        requests.defer(ctx.tool_call_id, effects.compaction_deferred['focus'])
    for stored in effects.compaction_requests:
        requests = ctx._compaction_requests  # pyright: ignore[reportPrivateUsage]
        assert requests is not None, 'a durable unit carries compaction requests only from a run'
        requested = RequestedCompaction(reason=stored['reason'], focus=stored.get('focus'))
        if call_order is None:
            requests.request(requested)
        else:
            requests.request_in_call_order(requested, call_order)
    if effects.execution_id in run_here:
        return
    for event in effects.emitted:
        if effects.events_attributed:
            await ctx._publish_event(event)  # pyright: ignore[reportPrivateUsage]
        else:
            await ctx.emit(event)


def unwrap_tool_call_result(result: CallToolResult) -> Any:
    if isinstance(result, _ToolReturn | _ToolContentResult):
        return result.result
    if isinstance(result, _ToolReturnWithRawContent):
        return _tool_return_with_raw_content(result.result)
    if isinstance(result, _ApprovalRequired):
        raise ApprovalRequired(metadata=result.metadata)
    if isinstance(result, _CallDeferred):
        raise CallDeferred(metadata=result.metadata, kind=result.call_kind)
    if isinstance(result, _ValidationError):
        raise ValidationError.from_exception_data(
            result.title,
            [
                {
                    'type': PydanticCustomError(
                        error.type,  # pyright: ignore[reportArgumentType]
                        '{message}',
                        {'message': error.msg},
                    ),
                    'loc': tuple(error.loc),
                    'input': error.input,
                }
                for error in result.errors
            ],
        )
    if isinstance(result, _ModelRetry):
        raise ModelRetry(result.message)
    if isinstance(result, _ToolFailed):
        raise ToolFailed(result.message)
    if isinstance(result, _RunCancelled):
        if result.timed_out:
            raise RunTimedOut(result.message)
        raise RunCancelled(result.message)
    assert_never(result)


async def revalidate_function_call(
    toolset: FunctionToolset[Any], params: ToolsetCallToolParams, *, engine_spec: DurabilityEngineSpec
) -> ToolsetCallToolParams:
    """Rebuild a function tool call whose arguments crossed a durable boundary as JSON.

    Looks the tool up in `toolset` when it wasn't transported, then validates the arguments
    against its schema with the context's validation context, so the tool receives the same
    Python values it would in-process.

    When validating them again fails, `str()`, `repr()`, the traceback and the chained errors of the
    `ValidationError` hold no input, except in a location or a message.
    """
    tool = params.tool
    if tool is None:
        try:
            tool = (await toolset.get_tools(params.ctx))[params.name]
        except KeyError as exc:
            raise UserError(
                f'Tool {params.name!r} not found in toolset {toolset.id!r}. '
                f'Removing or renaming tools during an agent run is not supported with {engine_spec.engine_name}.'
            ) from exc
    args = revalidate_function_args(toolset, tool, params.tool_args, context=unit_validation_context(params.ctx))
    return ToolsetCallToolParams(params.name, tool_args=args, ctx=params.ctx, tool=tool)


@dataclass
class DispatchSnapshots:
    """The dispatch-time snapshots a reconstructed durable run context carries outside `RunContext`'s fields.

    `RunContext` derives these from live run state that cannot cross a process boundary, so the
    Temporal and Render contexts carry the values resolved at dispatch and read them back through
    property overrides. `dataclasses.replace` rebuilds a context from its instance
    `__dataclass_fields__` alone, so those contexts add these fields to that set whenever the
    payload carried them. Otherwise each copy made inside a durable unit, such as a tool's
    `prepare` context, would lose them. The fields are `repr=False` because `RunContext.__repr__`
    walks the same instance fields: without it, every reconstructed context would print all the snapshots.
    """

    available_tool_names: set[str] = field(repr=False)
    active_capability_ids: set[str] = field(repr=False)
    _deferred_capability_ids: set[str] = field(repr=False)
    _tool_names_by_kind: dict[str, str] = field(repr=False)
    _model_call_args: dict[str, Any] = field(repr=False)
    _tool_capability_id: str | None = field(repr=False)


class CompactionRequestGuard(CompactionRequests):
    """Replaces the run's compaction requests inside a durable unit, where the run's can't be reached.

    Like an enqueue, a request made inside a unit whose recorded result is replayed without re-running its code
    would be silently dropped on recovery. While `record` answers `True`, a request any capability may serve is recorded in the
    unit's [`UnitSideEffects`][pydantic_ai._enqueue.UnitSideEffects], so the container makes it on every replay.
    Otherwise it raises an explanatory `UserError`.
    """

    def __init__(self, message: str, *, record: Callable[[], bool] | None = None):
        super().__init__()
        self._message = message
        self._record = record

    def _recording_effects(self) -> UnitSideEffects:
        """The effects of the unit's recorded result, or a `UserError` where nothing added to them would be read."""
        if self._record is None or not self._record() or (effects := recorded_unit_side_effects()) is None:
            raise UserError(self._message)
        return effects

    def reject_nested(self) -> None:
        raise UserError(self._message)

    def defer(self, tool_call_id: str, focus: str | None) -> None:
        effects = self._recording_effects()
        effects.compaction_deferred = _DeferredRequest(focus=focus)

    def request(self, requested: RequestedCompaction) -> None:
        effects = self._recording_effects()
        if requested.capabilities is not None:
            raise UserError(
                "`request_compaction(capability=...)` is not supported inside a durable unit: the unit's recorded "
                "result can't hold a capability object. Request compaction without `capability`."
            )
        recorded = _StoredRequest(reason=requested.reason, focus=requested.focus)
        effects.compaction_requests = (*effects.compaction_requests, recorded)


def compaction_request_not_supported_message(unit_noun: str, container_noun: str) -> str:
    """The shared `ctx.request_compaction()` error, worded for one engine's durable unit and container."""
    return (
        f'`request_compaction` is not supported inside a durable {unit_noun}: the durable runtime replays '
        f"the {unit_noun}'s recorded result without re-running your code, so the request would be dropped "
        f'on recovery. Request compaction from a capability hook, which runs in {container_noun}-level code.'
    )


class CancelGuard(RunCancellation):
    """Replaces the run's live cancellation controller inside a durable unit.

    `ctx.cancel()` inside a durable unit would be replay-divergent: on recovery (DBOS) or
    cache hit (Prefect), the unit's recorded result is replayed without re-running the code, so
    the cancellation would silently not happen again; cancelling raises an explanatory
    `UserError` instead. (Temporal gets the same protection structurally: the live controller
    never crosses the activity serialization boundary.)
    """

    def __init__(self, message: str):
        super().__init__()
        self._guard_message = message

    def cancel(self) -> None:
        raise UserError(self._guard_message)


def cancel_not_supported_message(unit_noun: str, container_noun: str) -> str:
    """The shared `ctx.cancel()` error, worded for one engine's durable unit and container."""
    return (
        f'`cancel` is not supported inside a durable {unit_noun}: the durable runtime replays '
        f"the {unit_noun}'s recorded result without re-running your code, so the cancellation "
        f'would silently not happen again on recovery. Cancel the {container_noun} instead.'
    )


class UnitCapabilityState(CapabilityStateValues):
    """The run's `CapabilityState` as code inside a durable unit sees it.

    The run's values live in the durable container's memory: an out-of-process unit (a Temporal activity) can't reach
    them, and a change an in-process unit (a DBOS step, a Prefect task) made to them would be lost when its recorded
    result is replayed. So `tool_access='refuse'` state is refused, with the same explanation on every engine, worded with
    its own nouns. `tool_access='copy'` state is read from `snapshot`, the serialized values when the unit was
    dispatched: each execution of the unit's body works on its own copies, and what it changes is recorded in the
    unit's result, which the container writes back. A unit whose result doesn't carry side effects refuses it too.

    With `run_values`, the run's own values, `tool_access='refuse'` state is read and changed there instead: that is
    the state the hooks of a tool call the unit makes through the run's tool manager see, as they did when such state
    lived on the capability instance. Their change isn't recorded in the unit's result, so a replay that returns it
    without running the unit doesn't make it again.
    """

    def __init__(
        self,
        snapshot: Mapping[str, Any],
        unit_noun: str,
        container_noun: str,
        *,
        run_values: CapabilityStateValues | None = None,
    ):
        super().__init__()
        self._unit_snapshot = snapshot
        self._unit_noun = unit_noun
        self._container_noun = container_noun
        self.run_values = run_values

    def _get(self, capability: AbstractCapability[Any], state: CapabilityState[StateT]) -> StateT:
        if state.tool_access == 'refuse' and self.run_values is not None:
            return self.run_values.get(capability, state)
        return self._copies(state).get(capability, state)

    # Written to and snapshotted when the unit makes a tool call through the run's tool manager: the call writes its
    # changes back here, and a unit it dispatches starts from what this unit holds now.
    def _set(self, capability: AbstractCapability[Any], state: CapabilityState[StateT], value: StateT) -> None:
        self._copies(state).set(capability, state, value)

    def _snapshot(self) -> dict[str, Any]:
        copies = unit_state_copies(lambda: self._unit_snapshot)
        return dict(self._unit_snapshot) if copies is None else copies.view()

    def _copies(self, state: CapabilityState[Any]) -> StateCopies:
        label = state._label  # pyright: ignore[reportPrivateUsage]
        if state.tool_access == 'refuse':
            raise UserError(
                f'`{label}` is not available inside a durable {self._unit_noun}: capability state lives in the '
                f'{self._container_noun}, and a change made here would be lost when the {self._unit_noun} is replayed. '
                f"Declare it with `CapabilityState(..., tool_access='copy')` to give tools a copy whose changes are "
                f'recorded with the {self._unit_noun}, or read it in a capability hook, which runs in '
                f'{self._container_noun}-level code, and pass what the operation needs as an argument.'
            )
        if (copies := unit_state_copies(lambda: self._unit_snapshot)) is None:
            raise UserError(
                f"`{label}` is declared with `tool_access='copy'`, but it's not available inside this durable "
                f"{self._unit_noun}, such as a model request's, where an `event_stream_handler` runs: only a tool call's "
                f"or a capability durable operation's {self._unit_noun} carries changes to capability state back to the "
                f'{self._container_noun}, in its result. Read it in a capability hook, which runs in '
                f'{self._container_noun}-level code, instead.'
            )
        return copies


def guard_run_context(
    ctx: RunContext[AgentDepsT],
    *,
    unit_noun: str,
    container_noun: str,
    record_compaction_requests: Callable[[], bool] | None = None,
) -> RunContext[AgentDepsT]:
    """Return a copy of `ctx` for user code in a durable unit, whose `request_compaction()` and `cancel()` raise.

    Reading [`CapabilityState`][pydantic_ai.capabilities.CapabilityState] raises too, unless it's declared with
    `tool_access='copy'` and the unit carries its side effects: then the unit works on a copy (see
    `UnitCapabilityState`).

    While `record_compaction_requests` answers `True`, a `request_compaction()` without `capability` is recorded in the
    unit's result instead (see `CompactionRequestGuard`).

    Its `enqueue()` is recorded in the unit's result when the unit carries its side effects (see
    `record_tool_call_result`), and raises otherwise.

    Every engine's durable units go through it: on the live context for the in-process engines
    (DBOS steps, Prefect tasks), and on the reconstructed context for Temporal activities and
    Render child tasks. Temporal skips it for the units that go through
    `TemporalDurability._tool_run_context_scope` (function and dynamic toolset activities, MCP
    tool listing): their context gets the enqueue guard in `deserialize_run_context` instead (its
    `cancel` protection is structural: the live controller is never serialized).
    """
    # The state of the run or, for a unit dispatched inside another unit, of that unit: the inner unit starts from the
    # outer unit's values as they are now, and records its own changes, which the outer unit takes into its result.
    store = ctx._run_state  # pyright: ignore[reportPrivateUsage]
    snapshot = {} if store is None else store.snapshot()
    guarded = replace(
        ctx,
        pending_messages=EnqueueGuard(unit_noun, container_noun),
        _compaction_requests=CompactionRequestGuard(
            compaction_request_not_supported_message(unit_noun, container_noun), record=record_compaction_requests
        ),
        _cancellation=CancelGuard(cancel_not_supported_message(unit_noun, container_noun)),
        _run_state=UnitCapabilityState(snapshot, unit_noun, container_noun),
    )
    if (tool_manager := ctx.tool_manager) is not None and tool_manager.ctx is not None:
        # A tool call the unit makes through the run's tool manager, as `SubAgents` does, runs on the unit's context,
        # so what it changes and enqueues is recorded in this unit's result rather than applied to the run directly,
        # where a replay that returns this unit's recorded result without running it would lose it. Its hooks, such
        # as `ToolBudgets` counting the call, read and change `tool_access='refuse'` state on the run's values, as
        # they did before such state existed: the unit is in the run's process, and the state is the hooks' own. A
        # tool the call dispatches in a unit of its own is still refused that state. Both states work on the same
        # copies of `tool_access='copy'` state: the unit's recording holds them (see `unit_state_copies`), not the state.
        run_values = store.run_values if isinstance(store, UnitCapabilityState) else store
        # Nested hooks still request compaction and cancellation on the run, not on the guarded tool context.
        unit_ctx = replace(
            tool_manager.ctx,
            pending_messages=guarded.pending_messages,
            _run_state=UnitCapabilityState(snapshot, unit_noun, container_noun, run_values=run_values),
        )
        guarded.tool_manager = replace(tool_manager, ctx=unit_ctx)
    return guarded


def is_tool_return(result: CallToolResult) -> bool:
    """Whether a recorded tool call returned, which counts as a successful call."""
    return isinstance(result, _ToolReturn | _ToolContentResult | _ToolReturnWithRawContent)


@contextmanager
def guarding_run_context(
    ctx: RunContext[Any],
    *,
    unit_noun: str,
    container_noun: str,
    record_compaction_requests: Callable[[], bool] | None = None,
) -> Generator[None]:
    """Guard `ctx`'s tool call as `guard_run_context` guards a copy, for a call run in a unit of its own."""
    guarded = guard_run_context(
        ctx,
        unit_noun=unit_noun,
        container_noun=container_noun,
        record_compaction_requests=record_compaction_requests,
    )
    with guarding_tool_call(guarded):
        yield


def unwrap_recorded_tool_call_result(result: Any) -> Any:
    """Unwrap a durably-recorded tool result, passing raw pre-wrapper values through.

    Engines that replay recorded durable-unit outputs (DBOS step recovery, Prefect task
    caches) may hold outputs recorded before the unit wrapped control-flow exceptions as
    values; those recordings are the raw tool result and are returned unchanged.
    """
    if isinstance(
        result,
        _ToolReturn
        | _ToolContentResult
        | _ToolReturnWithRawContent
        | _ApprovalRequired
        | _CallDeferred
        | _ModelRetry
        | _ValidationError
        | _ToolFailed
        | _RunCancelled,
    ):
        return unwrap_tool_call_result(result)
    return result


def opts_out_of_durable_unit(
    durable: bool | None, metadata: Mapping[str, Any] | None, *, engine_key: str | None
) -> bool:
    """Whether a tool's `durable=False` runs it outside the durable unit.

    The engine's own metadata key, when set on the tool, wins over the tool's `durable` field.
    """
    if durable is not False:
        return False
    return engine_key is None or metadata is None or metadata.get(engine_key) is None


def resolve_tool_durable_config(
    tool: ToolsetTool[Any] | None,
    tool_name: str,
    fallback_config: Mapping[str, ToolConfig],
    *,
    metadata_key: str,
    config_type_label: str,
) -> ToolConfig:
    """Resolve a tool's durable config from its metadata, or else from `fallback_config` by name.

    Reads the tool's metadata under `metadata_key` first, then the tool's `durable=False`, then `fallback_config`.
    """
    if tool is not None and tool.tool_def.metadata is not None:
        metadata_config = tool.tool_def.metadata.get(metadata_key)
        if metadata_config is False:
            return False
        if metadata_config is not None:
            if not isinstance(metadata_config, dict):
                raise UserError(
                    f'Tool {tool_name!r} has invalid {metadata_key!r} metadata: expected a dict '
                    f'(`{config_type_label}`) or `False`, got {type(metadata_config).__name__}.'
                )
            return cast('DurableConfig', metadata_config)
    if tool is not None and opts_out_of_durable_unit(
        tool.tool_def.durable, tool.tool_def.metadata, engine_key=metadata_key
    ):
        return False
    return fallback_config.get(tool_name, {})


def _dispatch_args_validator(
    operation: CallToolOperation, name: str, tool: ToolsetTool[Any], config: DurableConfig
) -> Callable[..., Awaitable[None]]:
    async def args_validator_func(ctx: RunContext[Any], **args: Any) -> None:
        await operation(name, args, ctx=ctx, tool=tool, config=config)

    return args_validator_func


class DurableToolsetBase(WrapperToolset[AgentDepsT]):
    """Shared workflow/flow-side scaffolding for the engines' durable toolset wrappers.

    Mirrors [`DurableModel`][pydantic_ai.durable_exec._utils.DurableModel]: everything
    engine-specific lives in the segment callables the engine supplies, each running one
    operation inside the engine's durable unit (activity/step/task).
    """

    def __init__(
        self,
        wrapped: AbstractToolset[AgentDepsT],
        *,
        in_durable_context: Callable[[], bool],
        lifecycle: Lifecycle,
        durable_registrations: list[Any] | None,
        durable_config: Mapping[str, Any] | None = None,
    ):
        super().__init__(wrapped)
        self._in_durable_context = in_durable_context
        self._lifecycle = lifecycle
        self._run_held: RunHeldToolset[AgentDepsT] | None = None
        self.durable_registrations = durable_registrations or []
        """Opaque engine handles that must be registered with the engine (e.g. Temporal activities)."""
        self.durable_config = durable_config
        """The engine's base per-operation config for this toolset (e.g. a Temporal `ActivityConfig`)."""

    @property
    def id(self) -> str | None:
        return self.wrapped.id

    @property
    def _explicit_id(self) -> str | None:
        # Forwarded with `id`, so a derived one stays derived through the wrapper.
        return self.wrapped._explicit_id

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        # Its units (Temporal activities) resolve tools on the registered toolset, which a per-run
        # replacement cannot reach, so the run must list that same toolset's tools.
        if self._lifecycle == 'enter-outside-durable':
            return self
        return self._with_wrapped(await self.wrapped.for_run(ctx))

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        if self._lifecycle == 'enter-outside-durable':
            return self
        return self._with_wrapped(await self.wrapped.for_run_step(ctx))

    def _with_wrapped(self, wrapped: AbstractToolset[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        if wrapped is self.wrapped:
            return self
        # Engine wrappers carry registered callbacks that `dataclasses.replace` cannot reconstruct.
        replacement = copy.copy(self)
        replacement.wrapped = wrapped
        replacement._run_held = None
        return replacement

    def visit_and_replace(
        self, visitor: Callable[[AbstractToolset[AgentDepsT]], AbstractToolset[AgentDepsT]]
    ) -> AbstractToolset[AgentDepsT]:
        return self

    def _enters_wrapped(self) -> bool:
        """Whether this wrapper is the one that enters the wrapped toolset around the run.

        `enter-in-durable-unit` hands that to the run's units, but only inside the durable context:
        outside it there are no units, so the wrapper enters it as `enter-outside-durable` does.
        """
        if self._lifecycle == 'enter-always':
            return True
        if self._lifecycle == 'enter-never':
            return False
        return not self._in_durable_context()

    def _ctx_for_unit(self, ctx: RunContext[AgentDepsT]) -> RunContext[AgentDepsT]:
        """Attach the toolset the run holds so a durable unit that can reach it reuses it."""
        if (held := self._run_held) is None:
            return ctx
        existing = ctx._run_held_toolsets or {}  # pyright: ignore[reportPrivateUsage]
        return replace(ctx, _run_held_toolsets={**existing, held.id: held})

    async def __aenter__(self) -> Self:
        if self._enters_wrapped():
            await self.wrapped.__aenter__()
        return self

    async def __aexit__(self, *args: Any) -> bool | None:
        try:
            if self._enters_wrapped():
                return await self.wrapped.__aexit__(*args)
            return None
        finally:
            # Whichever unit entered the toolset the run holds left it entered for the rest of the
            # run, so the run is what closes it, passing on how the run ended. Its result is
            # ignored: a toolset's teardown doesn't get to suppress the run's exception.
            if (held := self._run_held) is not None:
                await held.aclose(*args)


def holds_tool_instance_defaults(toolset: FunctionToolset[AgentDepsT]) -> bool:
    """Whether `toolset` holds a `Tool` that a `FunctionToolset` made sequential or deferred."""
    return any(
        tool._sequential_from_toolset or tool._defer_loading_from_toolset  # pyright: ignore[reportPrivateUsage]
        for tool in toolset.tools.values()
    )


@contextmanager
def listing_tools_before_tool_instance_defaults() -> Generator[None]:
    """List `Tool` instances without the `sequential` and `defer_loading` a `FunctionToolset` set on them.

    That's how they were listed before `FunctionToolset` applied its `sequential` and `defer_loading` to
    `Tool` instances, and each tool's `prepare` sees the definition it saw then. A sequential or deferred
    tool changes which durable operations a workflow runs, so workflows started before then can only
    continue with these.
    """
    token = _without_toolset_sequential_defer_loading.set(True)
    try:
        yield
    finally:
        _without_toolset_sequential_defer_loading.reset(token)


class DurableFunctionToolset(DurableToolsetBase[AgentDepsT]):
    def __init__(
        self,
        wrapped: FunctionToolset[AgentDepsT],
        *,
        in_durable_context: Callable[[], bool],
        call_tool_operation: CallToolOperation,
        resolve_tool_config: ResolveToolConfig,
        lifecycle: Lifecycle,
        validate_args_operation: CallToolOperation | None = None,
        resolve_validation_config: ResolveToolConfig | None = None,
        durable_registrations: list[Any] | None = None,
        durable_config: Mapping[str, Any] | None = None,
        listing_in_durable_context: Callable[[], AbstractContextManager[None]] = nullcontext,
    ):
        super().__init__(
            wrapped,
            in_durable_context=in_durable_context,
            lifecycle=lifecycle,
            durable_registrations=durable_registrations,
            durable_config=durable_config,
        )
        self._call_tool_operation = call_tool_operation
        self._resolve_tool_config = resolve_tool_config
        self._validate_args_operation = validate_args_operation
        self._resolve_validation_config = resolve_validation_config or resolve_tool_config
        self._listing_in_durable_context = listing_in_durable_context

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        if not self._in_durable_context():
            return await super().get_tools(ctx)
        with self._listing_in_durable_context():
            tools = await super().get_tools(ctx)
        return {name: self._tool_with_durable_validation(name, tool) for name, tool in tools.items()}

    def _tool_with_durable_validation(self, name: str, tool: ToolsetTool[AgentDepsT]) -> ToolsetTool[AgentDepsT]:
        if tool.args_validator_func is None:
            return tool
        config = self._resolve_validation_config(tool, name)
        if config is False or (operation := self._validate_args_operation) is None:
            return tool
        return replace(tool, args_validator_func=_dispatch_args_validator(operation, name, tool, config))

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        if not self._in_durable_context():
            return await self.wrapped.call_tool(name, tool_args, ctx, tool)
        config = self._resolve_tool_config(tool, name)
        if config is False:
            return await self.wrapped.call_tool(name, tool_args, ctx, tool)
        return await self._call_tool_operation(name, tool_args, ctx=ctx, tool=tool, config=config)


class DurableDynamicToolset(DurableToolsetBase[AgentDepsT]):
    def __init__(
        self,
        wrapped: DynamicToolset[AgentDepsT],
        *,
        in_durable_context: Callable[[], bool],
        get_tools_operation: Callable[[RunContext[AgentDepsT]], Awaitable[DynamicToolsResult]],
        call_tool_operation: CallToolOperation,
        resolve_tool_config: ResolveToolConfig,
        lifecycle: Lifecycle,
        units_share_run_context: bool,
        validate_args_operation: CallToolOperation | None = None,
        resolve_validation_config: ResolveToolConfig | None = None,
        durable_registrations: list[Any] | None = None,
        durable_config: Mapping[str, Any] | None = None,
    ):
        super().__init__(
            wrapped,
            in_durable_context=in_durable_context,
            lifecycle=lifecycle,
            durable_registrations=durable_registrations,
            durable_config=durable_config,
        )
        self._dynamic_toolset = wrapped
        self._units_share_run_context = units_share_run_context
        self._get_tools_operation = get_tools_operation
        self._call_tool_operation = call_tool_operation
        self._resolve_tool_config = resolve_tool_config
        self._validate_args_operation = validate_args_operation
        self._resolve_validation_config = resolve_validation_config or resolve_tool_config
        self._run_instructions: Instructions = None
        self._run_tool_name_path: ToolNamePath = ()

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        if not self._in_durable_context():
            # Fully transparent outside the durable context: resolve the dynamic toolset
            # and hand the run its resolved form directly, without the durable dispatch.
            # (The wrapped `DynamicToolset` only resolves in `for_run`; delegating the
            # individual methods to the unresolved factory would silently yield no tools.)
            return await self.wrapped.for_run(ctx)
        # Per-run copy isolates `_run_instructions`, `_run_tool_name_path` and `_run_held` from the
        # process-shared instance. The shallow copy shares the engine-registered operations; this is
        # only state isolation.
        run_copy = copy.copy(self)
        run_copy._run_instructions = None
        run_copy._run_tool_name_path = ()
        run_copy._run_held = None
        if (
            self._units_share_run_context
            and not self._dynamic_toolset.per_run_step
            and (toolset_id := self._dynamic_toolset.id) is not None
        ):
            # `per_run_step=False` is the factory's own statement that one resolution covers the
            # run, so resolve it here like a non-durable run does, leaving entry to the first
            # durable unit that needs the toolset. This runs the factory and the `for_run` of the
            # toolset it returns in container code, where both must be deterministic and leave
            # their I/O to the units, which use the toolset as `RunHeldToolset.stepped` prepares it
            # once per run step. Only units handed the run's own `RunContext` can reach what the run
            # holds; where the engine's transports carry the context to the unit in another form,
            # every unit resolves its own, so nothing is resolved here. A `per_run_step=True`
            # factory is re-evaluated per unit as before: its `for_run_step` swaps the inner toolset
            # in place, which parallel tool-call units must not share.
            run_copy._run_held = RunHeldToolset(toolset_id, await self._dynamic_toolset.for_run(ctx))
        return run_copy

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        # The per-run copy is stable across steps: a `per_run_step=True` factory is re-evaluated
        # inside the durable units, not in workflow/flow code here, and a `per_run_step=False` one
        # was resolved once in `for_run` or is resolved by each unit. (Outside the durable context
        # this wrapper isn't in the run's tree at all — `for_run` above replaced it with the
        # resolved toolset.)
        return self

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        self._run_tool_name_path = ctx._tool_name_path  # pyright: ignore[reportPrivateUsage]
        result = await self._get_tools_operation(self._ctx_for_unit(ctx))
        self._run_instructions = result.instructions
        return {name: self._tool_for_info(name, info) for name, info in result.tools.items()}

    def _ctx_for_unit(self, ctx: RunContext[AgentDepsT]) -> RunContext[AgentDepsT]:
        """Also attach the tool name path the tools were listed under.

        The validate and call units resolve the tool by listing the toolset again, which re-runs its
        `prepare`. Only listing carries the path, so without it they would read a different retry
        count than discovery did, and could drop a tool that discovery listed.
        """
        unit_ctx = super()._ctx_for_unit(ctx)
        if unit_ctx._tool_name_path == self._run_tool_name_path:  # pyright: ignore[reportPrivateUsage]
            return unit_ctx
        return with_tool_name_path(unit_ctx, self._run_tool_name_path)

    def _tool_for_info(self, name: str, info: DynamicToolInfo) -> ToolsetTool[AgentDepsT]:
        tool = DiscoveredDynamicTool[AgentDepsT](
            toolset=self,
            tool_def=info.tool_def,
            max_retries=info.max_retries,
            # Only parse here; the real tool validates again inside the durable unit.
            args_validator=TOOL_SCHEMA_VALIDATOR,
            discovered_fingerprint=tool_def_fingerprint(info.tool_def),
        )
        if not info.has_args_validator:
            return tool
        config = self._resolve_validation_config(tool, name)
        if config is False:

            async def args_validator_func(ctx: RunContext[AgentDepsT], **args: Any) -> None:
                await validate_dynamic_tool_args(
                    self.wrapped,
                    name,
                    args,
                    self._ctx_for_unit(ctx),
                    tool_def=tool.tool_def,
                    discovered_fingerprint=tool.discovered_fingerprint,
                )

            return replace(tool, args_validator_func=args_validator_func)
        if (operation := self._validate_args_operation) is None:
            raise UserError(
                f'Tool {name!r} in dynamic toolset {self.id!r} has an `args_validator`, but the durable '
                'engine has no validation unit to run it in. An `args_validator` is a Python callable that '
                "cannot cross the durable boundary, so it can't be run in workflow/flow code against a tool "
                'that only exists inside the durable unit. Remove the `args_validator`, or validate the '
                'arguments in the tool function itself.'
            )
        dispatch = _dispatch_args_validator(operation, name, tool, config)

        async def dispatch_in_unit(ctx: RunContext[AgentDepsT], **args: Any) -> None:
            await dispatch(self._ctx_for_unit(ctx), **args)

        return replace(tool, args_validator_func=dispatch_in_unit)

    async def get_instructions(self, ctx: RunContext[AgentDepsT]) -> Instructions:
        # Set by `get_tools`, which the framework runs earlier in each step.
        return self._run_instructions

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        config = self._resolve_tool_config(tool, name)
        if config is False:
            # The wrapped dynamic toolset is only a construction-time factory, so an
            # explicitly inline call resolves one in flow code — reusing the run's resolved
            # toolset when there is one, like the durable units do.
            return await call_dynamic_tool(
                self.wrapped,
                name,
                tool_args,
                self._ctx_for_unit(ctx),
                tool_def=tool.tool_def,
                discovered_fingerprint=discovered_fingerprint_of(tool),
            )
        return await self._call_tool_operation(name, tool_args, ctx=self._ctx_for_unit(ctx), tool=tool, config=config)


class DurableMCPToolset(DurableToolsetBase[AgentDepsT]):
    def __init__(
        self,
        wrapped: MCPToolset[AgentDepsT],
        *,
        in_durable_context: Callable[[], bool],
        get_tools_operation: Callable[[RunContext[AgentDepsT]], Awaitable[dict[str, ToolDefinition]]] | None,
        get_instructions_operation: Callable[[RunContext[AgentDepsT]], Awaitable[Instructions]] | None,
        call_tool_operation: CallToolOperation,
        resolve_tool_config: ResolveToolConfig,
        lifecycle: Lifecycle,
        durable_registrations: list[Any] | None = None,
        durable_config: Mapping[str, Any] | None = None,
    ):
        super().__init__(
            wrapped,
            in_durable_context=in_durable_context,
            lifecycle=lifecycle,
            durable_registrations=durable_registrations,
            durable_config=durable_config,
        )
        self._get_tools_operation = get_tools_operation
        self._get_instructions_operation = get_instructions_operation
        self._call_tool_operation = call_tool_operation
        self._resolve_tool_config = resolve_tool_config

    @property
    def _mcp_toolset(self) -> MCPToolset[AgentDepsT]:
        # Read through `wrapped` rather than kept apart, so a per-run copy `_with_wrapped` installs
        # (an `MCPToolset` whose `auth`/`headers` resolve per run) is the one the run calls.
        return cast('MCPToolset[AgentDepsT]', self.wrapped)

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        if not self._in_durable_context():
            # No durable unit runs outside the durable context, so whatever the lifecycle, the run
            # calls the wrapped toolset directly — or its per-run copy, when it resolves one.
            return self._with_wrapped(await self.wrapped.for_run(ctx))
        if self._lifecycle != 'enter-in-durable-unit' or (toolset_id := self.id) is None:
            return await super().for_run(ctx)
        # Per-run copy isolates `_run_held` from the process-shared instance; the shallow copy
        # shares the engine-registered operations, so this is only state isolation.
        run_copy = copy.copy(self)
        # One server session covers the run, the way it does outside a durable container, so the
        # server is connected to once instead of once per unit and `cache_tools` survives between
        # units. Entry is refcounted by the toolset itself, so concurrent runs sharing this
        # process-wide toolset share its session, and it stays open until the last of them ends.
        # An `MCPToolset` whose `auth`/`headers` resolve per run returns its own copy for the run to
        # hold, so the session is this run's own and opened with this run's credentials.
        run_copy._run_held = RunHeldToolset(toolset_id, await self.wrapped.for_run(ctx))
        return run_copy

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        if not self._in_durable_context() or self._get_tools_operation is None:
            return await self.wrapped.get_tools(ctx)
        cache_key = self.id or ''
        if self._mcp_toolset.cache_tools and (cached := ctx._mcp_tool_defs_cache.get(cache_key)) is not None:  # pyright: ignore[reportPrivateUsage]
            return {name: self._mcp_toolset.tool_for_tool_def(tool_def, ctx=ctx) for name, tool_def in cached.items()}
        # Listing an MCP server reads no retry counts, so its discovery unit gets no name path.
        tool_defs = await self._get_tools_operation(self._ctx_for_unit(without_tool_name_path(ctx)))
        if self._mcp_toolset.cache_tools:
            ctx._mcp_tool_defs_cache[cache_key] = tool_defs  # pyright: ignore[reportPrivateUsage]
        return {name: self._mcp_toolset.tool_for_tool_def(tool_def, ctx=ctx) for name, tool_def in tool_defs.items()}

    async def get_instructions(self, ctx: RunContext[AgentDepsT]) -> Instructions:
        if not self._mcp_toolset.include_instructions:
            return None
        if not self._in_durable_context() or self._get_instructions_operation is None:
            return await self._mcp_toolset.get_instructions(ctx)
        # Always route through the durable unit: deciding based on locally-cached state (e.g.
        # instructions a warm in-process MCP server already holds) would make the durable
        # schedule depend on process warmth and diverge on replay/recovery (#5884).
        return await self._get_instructions_operation(self._ctx_for_unit(ctx))

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        if not self._in_durable_context():
            return await self._mcp_toolset.call_tool(name, tool_args, ctx, tool)
        config = self._resolve_tool_config(tool, name)
        if config is False:
            return await self._mcp_toolset.call_tool(name, tool_args, ctx, tool)
        return await self._call_tool_operation(name, tool_args, ctx=self._ctx_for_unit(ctx), tool=tool, config=config)

from __future__ import annotations

import copy
import dataclasses
import datetime
import functools
import inspect
import math
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager, nullcontext
from dataclasses import KW_ONLY, dataclass, field, replace
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from pathlib import PosixPath, PurePosixPath, PureWindowsPath, WindowsPath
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
)
from uuid import UUID

import anyio
from pydantic import BaseModel, Discriminator, Field, SecretBytes, SecretStr, Tag, ValidationError
from pydantic_core import PydanticCustomError, PydanticSerializationError, SchemaValidator, to_jsonable_python

from pydantic_ai import AbstractToolset, FunctionToolset, ToolsetTool, WrapperToolset
from pydantic_ai._agent_graph import build_validation_context
from pydantic_ai._cancel import RunCancellation
from pydantic_ai._compaction_requests import CompactionRequests, RequestedCompaction
from pydantic_ai._enqueue import EnqueueGuard
from pydantic_ai._run_context import ToolNamePath, with_tool_name_path, without_tool_name_path
from pydantic_ai._utils import is_list, is_list_tuple_or_set, is_str_dict
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    ModelRetry,
    RunCancelled,
    RunTimedOut,
    ToolFailed,
    UserError,
)
from pydantic_ai.messages import InstructionPart, ToolReturn, ToolReturnContent, _RecordsContentFiles  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.tools import (
    AgentDepsT,
    RunContext,
    ToolDefinition,
    _without_toolset_sequential_defer_loading,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.toolsets._dynamic import DynamicToolset
from pydantic_ai.toolsets.abstract import SchemaValidatorProt
from pydantic_ai.toolsets.external import TOOL_SCHEMA_VALIDATOR
from pydantic_ai.toolsets.function import FunctionToolsetTool

from ._operation import ToolsetCallToolParams

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from pydantic_ai._function_schema import FunctionSchema
    from pydantic_ai.agent.abstract import AbstractAgent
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
    if tool_def is None:
        return tool
    tool = replace(tool, tool_def=tool_def)
    if isinstance(tool, FunctionToolsetTool):
        tool = replace(tool, timeout=tool_def.timeout)
    return tool


async def call_dynamic_tool(
    toolset: AbstractToolset[AgentDepsT],
    name: str,
    tool_args: dict[str, Any],
    ctx: RunContext[AgentDepsT],
    *,
    tool_def: ToolDefinition | None = None,
) -> Any:
    """Resolve a dynamic toolset, re-validate the tool args, and call the tool.

    The args were only parsed (not validated) on the workflow/flow side, where the real tool
    isn't available; validation happens here against the resolved tool's own validator.
    """
    async with stepped_toolset_for_unit(toolset, ctx) as run_toolset:
        tool = await _dynamic_tool(toolset, run_toolset, name, tool_def, ctx)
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
) -> None:
    """Resolve a dynamic toolset and validate arguments against its real tool."""
    async with stepped_toolset_for_unit(toolset, ctx) as run_toolset:
        tool = await _dynamic_tool(toolset, run_toolset, name, tool_def, ctx)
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


@dataclass
class _ApprovalRequired:
    metadata: dict[str, Any] | None = None
    _: KW_ONLY
    kind: Literal['approval_required'] = 'approval_required'


@dataclass
class _CallDeferred:
    metadata: dict[str, Any] | None = None
    _: KW_ONLY
    # Left out of the payload unless it is a question, so plain deferrals journal as they did before it existed.
    call_kind: Annotated[Literal['external', 'question'], Field(exclude_if=lambda kind: kind == 'external')] = (
        'external'
    )
    kind: Literal['call_deferred'] = 'call_deferred'


@dataclass
class _ModelRetry:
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
class _ValidationError:
    title: str
    _: KW_ONLY
    errors: list[_ValidationErrorDetail]
    kind: Literal['validation_error'] = 'validation_error'


@dataclass
class _ToolFailed:
    message: str
    _: KW_ONLY
    kind: Literal['tool_failed'] = 'tool_failed'


@dataclass
class _RunCancelled:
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
class _ToolReturn(_RecordsContentFiles):
    """Legacy wire shape retained for decoding in-flight durable executions."""

    _content_field: ClassVar[str] = 'result'

    result: _ToolReturnResult
    _: KW_ONLY
    kind: Literal['tool_return'] = 'tool_return'


@dataclass
class _ToolContentResult(_RecordsContentFiles):
    # Emitted only when a user dict's `kind` collides with `'tool-return'`. Workers predating this
    # variant cannot decode it, but those payloads already failed to round-trip there; ordinary
    # results deliberately retain the legacy `tool_return` shape for rolling upgrades.
    _content_field: ClassVar[str] = 'result'

    result: ToolReturnContent
    _: KW_ONLY
    kind: Literal['tool_content_result'] = 'tool_content_result'


CallToolResult = Annotated[
    _ApprovalRequired
    | _CallDeferred
    | _ModelRetry
    | _ValidationError
    | _ToolReturn
    | _ToolContentResult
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
    try:
        result = await coro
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


def unwrap_tool_call_result(result: CallToolResult) -> Any:
    if isinstance(result, _ToolReturn | _ToolContentResult):
        return result.result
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
    Python values it would in-process. It validates `params.raw_tool_args` when the transport
    carried them, and `params.tool_args` otherwise.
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
    context = unit_validation_context(params.ctx)
    if params.raw_tool_args is not None:
        args = _validate_raw_tool_args(tool.args_validator, params.raw_tool_args, context=context)
    else:
        args = revalidate_function_args(toolset, tool, params.tool_args, context=context)
    return ToolsetCallToolParams(params.name, tool_args=args, ctx=params.ctx, tool=tool)


def raw_tool_args_for_unit(
    toolset: FunctionToolset[Any], params: ToolsetCallToolParams, *, loaded_tool_args: dict[str, Any]
) -> str | dict[str, Any] | None:
    """The function tool call's arguments as the model sent them, when the durable unit needs them.

    The unit validates `params.tool_args` again after they crossed the boundary as JSON, which
    doesn't always give back the values the workflow validated: the dump writes serialization
    aliases, masks secrets and runs serializers. The model's own arguments are what the workflow
    validated, so validating them in the unit instead reproduces those values.

    This returns them only when all of these hold, and `None` otherwise:
    - Validating the tool's arguments runs no user code, so validating them again is a
      function of the input alone. A tool with a validator function, a custom `default_factory` or a
      post-init hook always crosses as its dump.
    - `loaded_tool_args`, which is `params.tool_args` as the unit will load them after the transport's
      JSON round trip, doesn't validate back to `params.tool_args`.
    - The model's arguments do validate to `params.tool_args`. A hook or a wrapper toolset that changed
      the arguments, in place or not, keeps the call on its dump.

    Both checks validate with pydantic-core alone: no Pydantic plugin observes them and they don't
    read the run's validation context. They compare values by exact type and every field, extra and
    private attribute, not with `==`. The first leaves out a model's `model_fields_set`, which a dump
    always fills. The second compares it too, so a hook that changed only which fields are set keeps the
    call on its dump.

    Call this workflow-side in a function-call transport's `dump`, and set the loaded value on
    [`ToolsetCallToolParams.raw_tool_args`][pydantic_ai.durable_exec.ToolsetCallToolParams.raw_tool_args]
    worker-side.
    """
    tool = params.tool
    raw_args = params.ctx._tool_call_args  # pyright: ignore[reportPrivateUsage]
    if (
        raw_args is None
        or not isinstance(tool, FunctionToolsetTool)
        or not _is_json_value(raw_args)
        # The unit validates with the tool it rebuilds from `toolset`.
        or (source := toolset.tools.get(tool.original_name or tool.tool_def.name)) is None
        or tool.args_validator is not source.function_schema.validator
        # Both checks below validate again in the workflow. Without user code in the schema, that runs
        # pydantic-core alone: no user validator, plugin or validation context sees the extra pass.
        or source.function_schema.validation_runs_user_code
    ):
        return None
    schema = source.function_schema
    try:
        if _same_value(schema.revalidate(loaded_tool_args, in_core=True), params.tool_args, fields_set=False):
            return None
    except (ValidationError, KeyError):
        pass  # The unit can't validate the dump at all: the case the model's arguments are for.
    try:
        reproduced = _validate_raw_tool_args(schema.core_validator, raw_args, context=None)
    except ValidationError:
        return None
    # A hook or wrapper toolset that changed the arguments, in place or not, makes them differ.
    return raw_args if _same_value(reproduced, params.tool_args, fields_set=True) else None


_LEAF_TYPES: frozenset[type] = frozenset(
    {
        str,
        bytes,
        bytearray,
        int,
        bool,
        type(None),
        complex,
        UUID,
        Fraction,
        PurePosixPath,
        PureWindowsPath,
        PosixPath,
        WindowsPath,
    }
)


def _same_value(a: object, b: object, *, fields_set: bool) -> bool:
    """Whether a tool can't tell `a` from `b`.

    Not `==`: the values are user types, whose `__eq__` can ignore state a hook changed, such as a
    `compare=False` field, and `1 == 1.0`. This compares exact types and every field, extra and private
    attribute of a model or dataclass instead, and a model's `model_fields_set` when `fields_set` is set.
    A type it doesn't know counts as different.
    """
    if type(a) is not type(b):
        return False
    if isinstance(a, Enum):
        return a is b
    if type(a) in _LEAF_TYPES:
        return a == b
    if (exact := _exact_leaf(a)) is not None:
        return exact == _exact_leaf(b)
    parts_a, parts_b = _parts(a, fields_set=fields_set), _parts(b, fields_set=fields_set)
    if parts_a is None or parts_b is None:
        return False
    return len(parts_a) == len(parts_b) and all(
        _same_value(x, y, fields_set=fields_set) for x, y in zip(parts_a, parts_b)
    )


def _exact_leaf(value: object) -> object:
    """A leaf whose `==` hides a difference, as a value whose `==` doesn't; `None` for anything else."""
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, Decimal):
        return value.as_tuple()
    if isinstance(value, datetime.date | datetime.time | datetime.timedelta):
        return repr(value)
    if isinstance(value, SecretStr | SecretBytes):
        secret: str | bytes = value.get_secret_value()
        return (type(secret), secret)
    return None


def _parts(value: object, *, fields_set: bool) -> list[object] | None:
    """What a container holds, in order; `None` for a type `_same_value` doesn't know."""
    if is_str_dict(value) and type(value) is dict:
        return [part for item in value.items() for part in item]
    # Exact types: a subclass instance can hold state its items don't show.
    if type(value) in (list, tuple, set, frozenset) and is_list_tuple_or_set(value):
        return sorted(value, key=repr) if isinstance(value, set | frozenset) else list(value)
    if isinstance(value, BaseModel):
        parts: list[object] = [value.__dict__, value.__pydantic_extra__, value.__pydantic_private__]
        # A dump writes every field, so comparing a dump's `model_fields_set` would send the model's arguments for
        # every call that leaves out a defaulted field, although the dump gives back every value.
        return [*parts, value.model_fields_set] if fields_set else parts
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _dataclass_parts(value)
    return None


def _dataclass_parts(value: DataclassInstance) -> list[object]:
    """A dataclass instance's field values, then the attributes in its `__dict__` that aren't fields."""
    fields = dataclasses.fields(value)
    names = {f.name for f in fields}
    # Not the fields again: comparing each field through `__dict__` too would double the comparisons at every level
    # of nesting.
    others = {name: v for name, v in getattr(value, '__dict__', {}).items() if name not in names}
    return [*(getattr(value, f.name) for f in fields), others]


def _validate_raw_tool_args(
    validator: SchemaValidator | SchemaValidatorProt, raw_args: str | dict[str, Any], *, context: Any
) -> dict[str, Any]:
    """Validate a tool call's arguments the way `ToolManager` does."""
    if isinstance(raw_args, str):
        return validator.validate_json(raw_args or '{}', context=context)
    return validator.validate_python(raw_args or {}, context=context)


def _is_json_value(value: object) -> bool:
    """Whether `value` crosses a JSON boundary unchanged."""
    if isinstance(value, str | int | None):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if is_list(value):
        return all(_is_json_value(item) for item in value)
    if is_str_dict(value):
        return all(isinstance(key, str) and _is_json_value(item) for key, item in value.items())
    return False


def revalidate_function_args(
    toolset: FunctionToolset[Any], tool: ToolsetTool[Any], tool_args: dict[str, Any], *, context: Any = None
) -> dict[str, Any]:
    """Validate a function tool's already-validated arguments again after they crossed a durable boundary as JSON."""
    if (function_schema := _validating_function_schema(toolset, tool)) is not None:
        return function_schema.revalidate(tool_args, context=context)
    return tool.args_validator.validate_python(tool_args, context=context)


def dump_json_function_args(
    toolset: FunctionToolset[Any],
    tool: ToolsetTool[Any],
    tool_args: dict[str, Any],
    *,
    by_alias: bool | None,
    round_trip: bool = False,
) -> dict[str, Any]:
    """Prepare a function tool's validated arguments to cross a durable boundary as JSON.

    A validated `Json` value is the parsed value, which the tool's schema rejects when
    `revalidate_function_args` validates it again. So each argument whose parameter takes a `Json`
    value is dumped by that parameter's schema in JSON mode, with those values as JSON strings again.
    Pass the `by_alias` and `round_trip` the engine dumps the arguments with, so the rest of the
    argument dumps as it did. Every other argument is returned as it is, so what the engine journals
    for it doesn't change.
    """
    function_schema = _validating_function_schema(toolset, tool)
    return (
        tool_args
        if function_schema is None
        else function_schema.dump_json_parameters(tool_args, by_alias=by_alias, round_trip=round_trip)
    )


def _validating_function_schema(toolset: FunctionToolset[Any], tool: ToolsetTool[Any]) -> FunctionSchema | None:
    """The function schema whose validator produced `tool`'s arguments, if `tool` is one of `toolset`'s functions."""
    if (
        isinstance(tool, FunctionToolsetTool)
        and (source := toolset.tools.get(tool.original_name or tool.tool_def.name)) is not None
        # Only the source's own validator produced arguments in the shape `revalidate` expects.
        and tool.args_validator is source.function_schema.validator
    ):
        return source.function_schema
    return None


@dataclass
class DispatchSnapshots:
    """The dispatch-time snapshots a reconstructed durable run context carries outside `RunContext`'s fields.

    `RunContext` derives these from live run state that cannot cross a process boundary, so the
    Temporal and Render contexts carry the values resolved at dispatch and read them back through
    property overrides. `dataclasses.replace` rebuilds a context from its instance
    `__dataclass_fields__` alone, so those contexts add these fields to that set whenever the
    payload carried them. Otherwise each copy made inside a durable unit, such as a tool's
    `prepare` context, would lose them. The fields are `repr=False` because `RunContext.__repr__`
    walks the same instance fields: without it, every reconstructed context would print all four snapshots.
    """

    available_tool_names: set[str] = field(repr=False)
    active_capability_ids: set[str] = field(repr=False)
    _deferred_capability_ids: set[str] = field(repr=False)
    _tool_names_by_kind: dict[str, str] = field(repr=False)


class CompactionRequestGuard(CompactionRequests):
    """Replaces the run's compaction requests inside a durable unit, where `ctx.request_compaction()` can't be supported.

    Like an enqueue, a request made inside a unit whose recorded result is replayed without re-running its code
    would be silently dropped on recovery, so it raises an explanatory `UserError` instead.
    """

    def __init__(self, message: str):
        super().__init__()
        self._message = message

    def request(self, requested: RequestedCompaction) -> None:
        raise UserError(self._message)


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


def guard_run_context(ctx: RunContext[AgentDepsT], *, unit_noun: str, container_noun: str) -> RunContext[AgentDepsT]:
    """Return a copy of `ctx` whose `enqueue()`, `request_compaction()` and `cancel()` raise, for user code in a durable unit.

    Every engine's durable units go through it: on the live context for the in-process engines
    (DBOS steps, Prefect tasks), and on the reconstructed context for Temporal activities and
    Render child tasks. Temporal skips it for the units that go through
    `TemporalDurability._tool_run_context_scope` (function and dynamic toolset activities, MCP
    tool listing): their context gets the enqueue guard in `deserialize_run_context` instead (its
    `cancel` protection is structural: the live controller is never serialized).
    """
    return replace(
        ctx,
        pending_messages=EnqueueGuard(unit_noun, container_noun),
        _compaction_requests=CompactionRequestGuard(
            compaction_request_not_supported_message(unit_noun, container_noun)
        ),
        _cancellation=CancelGuard(cancel_not_supported_message(unit_noun, container_noun)),
    )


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
        tool = ToolsetTool[AgentDepsT](
            toolset=self,
            tool_def=info.tool_def,
            max_retries=info.max_retries,
            # Only parse here; the real tool validates again inside the durable unit.
            args_validator=TOOL_SCHEMA_VALIDATOR,
        )
        if not info.has_args_validator:
            return tool
        config = self._resolve_validation_config(tool, name)
        if config is False:

            async def args_validator_func(ctx: RunContext[AgentDepsT], **args: Any) -> None:
                await validate_dynamic_tool_args(
                    self.wrapped, name, args, self._ctx_for_unit(ctx), tool_def=tool.tool_def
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
                self.wrapped, name, tool_args, self._ctx_for_unit(ctx), tool_def=tool.tool_def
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

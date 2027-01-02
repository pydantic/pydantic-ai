from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Generator, Iterable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Generic, Literal

import pydantic
import pydantic_core
from pydantic import ValidationError

from . import _run_user, _usage_attribution, _usage_reservations, _utils, messages as _messages
from ._deferred import filter_deferred_results, jsonable_validated_args
from ._deferred_capabilities import context_code_unloaded_capability_ids
from ._instrumentation import record_denied_tool_call
from ._output import (
    ObjectOutputProcessor,
    OutputSchema,
    OutputToolset,
    build_retried_tool_return,
    retried_return_from_legacy,
    run_output_process_hooks,
    run_output_validate_hooks,
)
from ._parts_manager import tool_def_ui_visibility
from ._run_context import (
    AgentDepsT,
    RunContext,
    _PermissionLayers,  # pyright: ignore[reportPrivateUsage]
    set_current_run_context,
    tool_function_scope,
)
from .concurrency import AbstractConcurrencyLimiter, get_concurrency_context
from .exceptions import (
    ApprovalRequired,
    CallDeferred,
    ModelRetry,
    SkipToolExecution,
    SkipToolValidation,
    ToolFailed,
    ToolFailedError,
    ToolRetriesExceeded,
    ToolRetryError,
    UserError,
)
from .in_flight import external_waits_apply_on_end
from .messages import (
    _TOOL_KINDS,  # pyright: ignore[reportPrivateUsage]
    ToolCallPart,
    ToolReturn,
    _shape_name,  # pyright: ignore[reportPrivateUsage]
)
from .tools import DeferredToolRequests, DeferredToolResults, ToolApproved, ToolDefinition, ToolDenied
from .toolsets.abstract import AbstractToolset, ToolsetTool
from .usage import RunUsage

if TYPE_CHECKING:
    from ._cancel import RunCancellation
    from .capabilities.abstract import AbstractCapability


ParallelExecutionMode = Literal['parallel', 'sequential', 'parallel_ordered_events']
"""How tool calls from a single model response are executed — see
[`ToolManager.parallel_execution_mode`][pydantic_ai.tool_manager.ToolManager.parallel_execution_mode]."""

_parallel_execution_mode_ctx_var: ContextVar[ParallelExecutionMode] = ContextVar(
    'parallel_execution_mode', default='parallel'
)

_sequential_run_ctx_var: ContextVar[str | None] = ContextVar('sequential_run', default=None)
"""The run ID of a run whose tool calls made here run one at a time, leaving other runs started here alone."""


@contextmanager
def run_tool_calls_sequentially(run_id: str | None) -> Generator[None]:
    """Run the tool calls the run `run_id` makes in this context one at a time, such as a tool's nested calls."""
    token = _sequential_run_ctx_var.set(run_id)
    try:
        yield
    finally:
        _sequential_run_ctx_var.reset(token)


InlineDeferredRequestsHandler = Callable[[DeferredToolRequests], Awaitable[None]]
"""Internal callback for observing a deferred call before a capability handler is asked to resolve it."""

InlineDeferredResultHandler = Callable[[DeferredToolRequests, DeferredToolResults], Awaitable[None]]
"""Internal callback for observing a deferred call that a capability resolved inline."""

ToolValidationHandler = Callable[[bool], Awaitable[None]]
"""Internal callback for observing a tool call's argument-validation result."""


def _check_tool_kinds(tools: Mapping[str, ToolsetTool[Any]]) -> None:
    """Refuse a tool whose `tool_kind` isn't defined, or whose parameters or return type don't fit its kind's shapes.

    Checked when a run collects its tools rather than on `ToolDefinition` itself, so a definition
    stored by durable execution still loads after the module defining its kind is gone.
    """
    for tool in tools.values():
        _check_tool_definition_kind(tool.tool_def)


def _check_tool_definition_kind(tool_def: ToolDefinition) -> None:
    """Refuse one tool's `tool_kind` the way `_check_tool_kinds` describes."""
    kind_id = tool_def.tool_kind
    if kind_id is None:
        return
    kind = _TOOL_KINDS.get(kind_id)
    if kind is None:
        raise UserError(
            f'Tool {tool_def.name!r} declares `tool_kind={kind_id!r}`, which is not a defined `ToolKind`. '
            'Import the module that defines the kind before running the agent.'
        )
    if kind.args is not None:
        problems = _shape_mismatch(kind.args, pydantic_core.to_json(tool_def.parameters_json_schema), 'args')
        if problems:
            raise UserError(
                f"Tool {tool_def.name!r} declares `tool_kind={kind_id!r}`, but its parameters don't fit the "
                f'arguments the kind declares ({_shape_name(kind.args)}): {"; ".join(problems)}.'
            )
    if kind.content is not None and tool_def.return_schema:
        problems = _shape_mismatch(kind.content, pydantic_core.to_json(tool_def.return_schema), 'content')
        if problems:
            raise UserError(
                f"Tool {tool_def.name!r} declares `tool_kind={kind_id!r}`, but its return type doesn't fit the "
                f'content the kind declares ({_shape_name(kind.content)}): {"; ".join(problems)}.'
            )


async def _unloaded_tool_kinds(toolset: AbstractToolset[AgentDepsT], ctx: RunContext[AgentDepsT]) -> list[str]:
    """The kinds deferred capabilities not yet loaded will offer, which only `_drop_superseded_tools` sees."""
    from .toolsets._capability_owned import CapabilityOwnedToolset

    owned: list[CapabilityOwnedToolset[AgentDepsT]] = []

    def collect(ts: AbstractToolset[AgentDepsT]) -> None:
        if isinstance(ts, CapabilityOwnedToolset):
            owned.append(ts)

    toolset.apply(collect)
    return [kind for ts in owned for kind in await ts._unloaded_tool_kinds(ctx)]  # pyright: ignore[reportPrivateUsage]


def _drop_superseded_tools(
    tools: dict[str, ToolsetTool[AgentDepsT]], unloaded_kinds: Sequence[str] = ()
) -> dict[str, ToolsetTool[AgentDepsT]]:
    """Leave out each tool whose `unless_tool_kind` names the kind of another tool that stays.

    Every collected tool counts, including deferred ones not yet revealed, so revealing a tool doesn't
    change the answer mid-run. A tool is only left out in favor of a tool that stays, so in a chain
    (A unless B's kind, B unless C's kind) C drops B and A stays. Tools that can only be resolved in
    favor of each other form a cycle; there the first tool in toolset order that is on the cycle stays,
    every tool whose kind it names steps aside, and the rest follows from that. Some cycles can't satisfy
    every rule at once (A unless B, B unless C, C unless A). There a tool is never left out without a tool
    it names staying, so the rule given up is the other one: a tool can stay beside a tool it names. The
    result is deterministic from toolset order.

    `unloaded_kinds` are the kinds of tools a deferred capability will offer once loaded. They supersede like any
    tool's kind, so a tool a deferred tool would supersede isn't offered before the load, but they are not tools:
    they are never left out and never part of the result.
    """
    unloaded = {f'\0unloaded:{i}': kind for i, kind in enumerate(unloaded_kinds)}
    suppliers = _suppliers_of_named_kinds(tools, unloaded)
    if not suppliers:
        return tools
    stays = _decide_which_tools_stay([*tools, *unloaded], suppliers)
    _restore_tools_without_a_replacement(stays, suppliers)
    return {name: tool for name, tool in tools.items() if stays[name]}


def _suppliers_of_named_kinds(
    tools: Mapping[str, ToolsetTool[AgentDepsT]], unloaded: Mapping[str, str]
) -> dict[str, list[str]]:
    """Map each tool whose `unless_tool_kind` names another tool's kind to those other tools, in toolset order."""
    names_by_kind: dict[str, list[str]] = {}
    for name, tool in tools.items():
        if (kind := tool.tool_def.tool_kind) is not None:
            names_by_kind.setdefault(kind, []).append(name)
    for name, kind in unloaded.items():
        names_by_kind.setdefault(kind, []).append(name)

    suppliers: dict[str, list[str]] = {}
    for name, tool in tools.items():
        if (unless_kind := tool.tool_def.unless_tool_kind) is not None:
            if others := [other for other in names_by_kind.get(unless_kind, ()) if other != name]:
                suppliers[name] = others
    return suppliers


def _decide_which_tools_stay(names: list[str], suppliers: Mapping[str, list[str]]) -> dict[str, bool]:
    """Decide whether each tool stays, pinning the first tool on a cycle whenever no undecided tool can be decided."""
    stays: dict[str, bool] = {name: True for name in names if name not in suppliers}
    undecided = [name for name in names if name in suppliers]
    while undecided:
        if not _decide_settled_tools(undecided, suppliers, stays):
            pinned = _first_on_a_cycle(undecided, suppliers)
            stays[pinned] = True
            # The pinned tool wins against every tool whose kind it names, so none can be kept beside it later,
            # for instance by a separate cycle that would otherwise pin one of them.
            for other in suppliers[pinned]:
                stays.setdefault(other, False)
        undecided = [name for name in undecided if name not in stays]
    return stays


def _decide_settled_tools(undecided: list[str], suppliers: Mapping[str, list[str]], stays: dict[str, bool]) -> bool:
    """Decide, in order, each undecided tool its suppliers already settle; whether any was decided."""
    progressed = False
    for name in undecided:
        if any(stays.get(other) is True for other in suppliers[name]):
            stays[name] = False
            progressed = True
        elif all(stays.get(other) is False for other in suppliers[name]):
            stays[name] = True
            progressed = True
    return progressed


def _restore_tools_without_a_replacement(stays: dict[str, bool], suppliers: Mapping[str, list[str]]) -> None:
    """Bring back each left-out tool none of whose suppliers stays.

    Keeping a tool beside one it names is only redundant, but dropping one with nothing to replace it
    loses what it does. A cycle that can't meet both rules (A unless B, B unless C, C unless A) can leave
    a tool out whose suppliers all went too. Restoring a tool only adds replacements for others, so this
    never brings back a tool that was left out for good reason.
    """
    restored = True
    while restored:
        restored = False
        for name, others in suppliers.items():
            if not stays[name] and not any(stays[other] for other in others):
                stays[name] = True
                restored = True


def _first_on_a_cycle(undecided: list[str], suppliers: Mapping[str, list[str]]) -> str:
    """The first tool in `undecided` that can reach itself through undecided suppliers.

    The loop stalls only when every undecided tool has an undecided supplier, so following them always ends
    in a cycle. Pinning a tool that merely leads into one would keep it beside the cycle member that stays,
    whose kind it names.
    """
    pending = set(undecided)
    for name in undecided:
        if _leads_back_to_itself(name, suppliers, pending):
            return name
    raise AssertionError('a stalled resolution always contains a cycle')  # pragma: no cover


def _leads_back_to_itself(name: str, suppliers: Mapping[str, list[str]], pending: set[str]) -> bool:
    """Whether following the suppliers in `pending` from `name` reaches `name` again."""
    seen: set[str] = set()
    stack = [other for other in suppliers[name] if other in pending]
    while stack:
        other = stack.pop()
        if other == name:
            return True
        if other not in seen:
            seen.add(other)
            stack.extend(supplier for supplier in suppliers[other] if supplier in pending)
    return False


@lru_cache(maxsize=256)
def _shape_mismatch(shape: Any, json_schema: bytes, payload: Literal['args', 'content']) -> tuple[str, ...]:
    """How a tool's parameters or return JSON schema fails to fit the shape its kind declares.

    Deliberately not full JSON Schema subsumption: every field the declared shape requires must be a
    required field of the tool's, and where both give a field a JSON `type`, the types must overlap. A
    return schema whose top-level type rules out the shape's is reported as such; one that isn't an
    object with properties (a union, say) isn't checked field by field. Cached per shape and serialized
    schema, as tools are collected on every step. What depends on a part of the tool's schema that can't be read,
    like a boolean subschema, isn't checked.
    """
    declared = pydantic.TypeAdapter(shape).json_schema()
    schema: dict[str, Any] = pydantic_core.from_json(json_schema)
    if payload == 'content':
        schema = _resolve_top_level_ref(schema)
        expected, actual = _json_types(declared), _json_types(schema)
        if expected and actual and expected.isdisjoint(actual):
            return (f'it returns {"/".join(sorted(actual))}, not {"/".join(sorted(expected))}',)
        if 'properties' not in schema:
            return ()
    return _field_problems(declared, schema, payload)


def _field_problems(
    declared: dict[str, Any], schema: dict[str, Any], payload: Literal['args', 'content']
) -> tuple[str, ...]:
    """Each way the fields of the tool's schema fail to fit the fields the declared shape has."""
    properties: object = schema.get('properties') or {}
    if not _utils.is_str_dict(properties):
        # A list or string that names none of the declared fields is reported as missing them all.
        if not (_utils.is_list(properties) or isinstance(properties, str)) or any(
            name in properties for name in declared.get('properties', {})
        ):
            return ()
        properties = {}
    required: list[str] = schema.get('required') or []
    # A non-zero number or `true` can't be searched for a field, so no field is reported as not required.
    if isinstance(schema.get('required') or [], (int, float)):
        required = declared.get('required', [])
    field = 'parameter' if payload == 'args' else 'field'
    owner = 'its' if payload == 'args' else "its return value's"
    return (
        *_required_field_problems(declared, properties, required, payload, field=field, owner=owner),
        *_field_type_problems(declared, properties, field=field, owner=owner),
    )


def _resolve_top_level_ref(schema: dict[str, Any]) -> dict[str, Any]:
    """The `$defs` entry a schema's top-level `$ref` points at, or the schema itself."""
    ref = schema.get('$ref')
    if isinstance(ref, str) and ref.startswith('#/$defs/'):
        defs = schema.get('$defs', {})
        if _utils.is_str_dict(defs) and _utils.is_str_dict(target := defs.get(ref.removeprefix('#/$defs/'))):
            return target
    return schema


def _required_field_problems(
    declared: dict[str, Any],
    properties: dict[str, Any],
    required: list[str],
    payload: Literal['args', 'content'],
    *,
    field: str,
    owner: str,
) -> list[str]:
    """Each field the declared shape requires that the tool's schema lacks or doesn't require."""
    problems: list[str] = []
    for name in declared.get('required', []):
        if name not in properties:
            problems.append(
                f'it has no {name!r} parameter' if payload == 'args' else f'its return value has no {name!r} field'
            )
        elif name not in required:
            problems.append(f'{owner} {name!r} {field} is not required')
    return problems


def _field_type_problems(declared: dict[str, Any], properties: dict[str, Any], *, field: str, owner: str) -> list[str]:
    """Each field both schemas type whose JSON types don't overlap."""
    problems: list[str] = []
    for name, declared_property in declared.get('properties', {}).items():
        if name in properties:
            expected, actual = _json_types(declared_property), _json_types(properties[name])
            if expected and actual and expected.isdisjoint(actual):
                problems.append(
                    f'{owner} {name!r} {field} is of type {"/".join(sorted(actual))}, not {"/".join(sorted(expected))}'
                )
    return problems


def _json_types(property_schema: object) -> set[str]:
    """The JSON types a property schema names at its top level or across a top-level `anyOf`; empty if unknown.

    An `anyOf` option without a `type` (a reference to a model, say) makes the types unknown, as does anything
    that can't be read, like a boolean subschema.
    """
    if not _utils.is_str_dict(property_schema):
        return set()
    options = property_schema.get('anyOf') or [property_schema]
    if not _utils.is_list(options):
        return set()
    types: set[str] = set()
    for option in options:
        type_ = option.get('type') if _utils.is_str_dict(option) else None
        if not type_:
            return set()
        names = [type_] if isinstance(type_, str) else type_
        if not (_utils.is_list(names) or _utils.is_str_dict(names)) or not all(isinstance(name, str) for name in names):
            return set()
        types.update(names)
    if 'number' in types:
        types.add('integer')
    return types


def _copy_args(value: Any, *, memo: dict[int, Any] | None = None) -> Any:
    """Copy the dicts, lists and tuples in tool call arguments, so a tool stage can work on its own copy of them.

    Other values are kept as they are: validated arguments can hold objects that can't be copied, or whose
    identity matters to the tool, such as a client resolved by a validator.
    """
    memo = {} if memo is None else memo
    pending: list[Any] = []

    def copied(item: Any) -> Any:
        # Exact classes only; comparing `cls` rather than narrowing `item` keeps it typed as `Any`.
        cls = item.__class__
        if cls not in (dict, list, tuple):
            return item
        if id(item) in memo:
            return memo[id(item)]
        if cls is tuple:
            # A tuple that contains itself through a list or dict is copied again while its items are: keep that copy.
            return memo.setdefault(id(item), tuple(_copy_args(v, memo=memo) for v in item))
        memo[id(item)] = shallow = item.copy()
        pending.append(shallow)
        return shallow

    result = copied(value)
    # A loop rather than recursion, as the model decides how deeply dicts and lists are nested.
    while pending:
        container = pending.pop()
        for key in container.keys() if container.__class__ is dict else range(len(container)):
            container[key] = copied(container[key])
    return result


@dataclass
class ValidatedToolCall(Generic[AgentDepsT]):
    """Result of validating a tool call's arguments (may represent success or failure).

    This separates validation from execution, allowing callers to:
    1. Know if validation passed before executing
    2. Emit accurate `args_valid` status in events
    3. Handle validation failures differently from execution failures
    """

    call: ToolCallPart
    """The original tool call part."""
    tool: ToolsetTool[AgentDepsT] | None
    """The tool definition, or None if the tool is unknown."""
    ctx: RunContext[AgentDepsT]
    """The run context for this tool call."""
    args_valid: bool
    """Whether argument validation (schema + custom validator) passed."""
    validated_args: dict[str, Any] | None = None
    """The validated arguments if validation passed, `None` otherwise.

    For regular tool calls, always a `dict[str, Any]` matching the tool schema. For
    output tool calls, this holds what the tool's `args_validator` produced — a dict
    for primitive / multi-arg outputs (e.g. `{'response': 42}`), or the model instance
    for bare `BaseModel` outputs (the dict typing is a mild lie in that case, preserved
    for consistency with regular tool calls). Output-tool semantic unwrapping happens
    inside `execute_output_tool_call` at the output hook boundary, not here.
    """
    validation_error: ToolRetryError | ToolFailedError | None = None
    """The model-visible tool result if validation failed, None otherwise."""
    deferral: CallDeferred | ApprovalRequired | None = None
    """The deferral raised during validation, if any.

    Set when the tool's `args_validator` — or a validation hook that runs once the arguments are
    valid — raises [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] or
    [`CallDeferred`][pydantic_ai.exceptions.CallDeferred]. That's a deliberate control-flow choice
    about arguments that were already valid, so `args_valid` is `True` and `validated_args` holds
    the validated arguments. `execute_tool_call` re-raises this instead of running the tool, so the
    deferral is handled exactly like one raised by the tool function itself.
    """


def _record_attempt(error: ToolRetryError, *, attempt: int | None, max_retries: int | None) -> ToolRetryError:
    """Stamp a retried tool return with the attempt the tool manager just charged for it."""
    part = error.tool_retry
    if isinstance(part, _messages.ToolReturnPart) and part.retry is not None and attempt is not None:
        part.retry = replace(part.retry, attempt=attempt, max_retries=max_retries)
    return error


_UNKNOWN_TOOL_REFUSAL_KEY = '<unknown-tool>'
"""What `ToolManager.availability_refused` holds for the run's one free refusal of an unknown tool name."""

_UNLOADED_HINT = (
    '. If the tool belongs to a capability that is not loaded yet, call `load_capability` for it first. '
    'Not loaded: {ids}.'
)


class _UnknownTool(ModelRetry):
    """A `ModelRetry` refusing a call to a tool name that doesn't exist.

    A distinct type only so the retried result can record `cause='unknown_tool'`; it reaches the
    model as an ordinary retry, exactly like the `ModelRetry` it replaced.

    `may_be_unloaded` marks a name that could belong to a capability that isn't loaded yet, whose tools aren't
    listed until it is: the first refusal of such a name is charged like an availability refusal, to nothing.
    """

    def __init__(self, message: str, *, may_be_unloaded: bool = False):
        super().__init__(message)
        self.may_be_unloaded = may_be_unloaded


_TOOL_WITHDRAWN_REFUSAL = "Tool {name!r} is no longer available, so it wasn't run."
"""What a call to a tool that history records as withdrawn gets back, in place of the tool's result."""


class _ToolUnavailable(ModelRetry):
    """A `ModelRetry` refusing a call because the tool is not available yet, or no longer.

    A distinct type only so `_make_validation_failure` can recognise it and the retried result can
    record `cause='unavailable_tool'`. It reaches the model as an ordinary retry, exactly like the
    `ModelRetry` it replaced.

    Carries the tool it refused: the refusal is raised while resolving, before the caller has
    bound the resolved tool, and the budget this failure is charged against is the tool's own
    `max_retries` — not the manager's default, which is all an unresolved name could offer. A
    withdrawn tool that has left the run's tools carries `None`, and is charged against the default.
    """

    def __init__(self, message: str, tool: ToolsetTool[Any] | None):
        super().__init__(message)
        self.tool = tool


class _ToolWithdrawn(_ToolUnavailable):
    """A `_ToolUnavailable` refusing a call to a tool that history records as withdrawn.

    Distinct so `validate_tool_call` can let a durable engine run the call as it recorded it before the refusal existed,
    when the tool is still defined (`AbstractCapability._refuses_calls_to_withdrawn_tools`).
    """


def _retry_cause(error: Exception) -> _messages.ToolRetryCause:
    """Why a tool call has to be retried, given the error that says so."""
    if isinstance(error, _UnknownTool):
        return 'unknown_tool'
    if isinstance(error, _ToolUnavailable):
        return 'unavailable_tool'
    if (
        isinstance(error, ToolRetryError)
        and isinstance(part := error.tool_retry, _messages.ToolReturnPart)
        and part.retry is not None
    ):
        return part.retry.cause
    return 'validation_error' if isinstance(error, ValidationError) else 'model_retry'


class _ValidationDeferral(Exception):
    """Internal signal that validation requested approval for or deferred the tool call.

    Raised for a deferral from the tool's `args_validator` or from a validation hook that already
    has validated arguments. Carries those arguments alongside the user's deferral so
    `validate_tool_call` can report the call as valid and re-raise the deferral at the execution
    boundary. Never escapes `ToolManager`.
    """

    def __init__(self, deferral: CallDeferred | ApprovalRequired, validated_args: dict[str, Any]):
        self.deferral = deferral
        self.validated_args = validated_args
        super().__init__()


def _refuse_gate_override(executed: ValidatedToolCall[Any]) -> None:
    """Refuse `override_args` for a gate call, as an approval the graph resumes with does.

    The handler was asked about the gated call, so its arguments can't rewrite the gate call, which names the gated
    tool too.
    """
    from .toolsets._definition_gate import gate_group_of  # the gate builds tool managers

    if executed.tool is not None and gate_group_of(executed.tool) is not None:
        raise UserError(
            "`override_args` isn't supported for a call through a gate tool: approve or deny the call as the model "
            'made it.'
        )


def _validate_hook_deferral_error(hook_name: str, error: CallDeferred | ApprovalRequired) -> UserError:
    """Build the error for a tool validation hook that deferred before the arguments were validated.

    A tool call may only be deferred once its arguments are known to be valid — whoever resolves the
    deferral is shown those arguments. Hooks that run before validation (or after it failed) have
    none, so they get this error instead; the message names the positions that do.
    """
    return UserError(
        f'`{hook_name}` raised `{type(error).__name__}`, but a tool call can only be deferred once its arguments '
        "have been validated. Raise it from `after_tool_validate`, from the tool's `args_validator`, or from "
        '`before_tool_execute` instead.'
    )


@dataclass
class ToolManager(Generic[AgentDepsT]):
    """Manages tools for an agent run step. It caches the agent run's toolset's tool definitions and handles calling tools and retries."""

    toolset: AbstractToolset[AgentDepsT]
    """The toolset that provides the tools for this run step."""
    root_capability: AbstractCapability[AgentDepsT] | None = None
    """The root capability for hook invocation."""
    ctx: RunContext[AgentDepsT] | None = None
    """The agent run context for a specific run step."""
    tools: dict[str, ToolsetTool[AgentDepsT]] | None = None
    """The cached tools for this run step. Keyed by the name the model calls the tool
    by (`tool_def.name`)."""
    failed_tools: set[str] = field(default_factory=set[str])
    """Names of tools that failed in this run step."""
    succeeded_tools: set[str] = field(default_factory=set[str])
    """Names of tools that succeeded in this run step."""
    availability_refused: set[str] = field(default_factory=set[str])
    """Names of tools that have already spent their one free availability refusal this run, and the key for the run's one free refusal of an unknown tool name.

    Kept apart from `retries` so a refusal — which is about the state of the run, not about the
    call's arguments — cannot consume the budget the tool needs for a real failure later. Spans
    the whole run rather than a step: the correction a refusal asks for takes at least one more
    step to carry out, so a per-step set would refill before it was ever read.
    """
    default_max_retries: int = 1
    """Default number of times to retry a tool"""
    resolved_capability_ids: frozenset[str] | None = None
    """Snapshot of the capability-activity set the cached `tools` were resolved against.

    Availability is an input to tool *resolution*, not just to the execution gate: a deferred
    capability only has its `prepare_tools` dispatched once it's active, so a tool set resolved
    while its owner was inactive is ungoverned by that capability's filter. Caching on `run_step`
    alone would hand that ungoverned set to a dispatch that has since become available — a
    permission filter that silently doesn't run. Comparing this against the incoming context makes
    `for_run_step` re-resolve when availability moved mid-step instead.

    Availability moves two ways within a step, and both have to be in the key: history processing
    rewrites the loaded set feeding
    [`active_capability_ids`][pydantic_ai.tools.RunContext.active_capability_ids], and dispatch
    anchors its evidence to the provider that served the response, which can see a load the
    conservative window dropped. So this snapshots the union the execution gate itself authorizes
    from, not `active_capability_ids` alone.

    `None` before the manager has been prepared for a run step.
    """
    _tool_concurrency_limiter: AbstractConcurrencyLimiter | None = None
    """Optional limiter shared by tool calls made by this agent."""
    _deferred_inner_args: dict[str, dict[str, Any]] = field(
        default_factory=dict[str, dict[str, Any]], init=False, repr=False
    )
    """The validated arguments of a call deferred inside a gate or bridge call this step, by that call's ID."""
    _withdrawn_tool_names: frozenset[str] | None = field(default=None, init=False, repr=False)
    """The tools history records as withdrawn, worked out once for the step: see `_withdrawn`.

    A definition gate's nested manager holds this set less the tools its gate offers this step: see
    `_unwithdraw`.
    """

    @classmethod
    @contextmanager
    def parallel_execution_mode(cls, mode: ParallelExecutionMode = 'parallel') -> Generator[None]:
        """Set the parallel execution mode during the context.

        Args:
            mode: The execution mode for tool calls:
                - 'parallel': Run tool calls in parallel, yielding events as they complete (default).
                - 'sequential': Run tool calls one at a time in order.
                - 'parallel_ordered_events': Run tool calls in parallel, but events are emitted in order, after all calls complete.
        """
        token = _parallel_execution_mode_ctx_var.set(mode)
        try:
            yield
        finally:
            _parallel_execution_mode_ctx_var.reset(token)

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> ToolManager[AgentDepsT]:
        """Build a new tool manager for the next run step, carrying over the retries from the current run step.

        Re-resolves within a step as well, when capability availability moved since the cached tools
        were resolved (see `resolved_capability_ids`), so a capability that became active mid-step
        still gets its `prepare_tools` say over its own tools.
        """
        resolved_capability_ids = frozenset(ctx._dispatch_active_capability_ids)  # pyright: ignore[reportPrivateUsage]
        caller_ctx = ctx
        same_step = False
        if self.ctx is not None:
            if ctx.run_step == self.ctx.run_step:
                if resolved_capability_ids == self.resolved_capability_ids:
                    return self

                # Same step, so the retry carry-over below must not run again: it increments every
                # failed tool's count, and doing that twice within one step would burn two units of
                # a tool's budget for a single failure. The step's counts stand as they are.
                same_step = True
                ctx = replace(ctx, retries=self.ctx.retries)
            else:
                retries = {
                    tool_name: count
                    for tool_name, count in self.ctx.retries.items()
                    if tool_name not in self.succeeded_tools
                }
                retries.update(
                    {
                        failed_tool_name: self.ctx.retries.get(failed_tool_name, 0) + 1
                        for failed_tool_name in self.failed_tools
                    }
                )
                ctx = replace(ctx, retries=retries)

        # `AbstractToolset.for_run_step` marks a step boundary, not a re-resolution: `DynamicToolset`
        # exits and re-enters its inner toolset there, re-running the factory and discarding whatever
        # state the entered toolset held. Within a step we reuse the already-transitioned instance and
        # only re-run `get_tools`, which is what re-runs `prepare_tools`.
        toolset = self.toolset if same_step else await self.toolset.for_run_step(ctx)

        tools = await toolset.get_tools(ctx)
        _check_tool_kinds(tools)
        tools = _drop_superseded_tools(tools, await _unloaded_tool_kinds(toolset, ctx))
        new_tm = self.__class__(
            toolset=toolset,
            root_capability=self.root_capability,
            ctx=ctx,
            tools=tools,
            default_max_retries=self.default_max_retries,
            availability_refused=self.availability_refused,
            resolved_capability_ids=resolved_capability_ids,
            # Per-step accumulators: they belong to the step being rebuilt, and dropping them would
            # under-count the retries the next step's carry-over derives from them.
            failed_tools=self.failed_tools if same_step else set[str](),
            succeeded_tools=self.succeeded_tools if same_step else set[str](),
            _tool_concurrency_limiter=self._tool_concurrency_limiter,
        )
        # Make the prepared ToolManager accessible from RunContext so that
        # wrapper toolsets (e.g. CodeModeToolset) can dispatch tool calls
        # through the standard validation/execution path. The caller's context gets it too: it is
        # the one the step's instructions are rendered with, and `ctx` is a copy from the second step on.
        ctx.tool_manager = new_tm
        caller_ctx.tool_manager = new_tm
        self._release_context()
        return new_tm

    def _release_context(self) -> None:
        if self.ctx is not None and self.ctx.tool_manager is self:
            # Keep contexts retained by tools or hooks intact while breaking the manager's cycle.
            self.ctx = replace(self.ctx, tool_manager=None)

    @property
    def tool_defs(self) -> list[ToolDefinition]:
        """The tool definitions for the tools in this tool manager."""
        if self.tools is None:
            raise ValueError('ToolManager has not been prepared for a run step yet')  # pragma: no cover

        return [tool.tool_def for tool in self.tools.values()]

    def get_parallel_execution_mode(self) -> ParallelExecutionMode:
        """Get the run-scoped parallel execution mode set via [`parallel_execution_mode`][pydantic_ai.tool_manager.ToolManager.parallel_execution_mode].

        Per-tool `sequential=True` barriers are applied separately during execution and don't
        affect this run-scoped mode: a single barrier tool no longer forces the whole batch
        serial (the v1 behavior). Use `parallel_execution_mode('sequential')` to opt the entire
        run into serial execution.
        """
        sequential_run = _sequential_run_ctx_var.get()
        if sequential_run is not None and self.ctx is not None and sequential_run == self.ctx.run_id:
            return 'sequential'
        return _parallel_execution_mode_ctx_var.get()

    def acquire_tool_call_capacity(self, tool_name: str) -> AbstractAsyncContextManager[None]:
        """Hold one of the run's `max_tool_concurrency` slots for a tool call while the returned context is open.

        Every executor of the run's tool calls (the agent graph and a realtime session) enters it around each call.
        The limiter sees the call as `tool:<tool_name>`, or `tool:unknown` for a name the model made up, so a waiting
        span never carries arbitrary model output. Without a limit, the context does nothing.
        """
        source = f'tool:{tool_name}' if self.get_tool_def(tool_name) is not None else 'tool:unknown'
        return get_concurrency_context(self._tool_concurrency_limiter, source)

    def is_sequential(self, call: ToolCallPart) -> bool:
        """Whether a tool call must run as a barrier (`sequential=True`), executing alone.

        Tools emitted before a barrier complete first; the barrier runs by itself; tools emitted
        after it start only once it finishes. Other tools parallelize around it.
        """
        tool_def = self.get_tool_def(call.tool_name)
        return tool_def is not None and tool_def.sequential

    def get_tool_def(self, name: str) -> ToolDefinition | None:
        """Get the tool definition for a given tool name, or `None` if the tool is unknown."""
        if self.tools is None:
            raise ValueError('ToolManager has not been prepared for a run step yet')  # pragma: no cover
        tool = self.tools.get(name)
        return tool.tool_def if tool is not None else None

    def _check_max_retries(self, name: str, max_retries: int, error: Exception) -> int:
        """Raise `ToolRetriesExceeded` if the tool has exceeded its max retries, else return the attempt.

        The attempt is 1-based: the retry this failure makes, on the count `max_retries` limits.
        """
        assert self.ctx is not None
        retries = self.ctx.retries.get(name, 0)
        # `>=` rather than `==` so a negative budget raises immediately instead of looping forever
        # (the count starts at 0 and only ever grows, so it would never equal a negative target).
        if retries >= max_retries:
            raise ToolRetriesExceeded(
                f'Tool {name!r} exceeded max retries count of {max_retries}. Consider raising the retry '
                'limit, or see the docs on tool retries: https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#tool-retries',
                tool_name=name,
                max_retries=max_retries,
                last_cause=_retry_cause(error),
            ) from error
        return retries + 1

    @staticmethod
    def _wrap_error_as_retry(
        name: str,
        call: ToolCallPart,
        error: ValidationError | ModelRetry,
        *,
        attempt: int | None,
        max_retries: int | None,
    ) -> ToolRetryError:
        """Convert a ValidationError or ModelRetry to a ToolRetryError with a retried `ToolReturnPart`.

        Its cause comes from `_retry_cause`, as `ToolRetriesExceeded.last_cause` does, so the two agree.
        """
        return _record_attempt(
            ToolRetryError(
                build_retried_tool_return(
                    error,
                    tool_name=name,
                    tool_call_id=call.tool_call_id,
                    tool_kind=call.tool_kind,
                    ui_visibility=call.ui_visibility,
                    cause=_retry_cause(error),
                )
            ),
            attempt=attempt,
            max_retries=max_retries,
        )

    @staticmethod
    def _wrap_error_as_failed(name: str, call: ToolCallPart, error: ToolFailed) -> ToolFailedError:
        """Convert a ToolFailed to a ToolFailedError with a failed ToolReturnPart."""
        m = _messages.ToolReturnPart(
            tool_name=name,
            content=error.message,
            tool_call_id=call.tool_call_id,
            tool_kind=call.tool_kind,
            ui_visibility=call.ui_visibility,
            outcome='failed',
        )
        return ToolFailedError(m)

    def _build_tool_context(
        self,
        call: ToolCallPart,
        tool: ToolsetTool[AgentDepsT],
        *,
        allow_partial: bool,
        approved: bool = False,
        metadata: Any = None,
    ) -> RunContext[AgentDepsT]:
        """Build the execution context for a tool call."""
        assert self.ctx is not None
        return replace(
            self.ctx,
            # The manager executing the call, not the one carried by `self.ctx`: a wrapper that
            # dispatches hidden tools through its own nested `ToolManager` (e.g. a sandbox's
            # `run_code`) inherits a `ctx` whose manager only knows the model-visible tools, and
            # `RunContext.emit` resolves a tool's owning capability through `tool_manager.tools`.
            tool_manager=self,
            tool_name=call.tool_name,
            _dispatched_tool_name=call.tool_name,
            _dispatched_capability=(
                None if tool.tool_def.capability_id is None else self.ctx.capabilities.get(tool.tool_def.capability_id)
            ),
            tool_call_id=call.tool_call_id,
            _tool_call=call,
            retry=self.ctx.retries.get(call.tool_name, 0),
            max_retries=tool.max_retries,
            tool_call_approved=approved,
            tool_call_metadata=metadata,
            # Who answered an approval is for that call alone, not the calls a wrapper (`run_code`) dispatches inside it.
            _answered_by=None,
            # Each call's own: a layer `Permissions` sets for one call must not reach another's units.
            _permission_layers=_PermissionLayers(),
            partial_output=allow_partial,
        )

    async def _validate_tool_args(
        self,
        call: ToolCallPart,
        tool: ToolsetTool[AgentDepsT],
        ctx: RunContext[AgentDepsT],
        *,
        allow_partial: bool,
        args_override: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate tool arguments using Pydantic schema and custom args_validator_func.

        Returns:
            The validated arguments as a dictionary.

        Raises:
            ValidationError: If argument validation fails.
            ModelRetry: If argument validation fails with a retry request.
            _ValidationDeferral: If the custom validator requested approval or deferred the call.
        """
        raw_args = args_override if args_override is not None else call.args
        pyd_allow_partial = 'trailing-strings' if allow_partial else 'off'
        validator = tool.args_validator
        if isinstance(raw_args, str):
            args_dict = validator.validate_json(
                raw_args or '{}', allow_partial=pyd_allow_partial, context=ctx.validation_context
            )
        else:
            args_dict = validator.validate_python(
                _copy_args(raw_args or {}), allow_partial=pyd_allow_partial, context=ctx.validation_context
            )

        # An approval hook may defer a gate tool call before dispatch. Only ask about a valid gated call.
        from .toolsets._definition_gate import gate_group_of  # the gate builds tool managers

        if not allow_partial and (group := gate_group_of(tool)) is not None:
            group.parse_call(args_dict)

        if tool.args_validator_func is not None:
            try:
                result = tool.args_validator_func(ctx, **args_dict)
                if inspect.isawaitable(result):
                    await result
            except (CallDeferred, ApprovalRequired) as e:
                # Control flow, not a validation error: the arguments are valid and the validator
                # deliberately chose to request approval or defer. Carry the validated arguments
                # out with the deferral so `validate_tool_call` can report the call as valid.
                raise _ValidationDeferral(e, args_dict) from e

        return args_dict

    async def _run_validate_hooks(
        self,
        call: ToolCallPart,
        tool: ToolsetTool[AgentDepsT],
        ctx: RunContext[AgentDepsT],
        *,
        allow_partial: bool,
    ) -> dict[str, Any]:
        """Run validation with `wrap_tool_validate` around the complete validation lifecycle."""
        cap = self.root_capability
        handler_validated_args: dict[str, Any] | None = None

        # Output tools are internal — they don't fire user-facing tool hooks, matching how
        # `WrapperToolset` and `prepare_tools` exclude them.
        if cap is not None and tool.tool_def.kind != 'output':
            tool_def = tool.tool_def

            async def lifecycle(args: str | dict[str, Any]) -> dict[str, Any]:
                nonlocal handler_validated_args
                handler_validated_args = None
                validated_args = await self._run_validation_lifecycle(
                    cap, ctx, call, tool, args, allow_partial=allow_partial
                )
                # A wrap deferral is valid only after its most recent handler call completed.
                handler_validated_args = validated_args
                return validated_args

            try:
                validated_args = await cap.wrap_tool_validate(
                    ctx,
                    call=call,
                    tool_def=tool_def,
                    args=_copy_args(call.args if call.args is not None else {}),
                    handler=lifecycle,
                )
            except (CallDeferred, ApprovalRequired) as e:
                if handler_validated_args is None:
                    raise _validate_hook_deferral_error('wrap_tool_validate', e) from e
                raise _ValidationDeferral(e, handler_validated_args) from e
        else:
            validated_args = await self._validate_tool_args(
                call,
                tool,
                ctx,
                allow_partial=allow_partial,
                args_override=call.args if call.args is not None else {},
            )

        return validated_args

    async def _run_validation_lifecycle(
        self,
        cap: AbstractCapability[AgentDepsT],
        ctx: RunContext[AgentDepsT],
        call: ToolCallPart,
        tool: ToolsetTool[AgentDepsT],
        args: str | dict[str, Any],
        *,
        allow_partial: bool,
    ) -> dict[str, Any]:
        """Run `before_tool_validate`, validation with `on_tool_validate_error`, then `after_tool_validate`."""
        tool_def = tool.tool_def
        try:
            raw_args = await cap.before_tool_validate(ctx, call=call, tool_def=tool_def, args=args)
        except (CallDeferred, ApprovalRequired) as e:
            raise _validate_hook_deferral_error('before_tool_validate', e) from e

        deferral: _ValidationDeferral | None = None
        try:
            validated_args = await self._validate_tool_args(
                call, tool, ctx, allow_partial=allow_partial, args_override=raw_args
            )
        except _ValidationDeferral as e:
            # Hold validator deferrals until the policy gate has accepted the validated args.
            deferral = e
            validated_args = e.validated_args
        except (ValidationError, ModelRetry) as e:
            try:
                validated_args = await cap.on_tool_validate_error(
                    ctx, call=call, tool_def=tool_def, args=raw_args, error=e
                )
            except (CallDeferred, ApprovalRequired) as hook_deferral:
                raise _validate_hook_deferral_error('on_tool_validate_error', hook_deferral) from hook_deferral

        try:
            validated_args = await cap.after_tool_validate(ctx, call=call, tool_def=tool_def, args=validated_args)
        except (CallDeferred, ApprovalRequired) as e:
            raise _ValidationDeferral(e, validated_args) from e

        if deferral is not None:
            raise _ValidationDeferral(deferral.deferral, validated_args) from deferral
        return validated_args

    async def _run_execute_hooks(
        self,
        validated: ValidatedToolCall[AgentDepsT],
        *,
        usage: RunUsage,
        wrap_validation_errors: bool = True,
    ) -> Any:
        """Run execution with `wrap_tool_execute` around the complete execution lifecycle."""
        assert validated.tool is not None
        assert validated.validated_args is not None

        cap = self.root_capability
        call = validated.call
        ctx = validated.ctx

        # Execution works on its own copy of the validated arguments.
        args = _copy_args(validated.validated_args)

        async def do_execute(args: dict[str, Any]) -> Any:
            # Read via `__dict__`, like `RunContext.cancel()`: the controller never crosses a durable boundary.
            cancellation: RunCancellation | None = ctx.__dict__.get('_cancellation')
            if cancellation is not None:
                await cancellation.deliver_requested()
            # Execute with potentially modified args
            modified_validated = replace(validated, validated_args=args)
            return await self._raw_execute(
                modified_validated, usage=usage, wrap_validation_errors=wrap_validation_errors
            )

        # Output tools are internal — they don't fire user-facing tool hooks, matching how
        # `WrapperToolset` and `prepare_tools` exclude them.
        if cap is not None and validated.tool.tool_def.kind != 'output':
            tool_def = validated.tool.tool_def

            async def lifecycle(args: dict[str, Any]) -> Any:
                return await self._run_execution_lifecycle(cap, ctx, call, tool_def, args, do_execute)

            try:
                tool_result = await cap.wrap_tool_execute(
                    ctx, call=call, tool_def=tool_def, args=args, handler=lifecycle
                )
            except (ValidationError, ModelRetry) as e:
                # Hook raised ValidationError or ModelRetry (e.g. before/after_tool_execute
                # doing additional Pydantic validation on args/result) — convert to
                # ToolRetryError for retry handling, unless the caller asked for raw errors.
                if not wrap_validation_errors:
                    raise
                name = call.tool_name
                max_retries = validated.tool.max_retries
                attempt = self._check_max_retries(name, max_retries, e)
                self.failed_tools.add(name)
                raise self._wrap_error_as_retry(name, call, e, attempt=attempt, max_retries=max_retries) from e
            except ToolFailed as e:
                if not wrap_validation_errors:
                    raise
                raise self._wrap_error_as_failed(call.tool_name, call, e) from e
        else:
            tool_result = await do_execute(args)

        return tool_result

    async def _run_execution_lifecycle(
        self,
        cap: AbstractCapability[AgentDepsT],
        ctx: RunContext[AgentDepsT],
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        execute: Callable[[dict[str, Any]], Awaitable[Any]],
    ) -> Any:
        """Run `before_tool_execute`, execution with `on_tool_execute_error`, then `after_tool_execute`."""
        args = await cap.before_tool_execute(ctx, call=call, tool_def=tool_def, args=args)

        try:
            tool_result = await execute(args)
        except (SkipToolExecution, CallDeferred, ApprovalRequired, ToolRetryError, ToolFailedError):
            raise  # Control flow, not errors
        except (ToolFailed, ModelRetry):
            raise  # Propagate to outer handler
        except Exception as e:
            tool_result = await cap.on_tool_execute_error(ctx, call=call, tool_def=tool_def, args=args, error=e)

        return await cap.after_tool_execute(ctx, call=call, tool_def=tool_def, args=args, result=tool_result)

    def _with_tool_kind_and_visibility(self, call: ToolCallPart, *, approved: bool) -> ToolCallPart:
        """Give a call its tool's `tool_kind` and `ui_visibility` when it lacks them, promoted to the typed part registered for it.

        Calls the model issues are promoted and stamped from the same `ToolDefinition` before they get here;
        this covers calls a dispatcher builds itself, like code mode's sandboxed calls, and calls rebuilt from
        history that lost their stamp, like a UI client's, so hooks, deferred-call handlers and the call's return
        see the same part however the tool was called. An approved call was shown to the user to approve, so a
        `'private'` one is `'redacted'`, as it was from the moment it deferred.
        """
        if self.tools is None or (tool := self.tools.get(call.tool_name)) is None:
            return call
        tool_def = tool.tool_def
        if (
            call.ui_visibility is None
            and (visibility := tool_def_ui_visibility(tool_def, approved=approved)) is not None
        ):
            call = replace(call, ui_visibility=visibility)
        if call.tool_kind is None and (kind := tool_def.tool_kind) is not None:
            call = ToolCallPart.narrow_type(call, tool_kind=kind)
        return call

    def _resolve_tool(self, call: ToolCallPart) -> tuple[str, ToolsetTool[AgentDepsT]]:
        """Resolve tool name to ResolvedTool, raising ModelRetry for unknown or unavailable tools."""
        if self.tools is None or self.ctx is None:
            raise ValueError('ToolManager has not been prepared for a run step yet')  # pragma: no cover

        name = call.tool_name
        tool = self.tools.get(name)
        if tool is not None and (unavailable := self._unavailable_reason(tool.tool_def)) is not None:
            raise _ToolUnavailable(unavailable, tool)
        self._refuse_if_withdrawn(name, tool)
        if tool is None:
            # Name only what the model can call this turn, the same `is_tool_available` gate the unavailable-tool
            # check applies, so a name that tool search or `load_capability` has yet to reveal stays out of
            # this message.
            available = sorted(n for n, t in self.tools.items() if self.ctx.is_tool_available(t.tool_def))
            if available:
                msg = f'Available tools: {", ".join(f"{n!r}" for n in available)}'
            elif self.tools:
                msg = 'No tools are available yet: search for the tools you need.'
            else:
                msg = 'No tools available.'
            unloaded = self._unloaded_capability_ids()
            if unloaded:
                msg += _UNLOADED_HINT.format(ids=', '.join(f'{capability_id!r}' for capability_id in unloaded))
            raise _UnknownTool(f'Unknown tool name: {name!r}. {msg}', may_be_unloaded=bool(unloaded))
        return name, tool

    async def _resolve_called_tool(self, call: ToolCallPart) -> tuple[str, ToolsetTool[AgentDepsT]]:
        """`_resolve_tool`, except that a still-defined withdrawn tool resolves where the root capability says the run recorded calling it."""
        try:
            return self._resolve_tool(call)
        except _ToolWithdrawn as e:
            # Asked only for a tool that's still defined, so a durable engine probes its patch marker only where the
            # refusal is new: a call to a tool that's gone was never run.
            if e.tool is None or self.root_capability is None or self.ctx is None:
                raise
            if await self.root_capability._refuses_calls_to_withdrawn_tools(self.ctx):  # pyright: ignore[reportPrivateUsage]
                raise
            return call.tool_name, e.tool

    def _refuse_if_withdrawn(self, name: str, tool: ToolsetTool[AgentDepsT] | None) -> None:
        """Raise `_ToolWithdrawn` if history records `name` as withdrawn.

        Checked whether or not the tool is still defined: the model was told it was withdrawn, so a call to it is
        refused even where a `before_model_request` hook only left it out of the request. An output tool is never
        recorded as withdrawn, so it isn't checked. A definition gate's nested manager excludes the tools its
        gate offers this step from its withdrawn set, so a call through the gate to one of those tools is not
        refused here.
        """
        if name not in self._withdrawn():
            return
        if tool is not None and (isinstance(tool.toolset, OutputToolset) or self._relocates_tools()):
            return
        raise _ToolWithdrawn(_TOOL_WITHDRAWN_REFUSAL.format(name=name), tool)

    def _relocates_tools(self) -> bool:
        """Whether the run's capabilities move its tools behind their own: see `_relocates_tools`."""
        # Imported here: `capabilities.abstract` imports this module.
        from .capabilities.abstract import _relocates_tools  # pyright: ignore[reportPrivateUsage]

        root = self.root_capability
        return root is not None and _relocates_tools(root)

    def _withdrawn(self) -> frozenset[str]:
        """The tools history records as withdrawn, worked out once per step: what history holds of them only changes between steps."""
        if self._withdrawn_tool_names is None:
            assert self.ctx is not None
            # Imported here: `_tool_search` imports the toolsets that import this module.
            from .toolsets._tool_search import removed_tool_names

            self._withdrawn_tool_names = frozenset(removed_tool_names(self.ctx.messages))
        return self._withdrawn_tool_names

    def _unwithdraw(self, offered: Iterable[str]) -> None:
        """Drop `offered` from this manager's withdrawn set, keeping every other withdrawn tool refused.

        For a definition gate's nested manager: a tool in the gate's catalog is offered this step, so leaving
        the native list earlier isn't a withdrawal once it is back behind the gate, as a tool moved behind
        another tool stays callable through it (see `_relocates_tools` in `capabilities.abstract`).
        """
        self._withdrawn_tool_names = self._withdrawn() - frozenset(offered)

    def _unloaded_capability_ids(self) -> list[str]:
        """The deferred capabilities that aren't loaded yet. Their tools aren't listed, so an unknown name may be theirs."""
        assert self.ctx is not None
        return sorted(
            capability_id
            for capability_id, capability in self.ctx.capabilities.items()
            if capability.defer_loading is True and capability_id not in self.ctx.active_capability_ids
        )

    def _unavailable_reason(self, tool_def: ToolDefinition) -> str | None:
        """Why this tool cannot be called yet, or `None` when it is available.

        A deferred tool is callable only once the model has been shown it. The message says *not
        available yet* rather than "unknown tool" so the model searches or loads again instead of
        concluding the tool does not exist — and the resulting search/load exchange restores the
        history that justifies the call, which is what keeps a compacted history coherent.

        Both requirements apply to a capability-owned tool: an active capability is what makes
        its tools *eligible* to be shown, not proof that any of them were. An always-on capability
        can own search-gated tools, and loading a deferred one reveals its tools through the same
        availability delta everything else uses — so discovery stays the single answer to "has the
        model seen this?".
        """
        assert self.ctx is not None
        if self.ctx.is_tool_available(tool_def):
            return None
        # `is_tool_available` makes the decision, so introspection and execution cannot disagree;
        # the rest only picks which way to point the model. An inactive capability is named
        # because loading it is the action to take — searching would not help until it is active.
        if (capability_id := tool_def.capability_id) is not None and (
            capability_id not in self.ctx.active_capability_ids
        ):
            if context_code_unloaded_capability_ids(self.ctx).get(capability_id) is False:
                return (
                    f'Tool {tool_def.name!r} is not available: its capability {capability_id!r} was unloaded '
                    'and is no longer available.'
                )
            return (
                f'Tool {tool_def.name!r} is not available yet: it belongs to capability '
                f'{capability_id!r}. Call `load_capability` for it first, then call the tool again '
                "once you've read the capability's instructions."
            )
        return (
            f'Tool {tool_def.name!r} is not available yet: search for it first, then call it again '
            "once you've seen its schema."
        )

    def _make_validation_success(
        self,
        call: ToolCallPart,
        tool: ToolsetTool[AgentDepsT] | None,
        ctx: RunContext[AgentDepsT],
        validated_args: dict[str, Any] | None,
    ) -> ValidatedToolCall[AgentDepsT]:
        """Build a successful `ValidatedToolCall`. Counterpart to `_make_validation_failure`."""
        return ValidatedToolCall(
            call=call,
            tool=tool,
            ctx=ctx,
            args_valid=True,
            validated_args=validated_args,
            validation_error=None,
        )

    def _make_validation_failure(
        self,
        name: str,
        call: ToolCallPart,
        tool: ToolsetTool[AgentDepsT] | None,
        ctx: RunContext[AgentDepsT],
        error: ToolRetryError | ValidationError | ModelRetry,
    ) -> ValidatedToolCall[AgentDepsT]:
        """Handle validation failure: check retries, mark failed, wrap error.

        Only called when wrapping is requested (`wrap_validation_errors=True`); when
        False (streaming, or sandboxed callers that want raw errors), the caller lets
        the exception propagate without going through this helper.
        """
        max_retries = tool.max_retries if tool is not None else self.default_max_retries
        cause = (
            error.__cause__ if isinstance(error, ToolRetryError) and isinstance(error.__cause__, Exception) else error
        )
        # An availability refusal is not a mistake about *this* tool's arguments — it says the run
        # is not in a state where the tool can be called, and names the step that fixes it. The
        # first one per tool is free: charging it would make a single act of model disobedience
        # fatal on the default budget of 1, defeating a message written to be acted on, and would
        # leave the tool with nothing left when it is later called properly and fails for real.
        # Later refusals of the same tool charge normally, so a model that never takes the
        # correction still ends the run.
        #
        # An unknown name is one free refusal for the whole run, not one per name, so a model can't keep a run going
        # on fresh invalid names; and with no retries to spend, nothing is free.
        refusal_key = _UNKNOWN_TOOL_REFUSAL_KEY if isinstance(error, _UnknownTool) else name
        attempt: int | None = None
        if (
            isinstance(error, _ToolUnavailable)
            or (isinstance(error, _UnknownTool) and error.may_be_unloaded and max_retries > 0)
        ) and refusal_key not in self.availability_refused:
            self.availability_refused.add(refusal_key)
        else:
            attempt = self._check_max_retries(name, max_retries, cause)
            self.failed_tools.add(name)
        charged_max_retries = max_retries if attempt is not None else None
        validation_error = (
            _record_attempt(error, attempt=attempt, max_retries=charged_max_retries)
            if isinstance(error, ToolRetryError)
            else self._wrap_error_as_retry(name, call, error, attempt=attempt, max_retries=charged_max_retries)
        )
        return ValidatedToolCall(
            call=call,
            tool=tool,
            ctx=ctx,
            args_valid=False,
            validated_args=None,
            validation_error=validation_error,
        )

    async def _ask_gate_catalog_patch(
        self, tool: ToolsetTool[AgentDepsT], ctx: RunContext[AgentDepsT], validated_args: dict[str, Any]
    ) -> None:
        """Ask a gate tool's catalog patch for a validated call, before any call task starts.

        Upfront validation is serial, so the first ask lands at the same point of every run and cannot race
        another durable unit. The final arguments are what count, including args a hook skipped validation
        for or repaired, so `tool_name` is read only when it is a `str`.
        """
        from .toolsets._definition_gate import ask_gate_catalog_patch  # the gate builds tool managers

        tool_name = validated_args.get('tool_name')
        if isinstance(tool_name, str):
            await ask_gate_catalog_patch(tool, ctx, tool_name, self._withdrawn)

    async def validate_tool_call(
        self,
        call: ToolCallPart,
        *,
        approved: bool = False,
        metadata: Any = None,
        wrap_validation_errors: bool = True,
    ) -> ValidatedToolCall[AgentDepsT]:
        """Validate tool arguments without executing the tool.

        This method validates arguments BEFORE the tool is executed, allowing the caller to:
        1. Emit `FunctionToolCallEvent` / `OutputToolCallEvent` with accurate `args_valid` status
        2. Handle validation failures differently from execution failures
        3. Decide whether to execute or defer based on validation result

        A tool call can be deferred during validation by raising
        [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] or
        [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] — but only once its arguments are known
        to be valid, which the caller is shown. That means the tool's `args_validator`,
        `after_tool_validate`, or `wrap_tool_validate` after its handler has returned; the same
        exception raised before validation has run raises a `UserError` naming the alternatives.
        An external tool's call is executed outside the run, so `ApprovalRequired` for one raises a
        `UserError` too.

        A permitted deferral is control flow rather than a validation failure: the returned
        `ValidatedToolCall` has `args_valid=True` and carries the exception on
        [`deferral`][pydantic_ai.tool_manager.ValidatedToolCall.deferral], which `execute_tool_call`
        raises in place of running the tool, so callers handle deferrals in one place.

        Args:
            call: The tool call part to validate.
            approved: Whether the tool call has been approved.
            metadata: Additional metadata from DeferredToolResults.metadata.
            wrap_validation_errors: If True (default), wrap `ValidationError` / `ModelRetry`
                as `ToolRetryError` on the returned `ValidatedToolCall.validation_error`,
                count the call against the retry budget, and add it to `failed_tools`.
                `ToolFailed` is wrapped as `ToolFailedError` without consuming the retry
                budget. If False, propagate the raw exception and leave retry-budget state
                untouched — useful for nested callers (e.g. sandboxed tool dispatch) where
                validation failures shouldn't consume the agent's retry budget and the raw
                exception is what the caller wants to surface.

        Returns:
            ValidatedToolCall with validation results, ready for execution via execute_tool_call().
        """
        assert self.ctx is not None
        ctx = self.ctx
        tool: ToolsetTool[AgentDepsT] | None = None
        call = self._with_tool_kind_and_visibility(call, approved=approved)

        try:
            _name, tool = await self._resolve_called_tool(call)
            ctx = self._build_tool_context(call, tool, allow_partial=False, approved=approved, metadata=metadata)
            # The tool call's own context, so the validate hooks, the tool's `args_validator` and code they call
            # without a `RunContext` find the call they belong to, as in the execute phase.
            with set_current_run_context(ctx):
                validated_args = await self._run_validate_hooks(call, tool, ctx, allow_partial=False)
            await self._ask_gate_catalog_patch(tool, ctx, validated_args)
            return self._make_validation_success(call, tool, ctx, validated_args)
        except SkipToolValidation as e:
            assert tool is not None
            # Hook asked us to skip validation entirely; accept the args it provided.
            await self._ask_gate_catalog_patch(tool, ctx, e.validated_args)
            return self._make_validation_success(call, tool, ctx, e.validated_args)
        except _ValidationDeferral as e:
            assert tool is not None
            if isinstance(e.deferral, ApprovalRequired) and tool.tool_def.kind == 'external':
                # Filing this call with the other external calls would hand it to their executor
                # unapproved, and an approved external call can't be resumed (`execute_tool_call`).
                raise UserError(
                    f'`ApprovalRequired` was raised while validating a call to external tool {call.tool_name!r}, '
                    'but an external tool call is executed outside the agent run, so the run cannot approve it. '
                    'Raise `CallDeferred` instead to pass `metadata` to the code that executes the call, '
                    'and approve it there.'
                ) from e.deferral
            # The `args_validator` requested approval or deferred the call. The arguments passed
            # validation, so this is not a failure: the call is reported valid (no retry budget
            # consumed, no `on_tool_validate_error`) and the deferral is carried on the result for
            # `execute_tool_call` to raise, which routes it into the same deferred-call handling as
            # a deferral raised by the tool function.
            await self._ask_gate_catalog_patch(tool, ctx, e.validated_args)
            return await self._validation_deferral_result(
                call, tool, ctx, e, approved=approved, wrap_validation_errors=wrap_validation_errors
            )
        except (ValidationError, ModelRetry) as e:
            if not wrap_validation_errors:
                raise
            if isinstance(e, _ToolUnavailable):
                # Raised during resolution, so `tool` above was never bound — but the tool exists
                # and its own `max_retries` is the budget this refusal belongs to. Only a name that
                # resolves to nothing falls back to the manager's default.
                tool = e.tool
            return self._make_validation_failure(call.tool_name, call, tool, ctx, e)
        except ToolFailed as e:
            if not wrap_validation_errors:
                raise
            return ValidatedToolCall(
                call=call,
                tool=tool,
                ctx=ctx,
                args_valid=False,
                validated_args=None,
                validation_error=self._wrap_error_as_failed(call.tool_name, call, e),
            )

    async def _validation_deferral_result(
        self,
        call: ToolCallPart,
        tool: ToolsetTool[AgentDepsT],
        ctx: RunContext[AgentDepsT],
        deferral: _ValidationDeferral,
        *,
        approved: bool,
        wrap_validation_errors: bool,
    ) -> ValidatedToolCall[AgentDepsT]:
        """The valid, deferred call, or, for a bridge call whose server call fails its own validation, that failure.

        An approval is then never asked for a server call that would fail its own validation, and is asked about the
        arguments the server tool will run with.
        """
        deferred = replace(
            self._make_validation_success(call, tool, ctx, deferral.validated_args), deferral=deferral.deferral
        )
        from .toolsets._definition_gate import validate_gated_call  # the gate builds tool managers

        if (
            approved
            or (server_args_call := validate_gated_call(tool, deferral.validated_args, ctx, call.tool_call_id)) is None
        ):
            return deferred
        try:
            server_args = await server_args_call
        except (ValidationError, ModelRetry) as e:
            if not wrap_validation_errors:
                raise
            return self._make_validation_failure(call.tool_name, call, tool, ctx, e)
        self._deferred_inner_args[call.tool_call_id] = jsonable_validated_args(server_args)
        return deferred

    async def execute_tool_call(
        self,
        validated: ValidatedToolCall[AgentDepsT],
        *,
        wrap_validation_errors: bool = True,
    ) -> Any:
        """Execute a validated tool call via capability hooks.

        The Instrumentation capability (if present) creates trace spans via its
        wrap_tool_execute hook.

        Args:
            validated: The validation result from validate_tool_call().
            wrap_validation_errors: If True (default), `ModelRetry` raised by the tool
                body or by execute-stage capability hooks (`before_tool_execute`,
                `after_tool_execute`, `wrap_tool_execute`) is wrapped as `ToolRetryError`
                after counting against the retry budget. If False, the raw
                `ModelRetry` / `ValidationError` propagates and retry-budget state is
                left untouched.

        Returns:
            The tool result if validation passed and execution succeeded.

        Raises:
            ToolRetryError: If validation failed with a retry prompt or the tool raised
                `ModelRetry`. Only when `wrap_validation_errors=True`.
            ToolFailedError: If validation failed with `ToolFailed`, or the tool raised
                `ToolFailed`. Only when `wrap_validation_errors=True`.
            ModelRetry / ValidationError / ToolFailed: When `wrap_validation_errors=False`.
            CallDeferred / ApprovalRequired: If the tool's `args_validator` deferred the call
                (see [`ValidatedToolCall.deferral`][pydantic_ai.tool_manager.ValidatedToolCall.deferral])
                or the tool function raised one of these itself. The tool is not executed in the
                former case.
            RuntimeError: If trying to execute an external tool.
        """
        if self.ctx is None:
            raise ValueError('ToolManager has not been prepared for a run step yet')  # pragma: no cover

        try:
            return await self._execute_tool_call_impl(
                validated, usage=self.ctx.usage, wrap_validation_errors=wrap_validation_errors
            )
        except (ApprovalRequired, CallDeferred):
            # A hook deferred a bridge call before its server call ran: retry one that would fail its own validation.
            await self._retry_invalid_deferred_bridge_call(validated, wrap_validation_errors=wrap_validation_errors)
            raise

    async def _retry_invalid_deferred_bridge_call(
        self, validated: ValidatedToolCall[AgentDepsT], *, wrap_validation_errors: bool
    ) -> None:
        """Validate the server call of a deferred bridge call that didn't run, recording its arguments for approval.

        Raises:
            ToolRetryError: The server call's validation failed. Only when `wrap_validation_errors=True`.
            ModelRetry / ValidationError: When `wrap_validation_errors=False`.
        """
        call, tool = validated.call, validated.tool
        if (
            tool is None
            or validated.ctx.tool_call_approved
            or call.tool_call_id in self._deferred_inner_args
            or validated.validated_args is None
        ):
            return
        from .toolsets._definition_gate import validate_gated_call  # the gate builds tool managers

        if (
            server_args_call := validate_gated_call(tool, validated.validated_args, validated.ctx, call.tool_call_id)
        ) is None:
            return
        try:
            server_args = await server_args_call
        except (ValidationError, ModelRetry) as e:
            if not wrap_validation_errors:
                raise
            attempt = self._check_max_retries(call.tool_name, tool.max_retries, e)
            self.failed_tools.add(call.tool_name)
            raise self._wrap_error_as_retry(
                call.tool_name, call, e, attempt=attempt, max_retries=tool.max_retries
            ) from e
        self._deferred_inner_args[call.tool_call_id] = jsonable_validated_args(server_args)

    async def after_tool_execute(
        self, validated: ValidatedToolCall[AgentDepsT], result: Any, *, wrap_validation_errors: bool = True
    ) -> Any:
        """Pass a result the tool didn't return itself through the `after_tool_execute` hooks, as if it had.

        Used for the answer to a question the tool deferred with `CallDeferred(kind='question')`, when a
        `handle_deferred_tool_calls` hook answers it during the run, so result guards (redaction,
        blocking, scanning) see the answer as they would see one the tool waited for itself.

        Raises:
            ToolRetryError: A hook raised `ModelRetry` or a `ValidationError`. Only when `wrap_validation_errors=True`.
            ToolFailedError: A hook raised `ToolFailed`. Only when `wrap_validation_errors=True`.
            ModelRetry / ValidationError / ToolFailed: When `wrap_validation_errors=False`, as raised by the hook.
        """
        cap = self.root_capability
        # Deferred calls are only answered during a run by `handle_deferred_tool_calls` hooks on this capability.
        assert cap is not None, 'after_tool_execute requires root_capability'
        assert validated.tool is not None
        assert validated.validated_args is not None
        call = validated.call
        try:
            return await cap.after_tool_execute(
                validated.ctx, call=call, tool_def=validated.tool.tool_def, args=validated.validated_args, result=result
            )
        except (ValidationError, ModelRetry) as e:
            if not wrap_validation_errors:
                raise
            name = call.tool_name
            max_retries = validated.tool.max_retries
            attempt = self._check_max_retries(name, max_retries, e)
            self.failed_tools.add(name)
            raise self._wrap_error_as_retry(name, call, e, attempt=attempt, max_retries=max_retries) from e
        except ToolFailed as e:
            if not wrap_validation_errors:
                raise
            raise self._wrap_error_as_failed(call.tool_name, call, e) from e

    # --- Output tool methods (output hooks, no tool hooks) ---

    def _resolve_output_tool(
        self, call: ToolCallPart, *, allow_partial: bool
    ) -> tuple[str, ToolsetTool[AgentDepsT], RunContext[AgentDepsT], ObjectOutputProcessor[Any]]:
        """Resolve the name, tool, run context and output processor that an output tool call is validated with."""
        # Output tool names are pre-classified by _classify_tool_calls, so _resolve_tool
        # should never fail here. The assert documents this invariant.
        name, tool = self._resolve_tool(call)
        assert isinstance(tool.toolset, OutputToolset), f'Expected output tool, got {type(tool.toolset).__name__}'
        ctx = self._build_tool_context(call, tool, allow_partial=allow_partial)
        return name, tool, ctx, tool.toolset.processors[name]

    def _output_tool_call_args_valid(self, call: ToolCallPart) -> bool:
        """Whether an output tool call's arguments pass the output processor's own validation.

        Only the processor's `hook_validate` runs. The capabilities' output validate hooks (`before_output_validate`,
        `wrap_output_validate`, `after_output_validate`) that `validate_output_tool_call` wraps around it are skipped,
        so a hook that repairs or rejects the arguments isn't taken into account. No output function or output
        validator runs either, and no retry is counted or failed tool recorded.
        """
        try:
            _name, _tool, ctx, processor = self._resolve_output_tool(call, allow_partial=False)
            processor.hook_validate(call.args if call.args is not None else {}, run_context=ctx)
        except (ValidationError, ModelRetry):
            return False
        return True

    async def validate_output_tool_call(
        self,
        call: ToolCallPart,
        *,
        schema: OutputSchema[Any],
        allow_partial: bool = False,
        wrap_validation_errors: bool = True,
    ) -> ValidatedToolCall[AgentDepsT]:
        """Validate output tool args through output validate hooks (skipping tool hooks).

        Output tools use output hooks for validation instead of tool hooks. The Pydantic
        schema validation is used as the inner handler wrapped by output validate hooks.

        `schema` is the run's output schema; it's forwarded to
        [`OutputContext`][pydantic_ai.output.OutputContext] so hooks can see the full shape
        of what the schema accepts.

        Raises:
            UnexpectedModelBehavior: If max retries exceeded.
        """
        assert self.ctx is not None
        name, tool, ctx, processor = self._resolve_output_tool(call, allow_partial=allow_partial)
        output_context = processor.get_output_context(schema, mode='tool', tool_call=call, tool_def=tool.tool_def)

        # Output hooks see the semantic value (what the model was asked to produce), not the
        # internal dict-wrapped form. This differs from tool call validation hooks, which see
        # `dict[str, Any]` tool args — the schema contract the model satisfies.
        # `processor.hook_validate` runs Pydantic validation and unwraps; output tools are
        # always `ObjectOutputProcessor` (never union), so the opaque state is always `None`.
        async def do_validate(args: str | dict[str, Any]) -> Any:
            semantic, _state = processor.hook_validate(args, run_context=ctx, allow_partial=allow_partial)
            return semantic

        cap = self.root_capability
        assert cap is not None, 'validate_output_tool_call requires root_capability'

        try:
            raw_args: str | dict[str, Any] = _copy_args(call.args if call.args is not None else {})
            semantic_value = await run_output_validate_hooks(
                cap,
                run_context=ctx,
                output_context=output_context,
                output=raw_args,
                do_validate=do_validate,
                allow_partial=allow_partial,
                wrap_validation_errors=wrap_validation_errors,
            )
            # Rewrap the (possibly hook-modified) semantic value into the dict shape that
            # matches the tool's schema — `ValidatedToolCall.validated_args` is the
            # schema-contract form, consistent with regular tool calls. The semantic
            # unwrap happens again in `execute_output_tool_call` at the output hook boundary.
            # No unwrap key → `validated_args` holds the validated object itself (e.g. a
            # `BaseModel` instance); typed as `dict[str, Any] | None` for consistency with
            # tool calls, matching pre-refactor behavior.
            if (k := processor.hook_unwrap_key) is not None:
                validated_args: dict[str, Any] | None = {k: semantic_value}
            else:
                validated_args = semantic_value
            return self._make_validation_success(call, tool, ctx, validated_args)
        except (ToolRetryError, ValidationError, ModelRetry) as e:
            if not wrap_validation_errors:
                raise
            return self._make_validation_failure(name, call, tool, ctx, e)

    async def execute_output_tool_call(
        self,
        validated: ValidatedToolCall[AgentDepsT],
        *,
        schema: OutputSchema[Any],
        wrap_validation_errors: bool = True,
    ) -> Any:
        """Execute output tool through output process hooks (skipping tool hooks).

        Output validators run inside process hooks (inside wrap_output_process), ensuring
        the complete output pipeline is wrapped. Validators see the global output retry
        context (from self.ctx), not the per-tool context, matching the text output path.

        `schema` is the run's output schema; it's forwarded to
        [`OutputContext`][pydantic_ai.output.OutputContext] so hooks can see the full shape
        of what the schema accepts.

        Raises:
            ToolRetryError: If execution or output validation fails.
            UnexpectedModelBehavior: If max retries exceeded.
        """
        assert validated.args_valid
        assert validated.tool is not None
        # validated_args may be None for `output_type=int | None` (legitimate semantic value),
        # so we rely on args_valid above rather than asserting validated_args is not None
        assert self.ctx is not None

        name = validated.call.tool_name
        toolset = validated.tool.toolset
        assert isinstance(toolset, OutputToolset)

        tool = validated.tool
        processor = toolset.processors[name]
        output_context = processor.get_output_context(
            schema, mode='tool', tool_call=validated.call, tool_def=tool.tool_def
        )

        # Unwrap the dict-shaped `validated_args` back to the semantic value that output hooks
        # see. Inverse of the rewrap in `validate_output_tool_call`. For `BaseModel` outputs,
        # `validated_args` already holds the instance (no unwrap key), so this is a passthrough.
        if (k := processor.hook_unwrap_key) is not None:
            assert isinstance(validated.validated_args, dict)
            semantic_value: Any = validated.validated_args[k]
        else:
            semantic_value = validated.validated_args

        # Output validators see the *global* output-retry budget (`max_output_retries`), so the same
        # validator stays consistent across the text path and across multiple `ToolOutput`s. Output
        # functions, by contrast, see the *per-tool* `tool.max_retries` (the post-https://github.com/pydantic/pydantic-ai/issues/4687 override) on
        # `validated.ctx`. Termination on the tool path checks `retries[name] >= tool.max_retries`
        # (see `_check_max_retries` below), so when `ToolOutput(max_retries=N)` exceeds
        # `max_output_retries`, the validator's `ctx.last_attempt` can fire before the run actually
        # terminates. Tracked in https://github.com/pydantic/pydantic-ai/issues/5238 — revisiting cleanly needs broader thought about
        # `ctx.retry`/`ctx.retries[name]` semantics and is intentionally out of scope here.
        assert toolset.max_retries is not None
        validator_ctx = replace(validated.ctx, retry=self.ctx.retry, max_retries=toolset.max_retries)

        async def do_process(output: Any) -> Any:
            # `processor.hook_execute` re-wraps the semantic value into the dict shape
            # `processor.call()` expects, then runs the output function (if any).
            # Output tools are always `ObjectOutputProcessor` (never union), so `state` is `None`.
            try:
                result = await processor.hook_execute(
                    output, None, run_context=validated.ctx, wrap_validation_errors=False
                )
            except ModelRetry:
                # When wrap_validation_errors=True, run_output_process_hooks below wraps
                # ModelRetry as ToolRetryError (caught by the outer handler for retry tracking).
                # When False (streaming, see result.py:validate_response_output), ModelRetry
                # must propagate unwrapped so the streaming handler can catch it.
                raise
            # Output validators run inside do_process so wrap_output_process wraps the
            # complete pipeline. Validators use wrap_validation_errors=False — the outer
            # run_output_process_hooks handles wrapping ModelRetry as ToolRetryError.
            for validator in toolset.output_validators:
                result = await validator.validate(result, validator_ctx)
            return result

        cap = self.root_capability
        assert cap is not None, 'execute_output_tool_call requires root_capability'
        try:
            result = await run_output_process_hooks(
                cap,
                run_context=validated.ctx,
                output_context=output_context,
                output=semantic_value,
                do_process=do_process,
                wrap_validation_errors=wrap_validation_errors,
            )
        except ToolRetryError as e:
            cause = e.__cause__ if isinstance(e.__cause__, Exception) else e
            attempt = self._check_max_retries(name, tool.max_retries, cause)
            self.failed_tools.add(name)
            raise _record_attempt(e, attempt=attempt, max_retries=tool.max_retries)

        # Gated like `failed_tools` above: raw-mode (streaming) callers leave retry-budget state untouched.
        if wrap_validation_errors:
            self.succeeded_tools.add(name)
        return result

    async def handle_output_tool_call(
        self,
        call: ToolCallPart,
        *,
        schema: OutputSchema[Any],
        allow_partial: bool = False,
        wrap_validation_errors: bool = True,
    ) -> Any:
        """Handle an output tool call using output hooks (not tool hooks).

        Convenience method combining validate_output_tool_call and execute_output_tool_call.
        Used by the streaming path in result.py.
        """
        validated = await self.validate_output_tool_call(
            call,
            schema=schema,
            allow_partial=allow_partial,
            wrap_validation_errors=wrap_validation_errors,
        )
        # The only caller (`result.py`) passes `wrap_validation_errors=False`, so validation errors are raised above.
        if not validated.args_valid:  # pragma: no cover
            assert validated.validation_error is not None
            raise validated.validation_error
        return await self.execute_output_tool_call(
            validated,
            schema=schema,
            wrap_validation_errors=wrap_validation_errors,
        )

    async def _execute_tool_call_impl(
        self,
        validated: ValidatedToolCall[AgentDepsT],
        *,
        usage: RunUsage,
        wrap_validation_errors: bool = True,
    ) -> Any:
        """Execute a validated tool call without tracing, with capability hooks.

        `wrap_validation_errors` here only governs errors raised *during* execution
        (tool body or execute-stage hooks). A `ValidatedToolCall` that already failed
        validation carries a pre-wrapped `ToolRetryError`; raw-mode callers get raw
        errors at the `validate_tool_call(wrap_validation_errors=False)` boundary.

        A `ValidatedToolCall` carrying a `deferral` (its `args_validator` requested approval or
        deferred the call) re-raises that exception here without executing the tool.

        Raises ToolRetryError if validation previously failed with a retry prompt or the
        tool raises ModelRetry (when `wrap_validation_errors=True`). Raises ToolFailedError
        if validation previously failed with ToolFailed or the tool raises ToolFailed.
        When False, ModelRetry / ToolFailed from the tool body or hooks propagates raw.
        Raises UnexpectedModelBehavior if max retries exceeded.
        """
        if validated.deferral is not None:
            # The `args_validator` requested approval or deferred the call, so the tool must not run.
            # Raising here (instead of at validation time) means a validate-stage deferral takes the
            # same path as one raised by the tool function: callers collect it into the run's
            # `DeferredToolRequests` or resolve it inline via a `HandleDeferredToolCalls` handler.
            raise validated.deferral

        # Asserts narrow types for pyright; invariants guaranteed by ValidatedToolCall construction
        if not validated.args_valid:
            assert validated.validation_error is not None
            raise validated.validation_error

        assert validated.tool is not None
        assert validated.validated_args is not None

        if validated.tool.tool_def.kind == 'external':
            raise RuntimeError('External tools cannot be called')

        try:
            # The tool call's own context, so the execute hooks, the tool and code they call without a
            # `RunContext` find the call they belong to.
            with set_current_run_context(validated.ctx):
                tool_result = await self._run_execute_hooks(
                    validated, usage=usage, wrap_validation_errors=wrap_validation_errors
                )
        except SkipToolExecution as e:
            _usage_attribution.record_tool_call(usage)
            _usage_reservations.release_counted_tool_call(validated.call)
            tool_result = e.result
            # Only a call that ran can make the output it submitted the final result.
            # Only a `RunContext` built outside an agent run has no submitter.
            if (submitter := validated.ctx._live_output_submitter) is not None:  # pyright: ignore[reportPrivateUsage]  # pragma: no branch
                submitter.discard_submission(validated.call.tool_call_id)

        # Only record success when wrapping is requested, mirroring the `failed_tools` gating:
        # raw-mode callers (e.g. sandboxed dispatch) leave retry-budget state untouched, so a
        # nested success must not reset the tool's carried retry count in the next run step.
        if wrap_validation_errors:
            self.succeeded_tools.add(validated.call.tool_name)
        return tool_result

    async def _raw_execute(
        self,
        validated: ValidatedToolCall[AgentDepsT],
        *,
        usage: RunUsage,
        wrap_validation_errors: bool = True,
    ) -> Any:
        """Execute a validated tool call without hooks or tracing."""
        assert validated.tool is not None
        assert validated.validated_args is not None

        name = validated.call.tool_name

        run_state = validated.ctx._run_state  # pyright: ignore[reportPrivateUsage]
        try:
            # The call works on its own copies of `tool_access='copy'` capability state, as it would inside a durable
            # unit, and writes back what it changed when it finishes. The user is bound per call, so a run a tool
            # starts inherits the run the call belongs to, whichever task or interleaved run is driving. A run it
            # starts isn't asked about by this run's `resolve_model_settings`, whichever toolset runs it.
            with (
                run_state.tool_call_scope() if run_state is not None else nullcontext(),
                _run_user.bind_user_id(validated.ctx.user_id),
                tool_function_scope(),
            ):
                tool_result = await self.toolset.call_tool(
                    name,
                    validated.validated_args,
                    validated.ctx,
                    validated.tool,
                )
        except ToolFailed as e:
            if not wrap_validation_errors:
                raise
            raise self._wrap_error_as_failed(name, validated.call, e) from e
        except ModelRetry as e:
            if not wrap_validation_errors:
                raise
            max_retries = validated.tool.max_retries
            attempt = self._check_max_retries(name, max_retries, e)
            self.failed_tools.add(name)
            raise self._wrap_error_as_retry(name, validated.call, e, attempt=attempt, max_retries=max_retries) from e

        _usage_attribution.record_tool_call(usage)
        _usage_reservations.release_counted_tool_call(validated.call)

        return tool_result

    async def handle_call(
        self,
        call: ToolCallPart,
        *,
        approved: bool = False,
        metadata: Any = None,
        wrap_validation_errors: bool = True,
        on_deferred_requests: InlineDeferredRequestsHandler | None = None,
        on_inline_deferred: InlineDeferredResultHandler | None = None,
        on_validate: ToolValidationHandler | None = None,
    ) -> ToolDenied | ToolReturn[Any] | Any:
        """Handle a tool call by validating the arguments, calling the tool, and handling retries.

        This is a convenience method that combines validate_tool_call() and execute_tool_call().

        If the tool or its `args_validator` raises
        [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] or
        [`CallDeferred`][pydantic_ai.exceptions.CallDeferred], the capability handler
        (if any) is invoked to resolve it inline; otherwise the exception propagates.

        Args:
            call: The tool call part to handle.
            approved: Whether the tool call has been approved.
            metadata: Additional metadata from DeferredToolResults.metadata.
            wrap_validation_errors: If True (default), validation failures surface as
                `ToolRetryError` (after counting against the retry budget) or
                `ToolFailedError` (without consuming the retry budget). If False, the
                raw `ValidationError` / `ModelRetry` / `ToolFailed` propagates and
                retry-budget state is left untouched — useful for nested callers (e.g.
                sandboxed tool dispatch) where the call shouldn't consume the agent's
                retry budget and the raw exception is what the caller wants to surface.
            on_deferred_requests: Internal callback invoked with a deferred call's requests before the
                capability handler is asked to resolve it.
            on_inline_deferred: Internal callback invoked when a capability resolves a deferred call inline.
            on_validate: Internal callback invoked with the argument-validation outcome before execution.

        Returns:
            The tool's return value on success — possibly a [`ToolReturn`][pydantic_ai.messages.ToolReturn]
            wrapper if the tool or handler supplied one.

            A [`ToolDenied`][pydantic_ai.tools.ToolDenied] instance if a
            [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls]
            handler denied the call. **Callers must `isinstance`-check the result**
            before treating it as a successful tool return — `ToolDenied` is *not* a
            valid tool result and the message string alone is indistinguishable from
            a real return value. Surfacing the denial (e.g. recording
            `ToolReturnPart(outcome='denied')` in message history, or raising inside
            a sandbox) is the caller's responsibility.

        Raises:
            ToolRetryError: The handler requested a retry, or the (re-)executed tool
                raised `ModelRetry`. Only when `wrap_validation_errors=True`.
            ValidationError / ModelRetry: When `wrap_validation_errors=False` and the
                arguments fail validation or a hook raises `ModelRetry`.
            CallDeferred / ApprovalRequired: No handler resolved the call, or the
                approved tool re-raised a deferral.
        """
        call = self._with_tool_kind_and_visibility(call, approved=approved)
        try:
            validated = await self.validate_tool_call(
                call,
                approved=approved,
                metadata=metadata,
                wrap_validation_errors=wrap_validation_errors,
            )
        except BaseException:
            # Any exceptional exit, not just the retry-budget `UnexpectedModelBehavior`: a realtime
            # session blocks on this callback to learn the call's fate, so a hook raising something
            # unexpected would strand it forever. Max-retries callers always pass `on_validate`.
            if on_validate is not None:  # pragma: no branch
                await on_validate(False)
            raise
        if on_validate is not None:
            await on_validate(validated.args_valid)
        # A tool can be deferred *declaratively* through `ToolDefinition.kind` — `requires_approval=True`
        # makes it `'unapproved'`, an external tool `'external'` — as well as by raising. The graph
        # pipeline classifies by kind *before* it executes anything (`_tool_execution._collect_deferred_calls`),
        # so such a tool never runs unresolved. This method executes first and reacts to what was raised,
        # so without the same classification a `requires_approval=True` tool would simply run: approval
        # silently skipped, and a `HandleDeferredToolCalls` handler never consulted. Read the kind off the
        # shared `ToolDefinition.defer` so the two paths can't drift apart again.
        #
        # Invalid arguments still take the execution path, which raises the validation error as a retry —
        # matching the graph, which only collects a deferred call once its arguments validate. A deferral
        # already raised during validation carries the caller's metadata, so it stays with the path below.
        try:
            if (
                validated.args_valid
                and validated.deferral is None
                and (deferred_tool := validated.tool) is not None
                and deferred_tool.tool_def.defer
                # Approval grants consent, not a result from an external executor.
                and (not approved or deferred_tool.tool_def.kind == 'external')
            ):
                # Convert the *declarative* deferral into the raised one, right where every caller
                # passes, so the single resolution path below handles both forms identically and a
                # future caller inherits the gate for free.
                raise CallDeferred() if deferred_tool.tool_def.kind == 'external' else ApprovalRequired()
            return await self.execute_tool_call(validated, wrap_validation_errors=wrap_validation_errors)
        except (CallDeferred, ApprovalRequired) as exc:
            return await self._resolve_single_deferred(
                call,
                exc,
                executed=validated,
                wrap_validation_errors=wrap_validation_errors,
                on_deferred_requests=on_deferred_requests,
                on_inline_deferred=on_inline_deferred,
            )

    async def resolve_deferred_tool_calls(
        self,
        requests: DeferredToolRequests,
        *,
        bridged_calls: Sequence[ToolCallPart] = (),
    ) -> DeferredToolResults | None:
        """Invoke the capability handler to resolve deferred tool calls.

        Args:
            requests: The deferred tool requests to resolve.
            bridged_calls: The calls of gate tools that `requests` asks about as the calls they make. The handler's
                context resolves those gated tools by name, as it resolves any other tool asked about.

        Returns:
            `DeferredToolResults` with results for some or all calls, or `None` if
            no handler is available or the handler declined to handle the requests.
        """
        if self.root_capability is None or self.ctx is None:
            return None

        # A handler that waits for an external event in a durable run applies the run's in-flight work's `on_end`.
        # Read via `__dict__`, like `RunContext.in_flight`: the registry never crosses a durable boundary.
        with external_waits_apply_on_end(self.ctx.__dict__.get('_in_flight'), self.ctx):
            results = await self.root_capability.handle_deferred_tool_calls(
                self._resolving_context(bridged_calls), requests=requests
            )
        return filter_deferred_results(requests, results) if results is not None else None

    def _resolving_context(self, bridged_calls: Sequence[ToolCallPart]) -> RunContext[AgentDepsT]:
        """The run context a deferred-call handler gets, whose tool manager also lists the gated tools.

        A handler that selects tools by name, such as `ApprovalReviewer`, then resolves a gated tool it's asked about
        as it would natively. Gated tool names don't clash with other tools': listing the tools rejects that.
        """
        assert self.ctx is not None
        if not bridged_calls or self.tools is None:
            return self.ctx
        from .toolsets._definition_gate import gated_tool  # the gate builds tool managers

        server_tools: dict[str, ToolsetTool[AgentDepsT]] = {}
        for call in bridged_calls:
            tool = self.tools.get(call.tool_name)
            if tool is not None and (named := gated_tool(call, tool)) is not None:
                server_tools[named[0]] = named[1]
        if not server_tools:
            return self.ctx
        view = copy(self)
        view.tools = {**self.tools, **server_tools}
        view.ctx = replace(self.ctx, tool_manager=view)
        return view.ctx

    async def _project_bridge_requests(
        self, requests: DeferredToolRequests, executed: ValidatedToolCall[AgentDepsT]
    ) -> DeferredToolRequests:
        """`requests` for a deferred bridge call asked about as the server call it makes, as the graph asks about it."""
        call, tool = executed.call, executed.tool
        from .toolsets._definition_gate import gate_group_of, project_gated_call  # the gate builds tool managers

        if tool is None or gate_group_of(tool) is None:
            return requests
        projected, server_args = project_gated_call(call, tool, self._deferred_inner_args.get(call.tool_call_id))
        return replace(
            requests,
            approvals=[projected] if requests.approvals else [],
            calls=[projected] if requests.calls else [],
            validated_args={call.tool_call_id: server_args},
        )

    async def _resolve_single_deferred(
        self,
        call: ToolCallPart,
        exc: CallDeferred | ApprovalRequired,
        *,
        executed: ValidatedToolCall[AgentDepsT],
        wrap_validation_errors: bool = True,
        on_deferred_requests: InlineDeferredRequestsHandler | None = None,
        on_inline_deferred: InlineDeferredResultHandler | None = None,
    ) -> ToolDenied | ToolReturn[Any] | Any:
        """Resolve a single deferred tool call inline using the capability handler.

        `executed` is the validated call whose execution raised `exc`: the request carries its validated
        arguments, and the answer to a question the tool raised itself passes the tool's `after_tool_execute`
        hooks, as the graph path's does.

        Dispatches the handler's result for `call` on the same set of
        [`DeferredToolResult`][pydantic_ai.tools.DeferredToolResult] variants as the
        batch path in `_agent_graph._call_tool`, but returns a raw tool-like value
        (what the tool "would have returned") rather than a message-history part.

        NOTE: keep the dispatch branches here in sync with
        [`_call_tool`][pydantic_ai._agent_graph._call_tool] — both paths must accept the
        full [`DeferredToolResult`][pydantic_ai.tools.DeferredToolResult] surface.

        `wrap_validation_errors` is forwarded to the post-approval re-validation and
        re-execution so callers passing `False` (e.g. sandboxed dispatch) keep the
        same raw-error contract through deferred-tool resolution. Handler-constructed
        retry signals (`ModelRetry` / `RetryPromptPart` returned by the handler) still
        surface as `ToolRetryError` regardless — those are handler outputs, not
        exceptions raised by validation or the tool body.

        Returns:
            For approved calls, the raw tool return (possibly a `ToolReturn` wrapper).
            For external-call results, the value the handler supplied verbatim (plain
            value or `ToolReturn`).
            For denied calls, the [`ToolDenied`][pydantic_ai.tools.ToolDenied] instance
            from the handler — callers must `isinstance`-check before treating the
            return value as a successful tool result.

        Raises:
            ToolRetryError: Handler requested a retry via `ModelRetry` or `RetryPromptPart`,
                or the approved tool re-raised `ModelRetry` (only when
                `wrap_validation_errors=True`).
            ToolFailedError: Handler reported a failure via `ToolFailed`, or the approved
                tool raised `ToolFailed` (only when `wrap_validation_errors=True`).
            ValidationError / ModelRetry / ToolFailed: When `wrap_validation_errors=False` and the
                approved tool's re-validation fails or its body raises `ModelRetry` or `ToolFailed`.
            CallDeferred / ApprovalRequired: Handler couldn't resolve the call, or the
                approved tool re-raised a deferral.
        """
        requests = DeferredToolRequests(
            approvals=[call] if isinstance(exc, ApprovalRequired) else [],
            calls=[call] if isinstance(exc, CallDeferred) else [],
            metadata={call.tool_call_id: exc.metadata} if exc.metadata else {},
            validated_args={call.tool_call_id: jsonable_validated_args(executed.validated_args)},
            _kinds={call.tool_call_id: 'question'} if isinstance(exc, CallDeferred) and exc.kind == 'question' else {},
        )
        requests = await self._project_bridge_requests(requests, executed)
        if on_deferred_requests is not None:
            # Before the handler, as the graph emits `DeferredToolRequestsEvent`: a handler may take a
            # while (e.g. awaiting a person), and the caller can surface the pending request meanwhile.
            await on_deferred_requests(requests)
        deferred_results = await self.resolve_deferred_tool_calls(requests, bridged_calls=[call])
        if deferred_results is None:
            raise exc

        # Normalize via to_tool_call_results(): bool → ToolApproved/ToolDenied,
        # plain external values → ToolReturn(value).
        tool_call_result = deferred_results.to_tool_call_results().get(call.tool_call_id)
        if tool_call_result is None:
            raise exc

        if on_inline_deferred is not None:
            await on_inline_deferred(requests, deferred_results)

        if isinstance(tool_call_result, ToolDenied):
            record_denied_tool_call(executed.ctx, call)
            # Surface the denial as a return value, not an exception. Callers must
            # `isinstance`-check the result of `handle_call` to distinguish a denial
            # from a successful tool return.
            return tool_call_result
        if isinstance(tool_call_result, ToolFailed):
            if not wrap_validation_errors:
                raise tool_call_result
            raise self._wrap_error_as_failed(call.tool_name, call, tool_call_result)
        if isinstance(tool_call_result, ToolApproved):
            validate_call = call
            if tool_call_result.override_args is not None:
                _refuse_gate_override(executed)
                validate_call = replace(call, args=tool_call_result.override_args)
            call_metadata = deferred_results.metadata.get(call.tool_call_id)
            validated = await self.validate_tool_call(
                validate_call,
                approved=True,
                metadata=call_metadata,
                wrap_validation_errors=wrap_validation_errors,
            )
            if (answered_by := deferred_results.answered_by.get(call.tool_call_id)) is not None:
                # Carried on the call's context for its `execute_tool` span, as on the graph's batch path.
                validated = replace(validated, ctx=replace(validated.ctx, _answered_by=answered_by))
            return await self.execute_tool_call(validated, wrap_validation_errors=wrap_validation_errors)
        if isinstance(tool_call_result, ModelRetry):
            raise ToolRetryError(
                build_retried_tool_return(
                    tool_call_result,
                    tool_name=call.tool_name,
                    tool_call_id=call.tool_call_id,
                    tool_kind=call.tool_kind,
                    ui_visibility=call.ui_visibility,
                )
            )
        # TODO(v3): remove `RetryPromptPart`
        if isinstance(tool_call_result, _messages.RetryPromptPart):  # pyright: ignore[reportDeprecated]
            raise ToolRetryError(
                retried_return_from_legacy(
                    tool_call_result,
                    tool_name=call.tool_name,
                    tool_call_id=call.tool_call_id,
                    tool_kind=call.tool_kind,
                    ui_visibility=call.ui_visibility,
                )
            )
        # Must be a ToolReturn (the only remaining DeferredToolResult variant). Return
        # the handler's original value verbatim so handle_call's contract — "what the
        # tool would have returned" — is preserved for plain-vs-wrapped inputs.
        return await self._answer_question(
            executed, exc, deferred_results.calls[call.tool_call_id], wrap_validation_errors=wrap_validation_errors
        )

    async def _answer_question(
        self,
        executed: ValidatedToolCall[AgentDepsT],
        exc: CallDeferred | ApprovalRequired,
        answer: Any,
        *,
        wrap_validation_errors: bool,
    ) -> Any:
        """Pass the answer to a question the tool raised while executing through its `after_tool_execute` hooks.

        Other results, and a question an `args_validator` raised before the tool ran, are returned as given.
        """
        if executed.deferral is not None or not isinstance(exc, CallDeferred) or exc.kind != 'question':
            return answer
        return await self.after_tool_execute(executed, answer, wrap_validation_errors=wrap_validation_errors)

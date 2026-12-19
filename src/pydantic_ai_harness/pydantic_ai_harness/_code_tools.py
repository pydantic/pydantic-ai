"""Tool plumbing shared by the code execution capabilities (`CodeMode` and `IPythonCodeMode`).

Kept free of any sandbox or kernel dependency, so each capability's optional extra stays its own.
"""

from __future__ import annotations

import builtins
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeAlias

from pydantic_ai import ToolDefinition
from pydantic_ai._tool_execution import NestedCallContent, NestedCallSegment
from pydantic_ai.capabilities import AbstractCapability, WrapperCapability
from pydantic_ai.computer_use import COMPUTER_KIND
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, UsageLimitExceeded, UserError
from pydantic_ai.function_signature import FunctionSignature, _to_python_identifier  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.messages import (
    ToolCallPart,
    ToolPartKind,
    ToolReturn,
    ToolReturnPart,
    UserContent,
    is_multi_modal_content,
)
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDenied, ToolUIVisibility
from pydantic_ai.toolsets._mcp_bridge import bridge_tool_of
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_ai.workspaces import WorkspaceUnavailableError
from pydantic_ai_harness._plan_mode_kinds import EXIT_PLAN_MODE_KIND
from pydantic_ai_harness.guardrails._capability import input_guardrails_allow
from pydantic_ai_harness.guardrails._exceptions import GuardrailError

FOLD_INTO_CODE_MODE = 'fold_into_code_mode'
"""Tool metadata key that, set to `True`, lets `CodeMode` and `IPythonCodeMode` fold a code-execution tool into
the sandbox anyway, keeping its `code_arg_name` for whatever else reads it."""

NATIVE_IN_CODE_MODE = 'native_in_code_mode'
"""Tool metadata key that, set to `True`, keeps a tool out of `CodeMode`'s and `IPythonCodeMode`'s sandbox whatever
their `tools` selector picks, as `Shell` does for `check_command` and `stop_command`. `FOLD_INTO_CODE_MODE` overrides it."""

_MODEL_FACING_TOOL_KINDS = frozenset({'tool-search', 'capability-load', COMPUTER_KIND.id})
"""Kinds of tools that stay native when they leave `ToolAnnotations.model_facing` unset: the framework's control tools,
which drive tool search and capability loading, and `ComputerUse`'s `computer` tool. Those tools set
`model_facing=True` themselves; this covers a tool of the same kind built elsewhere without the annotation."""

BUILTIN_NAMES = frozenset(dir(builtins))
"""Every CPython builtin, which no sandboxed tool may be named after.

Code is resolved against the sandbox's builtins, so a tool called `open` or `print` never runs as
the model intends: Monty looks the builtin up first and the tool is unreachable, while the IPython
kernel puts the tool in the namespace ahead of the builtin, so the model's own `open(...)` calls the
tool. All of CPython's builtins, not just the current sandbox's set, so a builtin added later
cannot take over a tool that works today.
"""


def strictest_ui_visibility(tool_defs: Iterable[ToolDefinition]) -> ToolUIVisibility | None:
    """The strictest non-public `ui_visibility` of `tool_defs`, for a tool that returns their results as its own.

    `None` when none is stricter than `'public'`, so the outer tool keeps the adapter's default.
    """
    visibilities = {tool_def.ui_visibility for tool_def in tool_defs}
    return next((v for v in ('private', 'redacted') if v in visibilities), None)


def can_be_sandboxed(tool_def: ToolDefinition) -> bool:
    """Whether a tool may go inside `run_code` at all, whatever the selector says.

    A tool annotated `model_facing=True` stays native: its result is for the model itself (tool definitions,
    instructions, a screenshot), and code calling it would keep that result in the sandbox. A tool that leaves
    `model_facing` unset stays native if it's of one of the `_MODEL_FACING_TOOL_KINDS`. `PlanMode`'s `exit_plan_mode`
    always stays native, so the approval gate stays directly callable even when code execution is blocked or
    restricted. A local fallback (`unless_native`) has to stay native so `Model.prepare_request`
    can drop it when the provider supports the native tool; and a tool that is itself a code-execution sandbox (e.g.
    DynamicWorkflow's `run_workflow`) is a peer of `run_code`, not something to fold inside it, and neither is a tool
    whose metadata sets `NATIVE_IN_CODE_MODE`, unless it also sets `FOLD_INTO_CODE_MODE`.
    """
    metadata = tool_def.metadata or {}
    model_facing = tool_def.annotations.model_facing if tool_def.annotations is not None else None
    if model_facing is None:
        model_facing = tool_def.tool_kind in _MODEL_FACING_TOOL_KINDS
    if model_facing or tool_def.tool_kind == EXIT_PLAN_MODE_KIND.id:
        return False
    if tool_def.unless_native:
        return False
    if metadata.get(FOLD_INTO_CODE_MODE) is True:
        return True
    return metadata.get(NATIVE_IN_CODE_MODE) is not True and not is_code_execution_tool(tool_def)


def sandboxable(tool: ToolsetTool[Any]) -> bool:
    """Whether `tool` may go inside `run_code`: `can_be_sandboxed`, and not a lowered MCP server's bridge.

    Code calls a sandboxed tool through the toolset its code mode wraps, so a wrapper outside the code mode (an
    approval wrapper, say) wouldn't handle the server's tool a sandboxed bridge call runs. Kept native, the bridge is
    dispatched by the run's tool manager, which sends the server call through every wrapper, as a native call goes.
    """
    return can_be_sandboxed(tool.tool_def) and bridge_tool_of(tool) is None


def check_native_capabilities(classes: Sequence[object]) -> None:
    """Refuse a `native_capabilities` entry that isn't a capability class."""
    for entry in classes:
        if not (isinstance(entry, type) and issubclass(entry, AbstractCapability)):
            raise UserError(f'`native_capabilities` takes capability classes such as `FileSystem`, not {entry!r}.')


def from_native_capability(
    ctx: RunContext[Any], tool_def: ToolDefinition, classes: Sequence[type[AbstractCapability[Any]]]
) -> bool:
    """Whether the tool's capability, or one it wraps (e.g. `PrefixTools`), is an instance of one of `classes`."""
    kinds = tuple(classes)
    owner = ctx.capabilities.get(tool_def.capability_id or '')
    while owner is not None:
        if isinstance(owner, kinds):
            return True
        owner = owner.wrapped if isinstance(owner, WrapperCapability) else None
    return False


def is_code_execution_tool(tool_def: ToolDefinition) -> bool:
    """Whether a tool executes its string argument as a program when called.

    Such tools carry `code_arg_name` metadata -- the same marker instrumentation reads to render
    the argument as code. It covers script sandboxes (this `run_code`, DynamicWorkflow's
    `run_workflow`), shell surfaces that hand the argument to a shell (`Shell`'s
    `run_command`/`start_command`), and tools that import the
    argument as Python (`CapabilityCreation`'s `author_capability`). They must not be folded
    into `run_code`: nesting one code surface inside another would make the model write a script
    that passes a second script as a string literal. They stay native so the two code surfaces
    sit side by side. Tools whose string argument is data (file contents, an argv-style command
    parsed with `shlex`) are folded as usual.
    """
    return bool(tool_def.metadata and 'code_arg_name' in tool_def.metadata)


def sanitize_tool_name(name: str) -> str:
    """Turn a tool name into a valid Python identifier.

    Replaces hyphens, dots, and other non-identifier characters with underscores,
    prepends `_` if the result starts with a digit, appends `_` if it is a Python keyword.
    """
    return _to_python_identifier(name)


def partition_callable_tools(
    tools: Mapping[str, ToolsetTool[Any]], *, owner: str, reserved_name: str
) -> tuple[dict[str, ToolDefinition], dict[str, str]]:
    """Key the tool definitions code can call by a Python identifier.

    Tool names that are not valid Python identifiers (e.g. MCP tools with hyphens or dots like
    `get-weather`, `api.call`) are sanitized to underscored forms and mapped back to their original
    names for dispatch. When two names sanitize to the same function, the first keeps it and the
    other is hidden with a warning naming `owner`.

    Returns:
        A tuple of `(callable_defs, sanitized_to_original)`; the second only lists renamed tools.
    """
    callable_defs: dict[str, ToolDefinition] = {}
    sanitized_to_original: dict[str, str] = {}
    for name, tool in tools.items():
        td = tool.tool_def
        safe_name = sanitize_tool_name(name)
        if safe_name == reserved_name:
            raise UserError(
                f"Tool name '{name}' (sanitized to '{safe_name}') conflicts with the code mode "
                f'meta-tool. Rename your tool to avoid conflicts.'
            )
        if safe_name in BUILTIN_NAMES:
            raise UserError(
                f'Tool name {name!r} is a Python builtin, so code in the sandbox cannot call the tool by that '
                'name. Rename the tool, for example with `toolset.prefixed(...)` or `toolset.renamed(...)`.'
            )
        if safe_name in callable_defs:
            existing = sanitized_to_original.get(safe_name, safe_name)
            warnings.warn(
                f'{owner}: tool {name!r} (sanitized to {safe_name!r}) collides '
                f'with {existing!r}; {name!r} will be hidden from the sandbox.',
                UserWarning,
                stacklevel=3,
            )
            continue
        if safe_name != name:
            sanitized_to_original[safe_name] = name
            td = replace(td, name=safe_name)
        callable_defs[safe_name] = td
    return callable_defs, sanitized_to_original


RunEndingError: TypeAlias = UsageLimitExceeded | GuardrailError | WorkspaceUnavailableError
"""An error from inside the sandbox that ends the run, re-raised once the code stops even if the code caught it."""

BLOCKED_CALL_REFUSAL = 'A guardrail blocked a call this code made, so it cannot call more functions.'
"""What the sandbox gets for a call after a guardrail blocked one: the block ends the run, as it does outside it."""


@dataclass(frozen=True, kw_only=True)
class NestedCallOutcome:
    """How one sandbox-dispatched tool call settled, before it is recorded against a `run_code` call.

    Exactly one of `error` or `content` is meaningful. Settling instead of raising lets a call that
    ran ahead of its snippet (speculation) hold a failure until the snippet asks for it.
    """

    content: Any = None
    """The plain tool return value, with a `ToolReturn` already unwrapped."""

    metadata: Any = None
    """`ToolReturn.metadata` when the tool returned a `ToolReturn`."""

    user_content: str | Sequence[UserContent] | None = None
    """`ToolReturn.content` when the tool returned a `ToolReturn`: model-facing content outside the sandbox."""

    capability_id: str | None = None
    """The run id of the capability that contributed the called tool, whose authority `user_content` is held to."""

    error: Exception | None = None
    """The exception the sandbox sees at the call site."""

    denied_message: str | None = None
    """Set when a handler denied the call, so the history records `outcome='denied'`."""

    run_ending_error: RunEndingError | None = None
    """Set, along with `error`, when the call failed in a way that must end the run (e.g. `tool_calls_limit`, a guardrail or `WorkspaceUnavailableError`)."""

    tool_kind: ToolPartKind | None = None
    """The called tool's `tool_kind`, so the history records the same typed parts a direct call would."""


def reserve_nested_call(ctx: RunContext[AgentDepsT]) -> int:
    """Check `tool_calls_limit` for a call a tool makes, and count it as pending; returns the count to release.

    Raises:
        UsageLimitExceeded: the call and the tool making it would exceed `tool_calls_limit`.
    """
    usage_limits = ctx.usage_limits
    if usage_limits is None or usage_limits.tool_calls_limit is None:
        return 0
    # This call counts once it succeeds, and so does the enclosing call.
    usage_limits.check_before_tool_call(replace(ctx.usage, tool_calls=ctx.usage.tool_calls + 2))
    # A pending call counts toward the limit until it settles: calls started together with
    # `asyncio.gather` would otherwise all pass the check before any of them is counted. Core
    # counts the call itself once it succeeds, so the caller releases the reservation however it ends.
    # usage-attribution: a temporary pending-call reservation, released by the caller
    ctx.usage.tool_calls += 1
    return 1


async def run_nested_call(tool_manager: ToolManager[AgentDepsT], call_part: ToolCallPart) -> NestedCallOutcome:
    """Run one tool call dispatched from inside the sandbox through the nested `ToolManager`."""
    tool_def = tool_manager.get_tool_def(call_part.tool_name)
    tool_kind = tool_def.tool_kind if tool_def is not None else None
    ctx = tool_manager.ctx
    assert ctx is not None, 'the nested `ToolManager` is built with the run context'
    # Eager and speculative execution dispatch while the model is still streaming, possibly before a
    # parallel input guard has decided. The verdict comes first, as it does for a non-eager call.
    if not await input_guardrails_allow(ctx):
        return NestedCallOutcome(
            error=RuntimeError(
                f'Tool {call_part.tool_name!r} did not run: an input guardrail did not allow the prompt.'
            ),
            tool_kind=tool_kind,
        )
    try:
        reserved = reserve_nested_call(ctx)
    except UsageLimitExceeded as exc:
        return _failed_call_outcome(exc, call_part, tool_kind, before_running=True)
    try:
        result = await tool_manager.handle_call(call_part, wrap_validation_errors=False)
    except Exception as exc:
        return _failed_call_outcome(exc, call_part, tool_kind)
    finally:
        ctx.usage.tool_calls -= reserved

    if isinstance(result, ToolDenied):
        # Surfacing `ToolDenied` to the user's script would let it masquerade as a string tool
        # result, and the script cannot introspect the marker class inside Monty.
        return NestedCallOutcome(
            error=RuntimeError(f'Tool {call_part.tool_name!r} call denied: {result.message}'),
            denied_message=result.message,
            tool_kind=tool_kind,
        )

    if isinstance(result, ToolReturn):
        return NestedCallOutcome(
            content=result.return_value,
            metadata=result.metadata,
            user_content=result.content,
            capability_id=tool_def.capability_id if tool_def is not None else None,
            tool_kind=tool_kind,
        )
    return NestedCallOutcome(content=result, tool_kind=tool_kind)


def _failed_call_outcome(
    exc: Exception, call_part: ToolCallPart, tool_kind: ToolPartKind | None, *, before_running: bool = False
) -> NestedCallOutcome:
    """Decide what an exception from a nested call means: raised in the sandbox, or ending the run.

    `before_running` marks the `tool_calls_limit` check refusing the call before the tool ran; that ends the run,
    while a `UsageLimitExceeded` the tool itself raises reaches the sandbox like any tool error, as it always has.
    Other run-ending errors reach the sandbox only as a short generic error, so code that catches them learns
    nothing about why, and the run re-raises the original once the code stops, as it would for a direct call.
    """
    if before_running and isinstance(exc, UsageLimitExceeded):
        return NestedCallOutcome(error=exc, run_ending_error=exc, tool_kind=tool_kind)
    if isinstance(exc, CallDeferred | ApprovalRequired):
        # No handler resolved the deferral. The sandbox can't round-trip to the caller, so the
        # error propagates through Monty -> MontyRuntimeError -> ModelRetry.
        error = UserError(
            f'Tool {call_part.tool_name!r} raised {type(exc).__name__} inside code mode, '
            'but no `HandleDeferredToolCalls` capability resolved it. Add a handler '
            'capability on the agent so deferred and approval-required calls can '
            'be resolved inline.'
        )
        error.__cause__ = exc
        return NestedCallOutcome(error=error, tool_kind=tool_kind)
    if isinstance(exc, WorkspaceUnavailableError):
        # A lost workspace ends the run rather than leaking backend details to the sandbox or model.
        return NestedCallOutcome(
            error=RuntimeError('The workspace is no longer available.'), run_ending_error=exc, tool_kind=tool_kind
        )
    if isinstance(exc, GuardrailError):
        # A guardrail that raises (e.g. `ToolBlocked`) fails the run, as it does outside the sandbox.
        return NestedCallOutcome(
            error=RuntimeError(f'Tool {call_part.tool_name!r} was blocked by a guardrail.'),
            run_ending_error=exc,
            tool_kind=tool_kind,
        )
    return NestedCallOutcome(error=exc, tool_kind=tool_kind)


def segment_content(content: str | Sequence[UserContent]) -> str | list[UserContent]:
    """`ToolReturn.content` as a list, keeping the capability each tool behind a `ToolBridge` call came from.

    A `str` becomes a one-item list, as Code Mode has always stored a nested call's content.
    """
    if not isinstance(content, NestedCallContent):
        return [content] if isinstance(content, str) else list(content)
    if not content.matches_segments():
        # Edited in place, as by a hook: `owned_segments()` holds the edit to every capability that contributed to it.
        return content
    return NestedCallContent(
        [replace(segment, content=segment_content(segment.content)) for segment in content.segments]
    )


def record_nested_call(
    call_part: ToolCallPart,
    outcome: NestedCallOutcome,
    *,
    calls: dict[str, ToolCallPart],
    returns: dict[str, ToolReturnPart],
    user_content: dict[str, NestedCallSegment | None],
) -> None:
    """Record a nested call and how it settled with the typed parts a direct call would leave in history.

    A call that failed gets no return part unless a handler denied it. `user_content` gets the call's
    `ToolReturn.content` with its tool's capability, which reaches the model on the enclosing `run_code` return,
    not inside the code.
    """
    tool_call_id = call_part.tool_call_id
    tool_kind = outcome.tool_kind
    calls[tool_call_id] = ToolCallPart.narrow_type(call_part, tool_kind=tool_kind)
    if outcome.denied_message is not None:
        returns[tool_call_id] = ToolReturnPart(
            tool_name=call_part.tool_name,
            content=outcome.denied_message,
            tool_call_id=tool_call_id,
            outcome='denied',
            tool_kind=tool_kind,
        )
    if outcome.error is not None:
        return
    returns[tool_call_id] = ToolReturnPart.narrow_type(
        ToolReturnPart(
            tool_name=call_part.tool_name,
            content=outcome.content,
            tool_call_id=tool_call_id,
            metadata=outcome.metadata,
            tool_kind=tool_kind,
        )
    )
    # Like core, empty content sends the model nothing.
    if outcome.user_content:
        user_content[tool_call_id] = NestedCallSegment(
            capability_id=outcome.capability_id, content=segment_content(outcome.user_content)
        )


def schema_arg_names(tool_def: ToolDefinition, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Key the arguments of a sandbox call by the tool's schema property names.

    A schema property whose name is a Python keyword or not an identifier (e.g. `from`, `user-id`) is
    rendered as a sanitized parameter (`from_`, `user_id`), which the code passes as a keyword argument.
    """
    renamed = {param.name: name for name, param in tool_def.function_signature.params.items() if param.name != name}
    if not renamed:
        return kwargs
    return {renamed.get(key, key): value for key, value in kwargs.items()}


def signatures_and_conflicts(
    callable_defs: dict[str, ToolDefinition],
) -> tuple[list[FunctionSignature], frozenset[str]]:
    """Extract FunctionSignatures and conflicting type names from tool definitions."""
    sigs: list[FunctionSignature] = []
    for td in callable_defs.values():
        assert td.function_signature is not None, f'function_signature missing for tool {td.name!r}'
        sigs.append(td.function_signature)
    return sigs, FunctionSignature.get_conflicting_type_names(sigs)


def contains_multimodal(value: Any) -> bool:
    """Check if a value is or directly contains multimodal content (images, audio, etc.)."""
    if is_multi_modal_content(value):
        return True
    if isinstance(value, list):
        return any(is_multi_modal_content(item) for item in value)  # pyright: ignore[reportUnknownVariableType]
    return False

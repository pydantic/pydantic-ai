"""Tool guardrail capability.

`ToolGuardrail` is the third guardrail edge. `InputGuardrail` screens the user prompt
and `OutputGuardrail` screens the agent output, but neither sees a tool call:
`InputGuardrail` evaluates only the first model request, so everything a tool sends
out and everything a tool brings back passes unchecked, including the untrusted
content tool results carry: fetched pages, file contents, MCP server responses.

`ToolGuardrail` inspects both sides of a tool call with the same
[`GuardrailResult`][pydantic_ai_harness.GuardrailResult] vocabulary the other two
guards use:

- `guard` sees the validated arguments before the tool runs.
- `result_guard` sees the tool's return value before it reaches the model.

Verdicts map onto Pydantic AI control flow rather than a parallel mechanism:
`block` uses [`SkipToolExecution`][pydantic_ai.exceptions.SkipToolExecution] so
the refusal becomes the tool result and the agent can recover, `retry` raises
[`ModelRetry`][pydantic_ai.exceptions.ModelRetry], and `approve` raises
[`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] so the call joins
the run's deferred approval flow.
"""

from __future__ import annotations

import warnings
import weakref
from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import KW_ONLY, dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, TypeGuard, assert_never, cast

from pydantic_ai import ToolDenied
from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityOrdering,
    CapabilityState,
    WrapRunHandler,
    durable_operation,
)
from pydantic_ai.exceptions import (
    ApprovalRequired,
    ModelRetry,
    SkipToolExecution,
    ToolFailed,
    ToolFailedError,
    ToolRetryError,
    UserError,
)
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._warn import positional_args_deprecated, warn_deferred_control
from pydantic_ai_harness.guardrails._shared import (
    GuardOutcome,
    GuardrailDirection,
    RecordedVerdict,
    evaluate_all,
    record_verdict,
    replay_verdict,
    trace_approval,
    trace_block,
    trace_redaction,
)

if TYPE_CHECKING:
    from pydantic_ai.capabilities import WrapToolExecuteHandler
    from pydantic_ai.tools import ToolDefinition


_DEFAULT_ARGS_BLOCK_MESSAGE = 'Tool call blocked by tool guardrail.'
_DEFAULT_RESULT_BLOCK_MESSAGE = 'Tool result blocked by tool guardrail.'
_DEFAULT_RETRY_MESSAGE = 'Tool call rejected by tool guardrail.'

_ARGS_DIRECTION: GuardrailDirection = 'tool args'
_RESULT_DIRECTION: GuardrailDirection = 'tool result'

# What `_screen_result` returns for `allow`: the tool's own result or failure goes to the model.
_UNCHANGED = object()

_VERDICT_RETRIES: weakref.WeakValueDictionary[int, ModelRetry] = weakref.WeakValueDictionary()
"""The live `ModelRetry` raised for each `ToolGuardrail` `retry` verdict, keyed by `id()`.

Recorded so that no `ToolGuardrail`, this one or another stacked around it, screens a guard's
own instruction as if the tool had produced it. The exception stays a plain `ModelRetry`, so
traces and `==` see what they always did. Keyed by identity because `ModelRetry` hashes and
compares by message: a set would also match a tool's own retry with the same text.
"""


def _verdict_retry(message: str) -> ModelRetry:
    """A `ModelRetry` for a `retry` verdict, recorded as the guard's own."""
    error = ModelRetry(message)
    _VERDICT_RETRIES[id(error)] = error
    return error


def _is_verdict_retry(error: ModelRetry) -> bool:
    """Whether `error` was raised for a `ToolGuardrail` `retry` verdict."""
    return _VERDICT_RETRIES.get(id(error)) is error


def _is_arguments(value: object) -> TypeGuard[Mapping[str, Any]]:
    """Whether a `replace` verdict carries something shaped like tool arguments.

    Shape and key type only. The values are **not** re-validated against the
    tool's schema: a guard that substitutes them is trusted to keep them valid,
    the same way a tool body is trusted with what it returns. Keys are checked
    because they become keyword arguments, where a non-string one raises a bare
    `TypeError` from the interpreter that names neither the tool nor the guard.
    """
    return isinstance(value, Mapping) and all(isinstance(key, str) for key in cast('Mapping[object, object]', value))


@dataclass(frozen=True, kw_only=True)
class ToolCallInfo:
    """The tool call an argument guard inspects."""

    name: str
    """Name of the tool the model called."""

    args: Mapping[str, Any]
    """Validated arguments, after the tool's own schema validation."""

    tool_call_id: str
    """Identifier of this call, for correlating with the run's messages."""


@dataclass(frozen=True, kw_only=True)
class ToolResultInfo(ToolCallInfo):
    """The tool call and its return value, as a result guard sees them."""

    result: object
    """What the tool returned, before any other capability transforms it.

    A tool may return a [`ToolReturn`][pydantic_ai.messages.ToolReturn] wrapper
    rather than a bare value, in which case that wrapper is what arrives here.
    Stringifying it yields a repr and replacing it with a string discards its
    metadata. Use
    [`for_tool_result_text`][pydantic_ai_harness.guardrails.detectors.for_tool_result_text]
    when a text detector should inspect a string payload without losing the
    wrapper's content or metadata.

    This is the object the tool produced, not a copy: read it, and return
    `GuardrailResult.replace` to change it. Mutating it in place changes what the
    model sees while the verdict says `allow`, with no redaction span to show
    for it. The arguments a guard sees *are* copied, because they come from the
    tool's own schema and are therefore small and copyable; a return value is
    whatever the tool chose to return, which can be neither.
    """


@dataclass
class _Observed:
    """What a run's `ToolGuardrail` has observed of the tools offered and the calls running."""

    seen_hidden: set[str] = field(default_factory=set[str])
    """`hidden` names that appeared during this run."""

    seen_tools: set[str] = field(default_factory=set[str])
    """`tools` names that appeared during this run."""

    prepared_tools: bool = False
    """Whether this run reached function-tool preparation."""

    running: set[int] = field(default_factory=set[int])
    """`id()` of each guarded call whose tool is running, so a raw failure is known to be the tool's."""


ToolGuardrailFunc = (
    Callable[[ToolCallInfo], GuardOutcome | Awaitable[GuardOutcome]]
    | Callable[[RunContext[AgentDepsT], ToolCallInfo], GuardOutcome | Awaitable[GuardOutcome]]
)
"""Signature of the callable passed to `ToolGuardrail(guard=...)`.

The callable receives a [`ToolCallInfo`][pydantic_ai_harness.ToolCallInfo] and
returns `True` / `GuardrailResult`. It may optionally take a
[`RunContext`][pydantic_ai.tools.RunContext] as a first argument, and may be
sync or async. Raising an exception is treated as a hard failure and propagates
up to the caller.
"""

ToolResultGuardrailFunc = (
    Callable[[ToolResultInfo], GuardOutcome | Awaitable[GuardOutcome]]
    | Callable[[RunContext[AgentDepsT], ToolResultInfo], GuardOutcome | Awaitable[GuardOutcome]]
)
"""Signature of the callable passed to `ToolGuardrail(result_guard=...)`.

The callable receives a [`ToolResultInfo`][pydantic_ai_harness.ToolResultInfo],
whose `result` is the tool's return value unchanged -- no stringification, so a
structured result arrives as the object the tool produced.
"""


@positional_args_deprecated('guard', 'result_guard', 'tools', 'hidden')
@dataclass
class ToolGuardrail(AbstractCapability[AgentDepsT]):
    """Validate tool arguments before execution and tool results after it.

    ```python
    from pathlib import Path

    from pydantic_ai import Agent
    from pydantic_ai_harness.guardrails import GuardrailResult, ToolCallInfo, ToolGuardrail


    def no_writes_outside_workspace(call: ToolCallInfo) -> GuardrailResult:
        if call.name == 'write_file':
            # `resolve()` before the containment check: a prefix test on the raw
            # string accepts `/workspace/../etc/passwd`.
            target = Path(str(call.args['path'])).resolve()
            if not target.is_relative_to(Path('/workspace')):
                return GuardrailResult.block(f'{target} is outside the workspace.')
        return GuardrailResult.allow()


    agent = Agent('openai:gpt-5.4', capabilities=[ToolGuardrail(guard=no_writes_outside_workspace)])
    ```

    Verdicts, by stage:

    | Outcome | `guard` (arguments) | `result_guard` (result) |
    |---|---|---|
    | `allow` | run the tool | return the result unchanged |
    | `block` | skip execution; the refusal message becomes the tool result | the refusal message replaces the result |
    | `replace` | run the tool with substituted arguments (a mapping) | substitute a sanitized result |
    | `retry` | ask the model to redo the call | ask the model to redo the call |
    | `approve` | defer the call for human approval | not valid; raises `UserError` |

    `block` is the graceful path on both stages: the agent sees the refusal text
    where it expected a tool result and can choose another approach. To fail the
    run instead, raise [`ToolBlocked`][pydantic_ai_harness.ToolBlocked] (or any
    exception) from the guard.

    A `replace` verdict on the argument stage is trusted to match the tool's
    signature. Replacement keys reach the tool as keyword arguments, so one it
    does not accept raises a bare `TypeError` that names neither the tool nor
    the guard.

    Either guard may take a [`RunContext`][pydantic_ai.tools.RunContext] as a
    first parameter when it needs run state, such as `deps` for role-aware
    policy. The parameter is detected from the signature.

    Scope: output tools do not fire tool-execution hooks in Pydantic AI, so a
    guard never sees the call that produces the agent's structured output --
    use `OutputGuardrail` for that.

    Ordering: declares `position='innermost'`. Argument hooks run outermost
    first, so the guard sees the arguments every other capability has already
    finished modifying; result hooks run innermost first, so the guard sees the
    raw tool result before a capability such as `ToolOutputLimits`
    truncates or offloads it.
    """

    telemetry_namespace = 'guardrail'

    guard: ToolGuardrailFunc[AgentDepsT] | None = None
    """Callable that decides what to do with a tool call before it executes."""

    _: KW_ONLY
    result_guard: ToolResultGuardrailFunc[AgentDepsT] | None = None
    """Callable that decides what to do with a tool result before the model sees it."""

    tools: Sequence[str] | None = None
    """Restrict both guards to these tool names. `None` guards every tool.

    An empty sequence guards nothing, which is the same as configuring no guard at all --
    write `None` when you mean every tool.

    A configured name that no offered tool matches warns after a successful run when
    `guard` or `result_guard` is set. Toolsets can vary between run steps, so absence
    from one step is not enough to diagnose a typo.
    """

    hidden: Sequence[str] = field(default_factory=tuple)
    """Tool names to withhold from the model entirely.

    Hiding differs from blocking: a hidden tool is dropped from the tool
    definitions sent to the model, so it costs no tokens and the model never
    tries to call it. A blocked tool stays visible and the model learns it was
    refused. Hiding is a static name list; for policy that depends on `deps` or
    the arguments, use `guard`.

    A name here that no offered tool answers to raises a `UserWarning` after the
    run. A misspelled entry leaves the tool on the wire and reads, at the call
    site, exactly like a tool that was hidden.
    """

    # Only hooks read and change it, in the run's own code, which a durable engine replays, so the default
    # `tool_access='refuse'` keeps it out of every durable unit's payload.
    _observed: ClassVar[CapabilityState[_Observed]] = CapabilityState(_Observed)

    def __post_init__(self) -> None:
        """Reject a bare string where a collection of tool names is meant.

        `str` satisfies `Sequence[str]`, so pyright accepts `hidden='danger'`
        and the set built from it holds the six letters of the word, so the
        tool would stay visible with no error. `tools='delete_all'` fails the
        other way, matching any tool whose name is a substring of it.
        """
        warn_deferred_control('ToolGuardrail', self.defer_loading)
        for field_name, value in (('tools', self.tools), ('hidden', self.hidden)):
            if isinstance(value, str):
                raise UserError(
                    f'ToolGuardrail.{field_name} takes a collection of tool names, not a single string. '
                    f'Pass [{value!r}] rather than {value!r}.'
                )

    def get_ordering(self) -> CapabilityOrdering:
        """Sit innermost: see the final arguments, and the tool result before other capabilities rewrite it."""
        return CapabilityOrdering(position='innermost')

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Exclude a callable policy from YAML and JSON agent specifications."""
        return None

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> ToolGuardrail[AgentDepsT]:
        """Return a fresh instance, so each registration of one instance observes on its own.

        What a guardrail observes is per-run capability state, which is kept per instance: without a copy for each
        registration, two registrations of one instance would share their running calls, and the inner one ending
        a call's running window would keep the outer one from screening that call's failure.
        """
        return replace(self)

    def _guards(self, tool_name: str) -> bool:
        """Whether this guard applies to `tool_name`."""
        return self.tools is None or tool_name in self.tools

    async def prepare_tools(
        self,
        ctx: RunContext[AgentDepsT],
        tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        """Drop the `hidden` tools from what the model is offered.

        Names are observed for a warning at the completed-run boundary. A toolset
        may legitimately offer a tool only on some steps, so first absence is not
        evidence of a typo.
        """
        observed = self._observed(ctx)
        observed.prepared_tools = True
        offered = {tool_def.name for tool_def in tool_defs}
        observed.seen_tools.update(set(self.tools or ()).intersection(offered))
        observed.seen_hidden.update(set(self.hidden).intersection(offered))
        if not self.hidden:
            return tool_defs
        return [tool_def for tool_def in tool_defs if tool_def.name not in self.hidden]

    async def wrap_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        handler: WrapRunHandler,
    ) -> AgentRunResult[object]:
        """Report unmatched selector names after a successful, prepared run."""
        result = await handler()
        self._warn_unmatched_names(self._observed(ctx))
        return result

    def _warn_unmatched_names(self, observed: _Observed) -> None:
        """Warn when a configured selector never appeared in this run."""
        if not observed.prepared_tools:
            return
        if self.tools and (self.guard is not None or self.result_guard is not None):
            for name in sorted(set(self.tools) - observed.seen_tools):
                warnings.warn(
                    f'ToolGuardrail.tools names {name!r}, which no tool offered during this run is called. '
                    'Neither guard was applied to it.',
                    UserWarning,
                    stacklevel=3,
                )
        for name in sorted(set(self.hidden) - observed.seen_hidden):
            warnings.warn(
                f'ToolGuardrail.hidden names {name!r}, which no tool offered during this run is called. '
                'The name stays available to the model.',
                UserWarning,
                stacklevel=3,
            )

    async def before_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        """Evaluate `guard` against the validated arguments, then mark the call as running for `result_guard`."""
        args = await self._screen_arguments(ctx, call=call, args=args)
        if self.result_guard is not None and self._guards(call.tool_name):
            self._observed(ctx).running.add(id(call))
        return args

    async def _screen_arguments(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        """Evaluate `guard` against the validated arguments and act on its verdict."""
        if self.guard is None or not self._guards(call.tool_name):
            return args
        verdict, _ = replay_verdict(await self._evaluate_arguments(ctx, call, args), args)
        match verdict.action:
            case 'allow':
                return args
            case 'block':
                message = verdict.message or _DEFAULT_ARGS_BLOCK_MESSAGE
                trace_block(
                    ctx,
                    direction=_ARGS_DIRECTION,
                    guard=self.guard,
                    message=message,
                    tool_name=call.tool_name,
                )
                raise SkipToolExecution(ToolDenied(message))
            case 'retry':
                raise _verdict_retry(verdict.message or _DEFAULT_RETRY_MESSAGE)
            case 'approve':
                # A resumed run re-evaluates the guard, and a policy that asked for approval
                # once asks again. Honoring `tool_call_approved` -- the same flag
                # `ApprovalRequiredToolset` reads -- is what ends the round trip instead of
                # deferring the call forever.
                if ctx.tool_call_approved:
                    return args
                trace_approval(
                    ctx,
                    direction=_ARGS_DIRECTION,
                    guard=self.guard,
                    tool_name=call.tool_name,
                    tool_call_id=call.tool_call_id,
                    args=args,
                )
                raise ApprovalRequired
            case 'replace':
                if not _is_arguments(verdict.replacement):
                    raise UserError(
                        'GuardrailResult.replace() for a tool argument guard must provide replacement arguments '
                        '(a mapping).'
                    )
                replacement = dict(verdict.replacement)
                trace_redaction(ctx, direction=_ARGS_DIRECTION, replacement=replacement, tool_name=call.tool_name)
                return replacement
            case _:  # pragma: no cover - assert_never exhaustiveness guard
                assert_never(verdict.action)

    @durable_operation('guard')
    async def _evaluate_arguments(
        self, ctx: RunContext[AgentDepsT], call: ToolCallPart, args: dict[str, Any]
    ) -> RecordedVerdict:
        """Run `guard`, as the durable operation `(id, 'guard')` inside a workflow or flow."""
        assert self.guard is not None
        # A read-only view over a copy. The dict passed here is the one the tool is about to
        # be called with, so a guard mutating it would change the call while reporting
        # `allow`, bypassing both the `replace` contract and its span. The proxy alone stops
        # that only at the top level: `call.args['opts']['path'] = ...` reaches through it to
        # the real object. Validated arguments come from the tool's own schema, so they are
        # small and copyable; `replace` stays the one way to change a call, and the one that
        # gets a span.
        info = ToolCallInfo(name=call.tool_name, args=MappingProxyType(deepcopy(args)), tool_call_id=call.tool_call_id)
        return await record_verdict(evaluate_all((self.guard,), ctx, info))

    @durable_operation('result_guard')
    async def _evaluate_result(
        self, ctx: RunContext[AgentDepsT], call: ToolCallPart, args: dict[str, Any], result: object
    ) -> RecordedVerdict:
        """Run `result_guard`, as the durable operation `(id, 'result_guard')` inside a workflow or flow."""
        assert self.result_guard is not None
        info = ToolResultInfo(
            name=call.tool_name, args=MappingProxyType(deepcopy(args)), tool_call_id=call.tool_call_id, result=result
        )
        return await record_verdict(evaluate_all((self.result_guard,), ctx, info))

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
    ) -> Any:
        """Screen the message of a tool that failed, which reaches the model like a result.

        A tool raising `ModelRetry` or `ToolFailed` never reaches `after_tool_execute`: core
        wraps both into control-flow exceptions and re-raises them past it
        (`tool_manager._run_execute_hooks`). Their text still lands in the conversation -- a
        failure as a `ToolReturnPart` with `outcome='failed'`, a retry as one with
        `outcome='retried'` -- so a `result_guard` that did not see them would leave the one
        text path it exists to screen unscreened whenever a tool errored.

        A caller that asks core for raw errors, as `CodeMode` does for the calls its sandbox
        makes, gets the tool's `ModelRetry` or `ToolFailed` unwrapped, and its message reaches
        the model the same way, so those are screened too, but only while the tool runs. The
        window opens at this guardrail's argument hook, which runs after every other
        capability's, and closes at its result or error hook, which run before every other
        capability's, or when the call returns here. A raw retry from outside that window is
        another capability's instruction, not tool output, and passes through. So does a `retry`
        verdict from any `ToolGuardrail`. Hooks of a capability ordered inside this one (another
        `position='innermost'` capability) run within the window, so their retries are
        screened, except one from an error hook: that hook hands its retry to this guardrail's
        error hook, which closes the window.
        """
        if self.result_guard is None or not self._guards(call.tool_name):
            return await handler(args)
        try:
            return await handler(args)
        except (ModelRetry, ToolFailed, ToolRetryError, ToolFailedError) as error:
            screened = await self._screen_error(ctx, call=call, args=args, error=error)
            if screened is None:
                raise
            raise screened from error
        finally:
            self._observed(ctx).running.discard(id(call))

    async def _screen_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        args: dict[str, Any],
        error: ModelRetry | ToolFailed | ToolRetryError | ToolFailedError,
    ) -> Exception | None:
        """The error a failed tool should raise instead, carrying its screened message.

        `None` re-raises `error` unchanged.
        """
        running = self._observed(ctx).running
        match error:
            case ModelRetry():
                if _is_verdict_retry(error) or id(call) not in running:
                    return None
                message = await self._screen_failure(ctx, call=call, args=args, content=error.message)
                return None if message is None else ModelRetry(message)
            case ToolFailed():
                if id(call) not in running:
                    return None
                message = await self._screen_failure(ctx, call=call, args=args, content=error.message)
                return None if message is None else ToolFailed(message)
            case ToolRetryError():
                message = await self._screen_failure(ctx, call=call, args=args, content=error.tool_retry.content)
                return None if message is None else ToolRetryError(replace(error.tool_retry, content=message))
            case ToolFailedError():
                message = await self._screen_failure(ctx, call=call, args=args, content=error.tool_failed.content)
                return None if message is None else ToolFailedError(replace(error.tool_failed, content=message))
            case _:  # pragma: no cover
                assert_never(error)

    async def on_tool_execute_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        error: Exception,
    ) -> Any:
        """End the running window, so a retry another capability's error hook raises is not screened."""
        self._observed(ctx).running.discard(id(call))
        raise error

    async def _screen_failure(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        args: dict[str, Any],
        content: object,
    ) -> str | None:
        """The text a failed tool should carry instead, or `None` to leave it alone.

        The failure keeps its own type either way: a failure screened into a refusal is still
        a failure, and turning it into a success would tell the model the call worked.
        """
        screened = await self._screen_result(ctx, call=call, args=args, result=content)
        return None if screened is _UNCHANGED else str(screened)

    async def after_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        result: Any,
    ) -> Any:
        """Evaluate `result_guard` against the tool result and act on its verdict."""
        self._observed(ctx).running.discard(id(call))
        if self.result_guard is None or not self._guards(call.tool_name):
            return result
        screened = await self._screen_result(ctx, call=call, args=args, result=result)
        return result if screened is _UNCHANGED else screened

    async def _screen_result(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        args: dict[str, Any],
        result: object,
    ) -> object:
        """Evaluate `result_guard` over what a tool returned or failed with, reduced to what the model sees.

        Returns `_UNCHANGED` for `allow`, or what the model sees instead: the refusal message for
        `block`, the substituted value for `replace`. `retry` and `approve` raise. A failed tool
        and a successful one go through here alike, so both get the same verdicts.
        """
        verdict, _ = replay_verdict(await self._evaluate_result(ctx, call, args, result), result)
        match verdict.action:
            case 'allow':
                return _UNCHANGED
            case 'block':
                message = verdict.message or _DEFAULT_RESULT_BLOCK_MESSAGE
                trace_block(
                    ctx,
                    direction=_RESULT_DIRECTION,
                    guard=self.result_guard,
                    message=message,
                    tool_name=call.tool_name,
                )
                return message
            case 'replace':
                trace_redaction(
                    ctx, direction=_RESULT_DIRECTION, replacement=verdict.replacement, tool_name=call.tool_name
                )
                return verdict.replacement
            case 'retry':
                # Even for a tool that already failed, `retry` still means retry: collapsing it into
                # a replacement message would hand the model a failed result where it was asked to
                # redo the call, and skip the run's retry accounting with it.
                raise _verdict_retry(verdict.message or _DEFAULT_RETRY_MESSAGE)
            case 'approve':
                raise UserError(
                    'A tool result guard cannot return GuardrailResult.approve() -- the tool has already run. '
                    'Return approve() from the argument guard instead.'
                )
            case _:  # pragma: no cover - assert_never exhaustiveness guard
                assert_never(verdict.action)

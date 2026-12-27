"""Verdict vocabulary shared by the input, output, and tool guardrails.

`GuardrailResult` is the single result type every guard returns, so the same five
outcomes read the same way on all three edges of a run. The helpers here
normalize a guard's return value, run a chain of guards over one value, and
record the non-`allow` outcomes as spans.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, fields
from typing import Annotated, Any, ClassVar, Literal, TypeAlias, assert_never

from pydantic import Field, GetCoreSchemaHandler, TypeAdapter
from pydantic_core import SchemaSerializer, core_schema, to_json
from typing_extensions import TypeIs

from pydantic_ai._utils import is_async_callable, run_in_executor
from pydantic_ai.exceptions import ApprovalRequired, ModelRetry, UserError
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness._callable import takes_context
from pydantic_ai_harness.guardrails._exceptions import GuardrailError, InputBlocked, OutputBlocked, ToolBlocked


class _Unset:
    """Sentinel for a `replacement` that was never supplied.

    `None` is a legitimate replacement: a tool may return `None`, and a result
    guard may want to sanitize a sensitive result down to it. A `None` default
    could not tell that apart from "this verdict carries no replacement".
    """

    def __repr__(self) -> str:
        return '<unset>'

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        """Let a JSON schema of `GuardrailResult`, as a durable operation result, carry the default."""
        return core_schema.is_instance_schema(
            cls, serialization=core_schema.plain_serializer_function_ser_schema(lambda _: None)
        )


_UNSET = _Unset()


@dataclass(frozen=True, kw_only=True)
class GuardrailResult:
    """The outcome a guard reports for the value it inspected.

    Construct one with the classmethods -- `GuardrailResult.allow()`,
    `GuardrailResult.block()`, `GuardrailResult.replace()`, `GuardrailResult.retry()`,
    `GuardrailResult.approve()` -- rather than the raw fields. A guard may also
    return a bare `bool`: `True` is `allow()`, `False` is `block()`.

    Not every outcome applies to every guard. `retry` and `approve` are
    rejected by [`InputGuardrail`][pydantic_ai_harness.InputGuardrail]; `approve` is
    rejected by [`OutputGuardrail`][pydantic_ai_harness.OutputGuardrail] and by the
    result stage of [`ToolGuardrail`][pydantic_ai_harness.ToolGuardrail]. Each raises
    `UserError` naming the guard and the outcome.
    """

    action: Literal['allow', 'block', 'replace', 'retry', 'approve']
    """What the capability should do with the inspected value."""

    message: str | None = None
    """For `block`, the refusal text. For `retry`, the instruction sent back to the model."""

    replacement: Annotated[object, Field(exclude_if=lambda value: value is _UNSET)] = _UNSET
    """For `replace`, the value substituted for the inspected one.

    Defaults to a private sentinel rather than `None`, so `replace(None)` is a
    valid verdict.
    """

    def __post_init__(self) -> None:
        """Reject field combinations the outcome contract does not allow."""
        match self.action:
            case 'allow' | 'approve':
                if self.message is not None or self.replacement is not _UNSET:
                    raise UserError(f'GuardrailResult(action={self.action!r}) must not set `message` or `replacement`.')
            case 'replace':
                if self.replacement is _UNSET:
                    raise UserError("GuardrailResult(action='replace') requires a `replacement` value.")
                if self.message is not None:
                    raise UserError("GuardrailResult(action='replace') must not set `message`.")
            case 'retry':
                if self.message is None:
                    raise UserError("GuardrailResult(action='retry') requires a `message`.")
                if self.replacement is not _UNSET:
                    raise UserError("GuardrailResult(action='retry') must not set `replacement`.")
            case 'block':
                # `message=None` is valid: a default is supplied at the use site. A
                # `replacement` is not: nothing reads it here, so accepting one would
                # silently discard a substitution the guard believed it had made.
                if self.replacement is not _UNSET:
                    raise UserError("GuardrailResult(action='block') must not set `replacement`.")
            case _:  # pragma: no cover - assert_never exhaustiveness guard
                assert_never(self.action)

    @classmethod
    def allow(cls) -> GuardrailResult:
        """Let the value through unchanged."""
        return cls(action='allow')

    @classmethod
    def block(cls, message: str | None = None) -> GuardrailResult:
        """Refuse the value. `message` is the refusal text; `None` uses a default."""
        return cls(action='block', message=message)

    @classmethod
    def replace(cls, value: object) -> GuardrailResult:
        """Substitute `value` for the inspected one and continue.

        For `InputGuardrail`, `value` is the replacement prompt text sent to the
        model. For `OutputGuardrail`, it is the agent output returned to the caller.
        For `ToolGuardrail`, it is the replacement tool arguments (a mapping) or the
        replacement tool result, depending on the stage. `None` is a valid
        replacement.
        """
        return cls(action='replace', replacement=value)

    @classmethod
    def retry(cls, message: str) -> GuardrailResult:
        """Send the value back to the model to try again.

        `message` is the instruction the model sees on the retry. Valid for
        `OutputGuardrail` and for both stages of `ToolGuardrail`.
        """
        return cls(action='retry', message=message)

    @classmethod
    def approve(cls) -> GuardrailResult:
        """Defer the tool call for human approval -- `ToolGuardrail` argument stage only.

        Raises [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired], so
        the call surfaces in
        [`DeferredToolRequests`][pydantic_ai.DeferredToolRequests] and the
        application decides. To attach approval metadata, raise
        `ApprovalRequired(metadata=...)` from the guard directly.
        """
        return cls(action='approve')


TextDetector = Callable[[str], GuardrailResult]
"""A check over text. Adapt one with `for_text` or `for_tool_result_text` at non-text guard boundaries."""


GuardOutcome = bool | GuardrailResult
"""What a guard callable returns: a bare `bool` (`True` = allow), or a `GuardrailResult`."""


GuardrailDirection: TypeAlias = Literal['input', 'output', 'stream', 'tool args', 'tool result']
"""The edge of the run where a guardrail made its decision."""

SpanAction: TypeAlias = Literal['block', 'replace', 'retry', 'approve']
"""The `GuardrailResult` actions that record a span; `allow` records none."""


GuardCallable = Callable[..., object]
"""A guard as the helpers below handle it.

Deliberately loose: whether a guard takes `RunContext` is decided from its signature at call
time, which no static callable type can express, and `evaluate` checks what it returns at
runtime. The public `*GuardrailFunc` aliases carry the precise types for users.
"""


def takes_ctx(func: Callable[..., object]) -> bool:
    """Return `True` when `func` declares a leading `RunContext` parameter.

    Detected from the positional parameters: a guard always takes the guarded
    value, so a second required positional parameter means it also wants the
    run context, whether or not it is annotated, as does a `*args` parameter
    alongside another parameter.
    Keyword-only parameters are the guard's own options and never count on their own. A
    second positional parameter with a default is read from the first
    parameter's annotation: `RunContext` (also in a union or `Annotated`)
    means the run context, and any other type means the guarded value. A first
    parameter with no annotation, `Any`, `object`, or a type that cannot be
    resolved raises `UserError`, unless the unresolved annotation names
    `RunContext`: either reading would hand some guards the wrong argument. A
    callable whose signature cannot be introspected is treated as taking the
    value only.
    """
    try:
        parameters = tuple(inspect.signature(func).parameters.values())
    except ValueError:  # pragma: no cover - callable without an introspectable signature
        return False
    positional = [
        parameter
        for parameter in parameters
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) < 2:
        has_args = any(parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters)
        return has_args and len(parameters) > 1
    decision = takes_context(func, parameters=parameters)
    if decision is None:
        raise UserError(
            f'Guard {_guard_name(func)} has a second positional parameter with a default and a first parameter that '
            "is unannotated, `Any`, `object` or unresolvable, so it can't tell whether the first takes the RunContext "
            "or the guarded value. Annotate it with `RunContext[...]` or with the guarded value's type."
        )
    return decision


async def evaluate(
    guard: GuardCallable,
    ctx: RunContext[AgentDepsT],
    value: object,
) -> GuardrailResult:
    """Call `guard` (passing `ctx` when declared), await it, and normalize to `GuardrailResult`.

    A sync guard runs in a worker thread, as a sync tool does. A plain `def` may still return an
    awaitable, which is awaited here.
    """
    call = functools.partial(guard, ctx, value) if takes_ctx(guard) else functools.partial(guard, value)
    outcome = call() if is_async_callable(guard) else await run_in_executor(call)
    if inspect.isawaitable(outcome):
        outcome = await outcome
    if isinstance(outcome, GuardrailResult):
        return outcome
    if not isinstance(outcome, bool):
        # Not read for truthiness: a classifier label such as `'unsafe'` is truthy and would let the value through.
        raise UserError(
            f'A guard must return True, False, or a GuardrailResult; {_guard_name(guard)} returned '
            f'{type(outcome).__name__}. Return bool(...) or a GuardrailResult.'
        )
    return GuardrailResult.allow() if outcome else GuardrailResult.block()


def _guard_name(guard: GuardCallable) -> str:
    """A guard's name for a message, without its `repr`, which can show bound arguments such as keys."""
    target: object = guard.func if isinstance(guard, functools.partial) else guard
    return getattr(target, '__qualname__', None) or type(target).__name__


def is_guard_chain(guard: object) -> TypeIs[Sequence[GuardCallable]]:
    """Whether a `guard` field holds several guards rather than one.

    Callability decides first: a guard that is itself a sequence would
    otherwise be taken apart and its elements invoked. `str` and `bytes` are
    excluded because they are sequences, so a string handed over by mistake
    would be split into characters and each one "called".

    A `Sequence` rather than any iterable, matching the declared field type. A
    set has no order for a chain to run in, and a one-shot iterator is spent
    after the first run -- both are refused here by name rather than reordering
    the chain or emptying it between runs.

    `TypeIs` rather than `TypeGuard` so the negative branch narrows too, which
    is what lets the single-guard path stay cast-free.
    """
    return not callable(guard) and not isinstance(guard, (str, bytes)) and isinstance(guard, Sequence)


def as_guards(guard: object, *, capability: str) -> tuple[GuardCallable, ...]:
    """Normalize a `guard` field to a tuple, refusing shapes that would misbehave later.

    Everything wrong here is caught by name. Left alone, a non-callable reaches
    `inspect.signature` and surfaces as a bare `TypeError` about an object being
    uncallable, with nothing to say which guard or which position.
    """
    if not is_guard_chain(guard):
        if not callable(guard):
            raise UserError(f'{capability} needs a guard callable, or a sequence of them; got {type(guard).__name__}.')
        return (guard,)
    guards = tuple(guard)
    if not guards:
        raise UserError(f'{capability} was given an empty sequence of guards, so it would inspect nothing.')
    for position, entry in enumerate(guards):
        if not callable(entry):
            raise UserError(
                f'{capability} needs a guard callable at position {position} of its guard sequence; '
                f'got {type(entry).__name__}.'
            )
    return guards


async def evaluate_all(
    guards: Sequence[GuardCallable],
    ctx: RunContext[AgentDepsT],
    value: object,
    *,
    check_replacement: Callable[[object, int], object] | None = None,
) -> tuple[GuardrailResult, int]:
    """Run each guard in order over the value, threading replacements through.

    `allow` moves on to the next guard. `replace` substitutes the value the rest
    of the chain inspects, so a redactor followed by a checker sees the redacted
    text. Every other outcome ends the chain, since none of them leaves a value
    for a later guard to judge. When every guard allowed and at least one
    replaced, the accumulated replacement is the verdict.

    `check_replacement` validates each substitution as it is made rather than
    only at the end, so a guard returning the wrong type is named instead of
    handing something unusable to the next one.

    Returns the verdict and the position of the guard that produced it, so an
    error about an inapplicable verdict can say which guard to go and look at.
    """
    replaced = False
    for position, guard in enumerate(guards):
        verdict = await evaluate(guard, ctx, value)
        if verdict.action == 'allow':
            continue
        if verdict.action == 'replace':
            if check_replacement is not None:
                check_replacement(verdict.replacement, position)
            value = verdict.replacement
            replaced = True
            continue
        return verdict, position
    return (GuardrailResult.replace(value) if replaced else GuardrailResult.allow()), len(guards) - 1


_JSON_TYPES = (str, int, float, bool, type(None), dict, list)
_CARRIED_ERRORS: dict[str, type[Exception]] = {
    cls.__name__: cls
    for cls in (GuardrailError, InputBlocked, OutputBlocked, ToolBlocked, ApprovalRequired, ModelRetry)
}


@dataclass
class RaisedGuardError:
    """A control-flow exception a guard raised inside a durable operation, carried out as data.

    A durable engine would otherwise fail, and may retry, the operation instead of passing the
    exception to the run. Only the exact types in `_CARRIED_ERRORS` are carried.
    """

    kind: str
    args: list[Any] = field(default_factory=list[Any])
    metadata: dict[str, Any] | None = None
    live: Annotated[object, Field(exclude=True)] = field(default=None, repr=False, compare=False)
    """The exception itself, kept in-process only: it is neither serialized nor pickled."""

    def __getstate__(self) -> dict[str, Any]:
        """Drop the live exception, so an unpickled record rebuilds it from its fields."""
        return {**self.__dict__, 'live': None}

    @classmethod
    def carry(cls, error: Exception) -> RaisedGuardError | None:
        """Describe `error` as data, or return `None` for a type that is not carried."""
        if type(error) is ToolBlocked:
            raised = cls('ToolBlocked', [error.tool_name, error.reason])
        elif type(error) is ApprovalRequired:
            raised = cls('ApprovalRequired', metadata=error.metadata)
        elif _CARRIED_ERRORS.get(type(error).__name__) is type(error):
            raised = cls(type(error).__name__, list(error.args))
        else:
            return None
        raised.live = error
        return raised

    def error(self) -> Exception:
        """The exception the guard raised: the original in-process, a rebuilt one after a durable boundary."""
        if isinstance(self.live, Exception):
            return self.live
        if self.kind == 'ApprovalRequired':
            return ApprovalRequired(metadata=self.metadata)
        return _CARRIED_ERRORS[self.kind](*self.args)


def _encoded_fields(record: RecordedVerdict | GuardrailResult | RaisedGuardError) -> dict[str, object]:
    """A record's fields as its JSON schema has them: without an unset `replacement` or the `live` exception."""
    # Mirrors the `exclude_if` on `GuardrailResult.replacement` and the `exclude` on `RaisedGuardError.live`.
    encoded: dict[str, object] = {}
    for spec in fields(record):
        value: object = getattr(record, spec.name)
        if spec.name == 'live' or value is _UNSET:
            continue
        nested = isinstance(value, (GuardrailResult, RaisedGuardError))
        encoded[spec.name] = _encoded_fields(value) if nested else value
    return encoded


@dataclass
class RecordedVerdict:
    """What a guard chain's durable operation records: its verdict, or the exception it raised.

    `replacement_type` names a replacement's type when it is not plain JSON data, so a replacement
    a JSON transport flattened is rebuilt as the value it replaces, and only then.
    """

    __pydantic_serializer__: ClassVar = SchemaSerializer(
        core_schema.any_schema(serialization=core_schema.plain_serializer_function_ser_schema(_encoded_fields)),
        config=core_schema.CoreConfig(ser_json_inf_nan='constants'),  # `to_json`'s own default
    )
    """What `pydantic_core.to_json` uses when it is given no type, as by Temporal's payload converter.

    Given no type, `pydantic-core` looks this attribute up on the value it serializes.
    Without it, `to_json` reaches the unset `replacement` and the `live` exception, and fails on them.
    Serializing through the declared type, as the other engines do, doesn't use it.
    """

    verdict: GuardrailResult | None = None
    position: int = 0
    replacement_type: str | None = None
    raised: RaisedGuardError | None = None


async def record_verdict(evaluation: Awaitable[tuple[GuardrailResult, int]]) -> RecordedVerdict:
    """Await a guard chain inside its durable operation, returning a carried exception as data."""
    try:
        verdict, position = await evaluation
    except Exception as error:
        if (raised := RaisedGuardError.carry(error)) is None:
            raise
        return RecordedVerdict(raised=raised)
    replacement_type = None
    if verdict.action == 'replace' and not isinstance(verdict.replacement, _JSON_TYPES):
        replacement_type = _type_name(type(verdict.replacement))
    return RecordedVerdict(verdict, position, replacement_type=replacement_type)


def _type_name(cls: type) -> str:
    return f'{cls.__module__}.{cls.__qualname__}'


def replay_verdict(recorded: RecordedVerdict, original: object) -> tuple[GuardrailResult, int]:
    """Raise the exception a guard chain raised, or return its verdict with a flattened replacement rebuilt."""
    if recorded.raised is not None:
        raise recorded.raised.error()
    verdict = recorded.verdict
    assert verdict is not None
    original_type = type(original)
    if recorded.replacement_type == _type_name(original_type) and not isinstance(verdict.replacement, original_type):
        verdict = GuardrailResult.replace(TypeAdapter(original_type).validate_python(verdict.replacement))
    return verdict, recorded.position


def guard_at(guard: GuardCallable | Sequence[GuardCallable], position: int) -> GuardCallable | None:
    """The guard at `position` in a `guard` field, or `None` when the chain is shorter.

    It only names a guard on a span, so it never raises: a durable run replays the position
    recorded with its verdict, not the guard, so the chain can have changed since. The verdict
    still applies as it did before; the span names the guard now at that position, a different
    one if the chain was reordered, or none if it is now shorter.
    """
    guards = tuple(guard) if is_guard_chain(guard) else (guard,)
    return guards[position] if position < len(guards) else None


def decision_attributes(
    direction: GuardrailDirection,
    action: SpanAction,
    *,
    guard: GuardCallable | None,
    position: int | None,
    tool_name: str | None,
) -> dict[str, str | int]:
    """Attributes every guardrail span carries, regardless of content settings.

    `pydantic_ai.guardrail.guard` is the deciding guard's qualified name, defined by code, never by its `repr`,
    which can show bound arguments such as keys. It is left out when `guard` is `None` (see `guard_at`).
    `pydantic_ai.guardrail.position` is its index in the chain, left out when `position` is `None`.
    """
    attributes: dict[str, str | int] = {
        'pydantic_ai.guardrail.direction': direction,
        'pydantic_ai.guardrail.action': action,
    }
    if guard is not None:
        attributes['pydantic_ai.guardrail.guard'] = _guard_name(guard)
    if position is not None:
        attributes['pydantic_ai.guardrail.position'] = position
    if tool_name is not None:
        attributes['gen_ai.tool.name'] = tool_name
    return attributes


def trace_block(
    ctx: RunContext[AgentDepsT],
    *,
    direction: GuardrailDirection,
    guard: GuardCallable | None,
    message: str,
    position: int | None = None,
    tool_name: str | None = None,
) -> None:
    """Record a zero-duration span marking a guardrail refusal by `guard`, at `position` in its chain.

    A tool guardrail passes no `position`: each of its stages takes a single guard.

    The refusal message is attached only when `ctx.trace_include_content` is
    set -- it can quote sensitive content from the guarded value, and ops
    audiences are broader than the user who sees the refusal text.
    """
    ctx.instrumentation.record_decision(
        f'guardrail blocked {direction}',
        attributes=decision_attributes(direction, 'block', guard=guard, position=position, tool_name=tool_name),
        content={'pydantic_ai.guardrail.message': message},
    )


def trace_retry(
    ctx: RunContext[AgentDepsT],
    *,
    direction: GuardrailDirection,
    guard: GuardCallable | None,
    position: int,
    message: str,
) -> None:
    """Record a zero-duration span marking a guardrail sending the value back to the model to try again.

    Without it a retry leaves no trace of the guard: the run's only sign is a second model request.
    The retry message, which can quote the value, is content.
    """
    ctx.instrumentation.record_decision(
        f'guardrail retried {direction}',
        attributes=decision_attributes(direction, 'retry', guard=guard, position=position, tool_name=None),
        content={'pydantic_ai.guardrail.message': message},
    )


def trace_redaction(
    ctx: RunContext[AgentDepsT],
    *,
    direction: GuardrailDirection,
    replacement: object,
    tool_name: str | None = None,
) -> None:
    """Record a zero-duration span marking a guardrail redaction.

    It names no guard or position: several guards in a chain can each replace part of the value.

    The replacement value is attached only when `ctx.trace_include_content` is
    set, and only then turned into text (JSON unless it is already text), since
    serializing a guard's replacement can raise or be costly. The original value never is: it is the content the
    guard removed. This covers this span only: core spans opened before the
    guard ran, such as a tool call's `execute_tool` span, can record the original.
    """
    ctx.instrumentation.record_decision(
        f'guardrail redacted {direction}',
        attributes=decision_attributes(direction, 'replace', guard=None, position=None, tool_name=tool_name),
        content={
            'pydantic_ai.guardrail.replacement': replacement
            if isinstance(replacement, str)
            else to_json(replacement, fallback=str).decode()
        }
        if ctx.trace_include_content
        else None,
    )


def trace_approval(
    ctx: RunContext[AgentDepsT],
    *,
    direction: GuardrailDirection,
    guard: GuardCallable | None,
    tool_name: str,
    tool_call_id: str,
    args: object,
) -> None:
    """Record a zero-duration span marking a tool call deferred for approval.

    It names the guard that asked for approval and carries the call id, to correlate
    with the `DeferredToolRequests` an application answers, and the arguments when
    `trace_include_content` allows it. In an instrumented run the call's `execute_tool`
    span records the deferral too.
    """
    ctx.instrumentation.record_decision(
        f'guardrail deferred {direction}',
        attributes={
            **decision_attributes(direction, 'approve', guard=guard, position=None, tool_name=tool_name),
            'gen_ai.tool.call.id': tool_call_id,
        },
        content={'pydantic_ai.guardrail.arguments': to_json(args, fallback=str).decode()}
        if ctx.trace_include_content
        else None,
    )

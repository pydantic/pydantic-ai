from __future__ import annotations as _annotations

import inspect
import json
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Awaitable, Callable, Container, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from types import FunctionType, MethodType, NoneType
from typing import TYPE_CHECKING, Any, Generic, Literal, NewType, Self, cast, get_args, get_origin, overload

import pydantic_core
from pydantic import BaseModel, Json, TypeAdapter, ValidationError, create_model
from pydantic._internal import _generics
from pydantic_core import (
    ErrorDetails,
    InitErrorDetails,
    PydanticCustomError,
    PydanticSerializationError,
    SchemaValidator,
    to_json,
)
from typing_extensions import TypedDict, TypeForm, TypeVar, is_typeddict
from typing_inspection import typing_objects

from pydantic_ai._utils import get_function_type_hints

from . import _function_schema, _utils, messages as _messages
from ._json_schema_validation import VALIDATING_PARTIAL_OUTPUT
from ._run_context import AgentDepsT, RunContext
from .exceptions import ModelRetry, ToolRetryError, UnexpectedModelBehavior, UserError
from .messages import _PYDANTIC_AI_METADATA_KEY  # pyright: ignore[reportPrivateUsage]
from .output import (
    DEFAULT_OUTPUT_TOOL_NAME,
    NativeOutput,
    OutputContext,
    OutputDataT,
    OutputMode,
    OutputObjectDefinition,
    OutputSpec,
    OutputTypeOrFunction,
    PendingModelResponse,
    PromptedOutput,
    TextOutput,
    TextOutputFunc,
    ToolOutput,
    _ChoicesActions,  # type: ignore[reportPrivateUsage]
    _NoneOutput,  # type: ignore[reportPrivateUsage]
    _OutputSpecItem,  # type: ignore[reportPrivateUsage]
)
from .tools import DeferredToolRequests, GenerateToolJsonSchema, ObjectJsonSchema, ToolDefinition
from .toolsets.abstract import OUTPUT_TOOLSET_ID, AbstractToolset, ToolsetTool

if TYPE_CHECKING:
    from .capabilities.abstract import AbstractCapability, RawOutput

T = TypeVar('T')
"""An invariant TypeVar."""
OutputDataT_inv = TypeVar('OutputDataT_inv', default=str)
"""
An invariant type variable for the result data of a model.

We need to use an invariant typevar for `OutputValidator` and `OutputValidatorFunc` because the output data type is used
in both the input and output of a `OutputValidatorFunc`. This can theoretically lead to some issues assuming that types
possessing OutputValidator's are covariant in the result data type, but in practice this is rarely an issue, and
changing it would have negative consequences for the ergonomics of the library.

At some point, it may make sense to change the input to OutputValidatorFunc to be `Any` or `object` as doing that would
resolve these potential variance issues.
"""

OutputValidatorFunc = (
    Callable[[RunContext[AgentDepsT], OutputDataT_inv], OutputDataT_inv]
    | Callable[[RunContext[AgentDepsT], OutputDataT_inv], Awaitable[OutputDataT_inv]]
    | Callable[[OutputDataT_inv], OutputDataT_inv]
    | Callable[[OutputDataT_inv], Awaitable[OutputDataT_inv]]
)
"""
A function that always takes and returns the same type of data (which is the result type of an agent run), and:

* may or may not take [`RunContext`][pydantic_ai.tools.RunContext] as a first argument
* may or may not be async

Usage `OutputValidatorFunc[AgentDepsT, T]`.
"""


DEFAULT_OUTPUT_TOOL_DESCRIPTION = 'The final response which ends this conversation'


def _build_output_handlers(
    processor: BaseOutputProcessor[OutputDataT],
    *,
    run_context: RunContext[AgentDepsT],
    allow_partial: bool,
    wrap_validation_errors: bool,
) -> tuple[
    Callable[[RawOutput], Awaitable[Any]],
    Callable[[Any], Awaitable[Any]],
]:
    """Build validate and process handlers that delegate to `processor.hook_validate`/`hook_execute`.

    Output hooks see the **semantic value** (what the model was asked to produce), not the
    internal dict-wrapped shape used by Pydantic validation. Each processor decides what its
    semantic value looks like via its `hook_validate`/`hook_execute` methods, and opaque
    per-invocation state (e.g. the resolved union member) flows through the closure.
    """
    state: Any = None

    async def do_validate(data: RawOutput) -> Any:
        nonlocal state
        semantic, state = processor.hook_validate(data, run_context=run_context, allow_partial=allow_partial)
        return semantic

    async def do_process(output: Any) -> Any:
        return await processor.hook_execute(
            output, state, run_context=run_context, wrap_validation_errors=wrap_validation_errors
        )

    return do_validate, do_process


def _isinstance_maybe_generic(value: object, type_: type[Any] | NewType) -> bool:
    """`isinstance(value, type_)` that also works for generics like `list[Bar]`, `Literal[...]` and `Annotated[Bar, ...]`.

    `isinstance(x, list[Bar])` raises `TypeError`; we fall back to the generic origin
    (here `list`), so union output resolution still matches the collection type when the
    element type can't be checked at runtime. A `TypedDict`, generic or not, matches a `dict`,
    a `NewType` matches the type it wraps, a union matches what any of its members matches,
    and a type alias matches what the type it aliases matches.
    """
    type_ = _utils.unwrap_annotated(type_)
    if typing_objects.is_typealiastype(alias := get_origin(type_) or type_):
        # `isinstance` can't check a type alias; its values are those of the type it aliases, with a subscripted
        # generic alias's arguments substituted the way Pydantic substitutes them to validate it.
        try:
            return _isinstance_maybe_generic(
                value, _generics.replace_types(alias.__value__, _generics.get_standard_typevars_map(type_))
            )
        except TypeError:
            # The aliased type is one neither `isinstance` nor its origin can check, like `Final[int]`.
            return False
    if union_args := _utils.get_union_args(type_):
        # `isinstance` can't check a union with a member it can't check, nor, on Python 3.11-3.13, its `Union` origin.
        return any(_isinstance_maybe_generic(value, arg) for arg in union_args)
    if get_origin(type_) is Literal:
        # `isinstance` can't check a `Literal`, nor its origin; a value matches it if it's one of its values.
        return value in get_args(type_)
    if typing_objects.is_newtype(type_):
        # `isinstance` can't check a `NewType`; its values are instances of the type it wraps.
        try:
            return _isinstance_maybe_generic(value, type_.__supertype__)
        except TypeError:
            # The wrapped type is one neither `isinstance` nor its origin can check, like `Final[int]`.
            return False
    if is_typeddict(get_origin(type_) or type_):
        # `isinstance` can't check a `TypedDict`, nor the origin of a parametrized generic one;
        # its values are plain dicts.
        return isinstance(value, dict)
    try:
        return isinstance(value, type_)
    except TypeError:
        origin = get_origin(type_)
        return origin is not None and isinstance(value, origin)


def is_incomplete_json(error: BaseException | None) -> bool:
    """Whether `error` is the `ValidationError` for JSON that ends before it's complete, as cut-off output does.

    A schema or an output validator rejecting JSON that parsed raises a different error, which keeps its retry.
    """
    return isinstance(error, ValidationError) and any(detail['type'] == 'json_invalid' for detail in error.errors())


def are_tool_call_args_cut_off(call: _messages.ToolCallPart) -> bool:
    """Whether the arguments of a tool call the token limit ended on were cut off before they were complete.

    That's JSON that doesn't parse, or no arguments at all: Anthropic sends `{}` for a tool call it cut off,
    and no input when streamed. JSON that parsed keeps its retry when the schema or an output validator rejects it.
    """
    args = call.args
    if not args:
        return True
    if isinstance(args, str):
        try:
            pydantic_core.from_json(args)
        except ValueError:
            return True
    return False


# Internal, not public API: on a streamed response recorded as `'incomplete'`, the ids of the tool calls whose own
# block the provider ended before the stream stopped, so for those only the terminal event is missing. A response
# without the record, such as one from a provider that has no such signal or from a client-supplied history, counts
# every one of its tool calls as cut off.
_FINISHED_TOOL_CALL_IDS_KEY = 'finished_tool_call_ids'


def mark_tool_calls_finished(metadata: dict[str, Any] | None, tool_call_ids: Iterable[str]) -> dict[str, Any]:
    """Return a copy of `metadata` recording that these tool calls finished before the response's stream stopped."""
    namespace = (metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
    return {
        **(metadata or {}),
        _PYDANTIC_AI_METADATA_KEY: {
            **(namespace if _utils.is_str_dict(namespace) else {}),
            _FINISHED_TOOL_CALL_IDS_KEY: list(tool_call_ids),
        },
    }


def _finished_tool_call_ids(response: _messages.ModelResponse) -> set[str]:
    """The ids `mark_tool_calls_finished` recorded on the response, if any."""
    namespace = (response.metadata or {}).get(_PYDANTIC_AI_METADATA_KEY)
    ids = namespace.get(_FINISHED_TOOL_CALL_IDS_KEY) if _utils.is_str_dict(namespace) else None
    if not isinstance(ids, list):
        return set()
    return {i for i in cast(list[object], ids) if isinstance(i, str)}


def is_tool_call_cut_off(response: _messages.ModelResponse, call: _messages.ToolCallPart | None = None) -> bool:
    """Whether the response was cut off mid-tool-call, which is decided from the response alone, before any validation.

    When `call` is given, only whether it is a tool call that was cut off. A call can have been cut off in one of
    two ways:

    - `finish_reason == 'length'`: the token limit ended the response, which can only cut off its last tool call.
      That call is cut off when its arguments are empty or JSON that doesn't parse (see `are_tool_call_args_cut_off`).
      Arguments that parse are complete.
    - `state == 'incomplete'`: the stream ended before the provider's terminal event. Every tool call counts as cut
      off even if its arguments parse, unless its own block finished before the stream stopped (the provider sent
      the event that ends it, so only the terminal event is missing), which the response records when it's built.
      A response without that record, such as one from a provider with no such signal, counts every call as cut off.
    """
    cut_off = cut_off_tool_call_ids(response)
    return bool(cut_off) if call is None else call.tool_call_id in cut_off


def cut_off_tool_call_ids(response: _messages.ModelResponse) -> frozenset[str]:
    """The IDs of the response's tool calls that were cut off (see `is_tool_call_cut_off`), found in one pass."""
    if response.finish_reason == 'length':
        last = response.parts[-1] if response.parts else None
        if isinstance(last, _messages.ToolCallPart) and are_tool_call_args_cut_off(last):
            return frozenset((last.tool_call_id,))
        return frozenset()
    if response.state != 'incomplete':
        return frozenset()
    ids = Counter(part.tool_call_id for part in response.parts if isinstance(part, _messages.ToolCallPart))
    # The record is by id, so an id that two tool calls share can't certify either of them.
    finished = {i for i in _finished_tool_call_ids(response) if ids[i] == 1}
    return frozenset(i for i in ids if i not in finished)


def truncated_output_message(max_tokens: int | None) -> str:
    """The error message for structured text output that the token limit cut off into incomplete JSON."""
    return (
        f'Model token limit ({max_tokens or "provider default"}) exceeded while generating structured output, '
        'resulting in incomplete JSON. Increase the `max_tokens` model setting, or simplify the prompt '
        'to result in a shorter response that will fit within the limit.'
    )


def incomplete_tool_call_message(max_tokens: int | None, *, stream_ended: bool = False) -> str:
    """The `IncompleteToolCall` message for a tool call that the token limit, or the end of the stream, cut off.

    With `stream_ended`, the response was recorded as `'incomplete'` rather than reaching a token limit: the stream
    ended before the provider's terminal event, so the tool call can't be known to have finished.
    """
    if stream_ended:
        return (
            'The response stream ended before the provider finished the response, while it was generating a tool call, '
            "so the tool call's arguments may be incomplete and it was not executed."
        )
    return (
        f'Model token limit ({max_tokens or "provider default"}) exceeded while generating a tool call, '
        'resulting in incomplete arguments. Increase the `max_tokens` model setting, or simplify the prompt '
        'to result in a shorter response that will fit within the limit.'
    )


def build_retried_tool_return(
    error: ValidationError | ModelRetry,
    *,
    tool_name: str,
    tool_call_id: str | None = None,
    tool_kind: _messages.ToolPartKind | None = None,
    ui_visibility: _messages.ToolUIVisibility | None = None,
    cause: _messages.ToolRetryCause | None = None,
) -> _messages.ToolReturnPart:
    """Build the result a tool call that has to be retried is answered with.

    This is the exact result the model receives when the agent loop handles the failure, so anything
    else presenting the same failure (an instrumentation span, say) must build it the same way.

    A `ValidationError`'s details travel as structured tool-result content, serialized the same way a
    [`RetryFeedbackPart`][pydantic_ai.messages.RetryFeedbackPart]'s are, so the two channels show the
    model the same JSON: `ctx` is dropped by `include_context=False`, and `input` is kept once per
    distinct value.

    `cause` defaults to what the error says: `'validation_error'` for a `ValidationError`,
    `'model_retry'` for a `ModelRetry`. The tool manager passes its own for a call it rejects before
    the tool runs. `tool_kind` is the call's, so a retried return stays identifiable by kind the way a
    failed or denied one does; a non-success return is never promoted to the kind's typed subclass.
    """
    content: list[dict[str, Any]] | str
    if isinstance(error, ValidationError):
        content = _messages._dump_error_details(  # pyright: ignore[reportPrivateUsage]
            error.errors(include_url=False, include_context=False)
        )
    else:
        content = error.message
    if cause is None:
        cause = 'validation_error' if isinstance(error, ValidationError) else 'model_retry'

    part = _messages.ToolReturnPart(
        tool_name=tool_name,
        content=content,
        tool_kind=tool_kind,
        ui_visibility=ui_visibility,
        outcome='retried',
        retry=_messages.RetryInfo(cause=cause),
    )
    if tool_call_id:
        part.tool_call_id = tool_call_id
    return part


# TODO(v3): remove `retried_return_from_legacy` along with `RetryPromptPart`
def retried_return_from_legacy(
    part: _messages.RetryPromptPart,  # pyright: ignore[reportDeprecated]
    *,
    tool_name: str,
    tool_call_id: str,
    tool_kind: _messages.ToolPartKind | None = None,
    ui_visibility: _messages.ToolUIVisibility | None = None,
) -> _messages.ToolReturnPart:
    """The result a deferred call is answered with when its handler hands back the deprecated part.

    It means what a [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] there means: the retry answers
    this call, so it travels as the call's own result. The part's own `tool_name` and `tool_call_id`
    are ignored, since the call being resolved is the one it answers.
    """
    content = part.content
    return _messages.ToolReturnPart(
        tool_name=tool_name,
        content=content if isinstance(content, str) else _messages._dump_error_details(content),  # pyright: ignore[reportPrivateUsage]
        tool_call_id=tool_call_id,
        tool_kind=tool_kind,
        ui_visibility=ui_visibility,
        outcome='retried',
        retry=_messages.RetryInfo(cause='model_retry' if isinstance(content, str) else 'validation_error'),
    )


def make_retry_signal(e: ValidationError | ModelRetry, run_context: RunContext[Any]) -> ToolRetryError:
    """Build the retry signal for output that failed validation or asked to be retried.

    An output *tool* call answers its own call, so its retry is a tool result. Text, native and
    prompted output have no call to answer, so theirs is harness feedback the model renders in its
    own voice rather than as a fabricated user turn.
    """
    if run_context.tool_name is None:
        if isinstance(e, ValidationError):
            return ToolRetryError(
                _messages.RetryFeedbackPart(
                    content=e.errors(include_url=False, include_context=False),
                    retry=_messages.RetryInfo(cause='validation_error'),
                )
            )
        return ToolRetryError(
            _messages.RetryFeedbackPart(content=e.message, retry=_messages.RetryInfo(cause='model_retry'))
        )

    return ToolRetryError(
        build_retried_tool_return(e, tool_name=run_context.tool_name, tool_call_id=run_context.tool_call_id)
    )


_IN_OUTPUT_PIPELINE: ContextVar[bool] = ContextVar('pydantic_ai.output.in_output_pipeline', default=False)


def in_output_pipeline() -> bool:
    """Whether the current task is validating or processing output, in output hooks, functions or validators."""
    return _IN_OUTPUT_PIPELINE.get()


@contextmanager
def output_pipeline_scope() -> Generator[None]:
    token = _IN_OUTPUT_PIPELINE.set(True)
    try:
        yield
    finally:
        _IN_OUTPUT_PIPELINE.reset(token)


async def run_output_validate_hooks(
    capability: AbstractCapability[AgentDepsT],
    *,
    run_context: RunContext[AgentDepsT],
    output_context: OutputContext,
    output: RawOutput,
    do_validate: Callable[[RawOutput], Awaitable[Any]],
    allow_partial: bool = False,
    wrap_validation_errors: bool = True,
) -> Any:
    """Run `wrap_output_validate` around the complete output-validation lifecycle.

    Validate hooks only fire for structured output that needs parsing.

    `ValidationError` and `ModelRetry` from any hook (before, after, wrap, on_error) are
    caught by the outer handler and converted to `ToolRetryError` when
    `wrap_validation_errors` is True. When False (streaming), errors propagate as-is.
    """

    async def lifecycle(output: RawOutput) -> Any:
        output = await capability.before_output_validate(run_context, output_context=output_context, output=output)

        try:
            validated = await do_validate(output)
        except (ValidationError, ModelRetry) as e:
            if allow_partial:
                raise
            validated = await capability.on_output_validate_error(
                run_context, output_context=output_context, output=output, error=e
            )

        return await capability.after_output_validate(run_context, output_context=output_context, output=validated)

    try:
        with output_pipeline_scope():
            return await capability.wrap_output_validate(
                run_context, output_context=output_context, output=output, handler=lifecycle
            )
    except (ValidationError, ModelRetry) as e:
        if wrap_validation_errors:
            raise make_retry_signal(e, run_context) from e
        raise


async def run_output_process_hooks(
    capability: AbstractCapability[AgentDepsT],
    *,
    run_context: RunContext[AgentDepsT],
    output_context: OutputContext,
    output: Any,
    do_process: Callable[[Any], Awaitable[Any]],
    wrap_validation_errors: bool = True,
) -> Any:
    """Run `wrap_output_process` around the complete output-processing lifecycle.

    Process hooks fire for all output types (text, structured, image) — in every mode,
    including tool output.

    `ValidationError` and `ModelRetry` from any hook (before, after, wrap, on_error) are caught
    by the outer handler and converted to `ToolRetryError` when `wrap_validation_errors` is True.
    When False (streaming), errors propagate as-is.
    """

    async def lifecycle(output: Any) -> Any:
        output = await capability.before_output_process(run_context, output_context=output_context, output=output)

        try:
            result = await do_process(output)
        except ToolRetryError:
            raise  # Control flow, not error
        except ModelRetry:
            raise  # Propagate to outer handler, skip on_output_process_error
        except Exception as e:
            # If the error hook itself raises ValidationError/ModelRetry, it propagates out
            # to the outer handler below, where it's wrapped as ToolRetryError if needed.
            result = await capability.on_output_process_error(
                run_context, output_context=output_context, output=output, error=e
            )

        return await capability.after_output_process(run_context, output_context=output_context, output=result)

    try:
        with output_pipeline_scope():
            return await capability.wrap_output_process(
                run_context, output_context=output_context, output=output, handler=lifecycle
            )
    except ToolRetryError:
        raise  # Already wrapped, propagate
    except (ValidationError, ModelRetry) as e:
        if wrap_validation_errors:
            raise make_retry_signal(e, run_context) from e
        raise


async def run_none_process_hooks(
    *,
    capability: AbstractCapability[AgentDepsT],
    run_context: RunContext[AgentDepsT],
    schema: OutputSchema[Any],
    wrap_validation_errors: bool = True,
    output_validators: Sequence[OutputValidator[AgentDepsT, Any]] = (),
) -> Any:
    """Run output process hooks for a `None` result (empty model response with `allows_none`).

    Output validators run inside process hooks, matching the text/structured/image paths.
    """
    output_context = OutputContext(
        mode='text',
        output_type=type(None),
        object_def=None,
        has_function=False,
        allows_text=schema.allows_text,
        allows_image=schema.allows_image,
        allows_deferred_tools=schema.allows_deferred_tools,
    )

    async def do_process(output: Any) -> Any:
        result = output
        for validator in output_validators:
            result = await validator.validate(result, run_context)
        return result

    return await run_output_process_hooks(
        capability,
        run_context=run_context,
        output_context=output_context,
        output=None,
        do_process=do_process,
        wrap_validation_errors=wrap_validation_errors,
    )


async def run_image_process_hooks(
    image: _messages.BinaryImage,
    *,
    capability: AbstractCapability[AgentDepsT],
    run_context: RunContext[AgentDepsT],
    schema: OutputSchema[Any],
    wrap_validation_errors: bool = True,
    output_validators: Sequence[OutputValidator[AgentDepsT, Any]] = (),
) -> Any:
    """Run output process hooks for image output (no validate hooks — nothing to parse).

    Output validators run inside process hooks, consistent with text/structured output.
    """
    output_context = OutputContext(
        mode='image',
        output_type=_messages.BinaryImage,
        object_def=None,
        has_function=False,
        allows_text=schema.allows_text,
        allows_image=True,
        allows_deferred_tools=schema.allows_deferred_tools,
    )

    async def do_process(output: Any) -> Any:
        result = output
        for validator in output_validators:
            result = await validator.validate(result, run_context)
        return result

    return await run_output_process_hooks(
        capability,
        run_context=run_context,
        output_context=output_context,
        output=image,
        do_process=do_process,
        wrap_validation_errors=wrap_validation_errors,
    )


async def run_output_with_hooks(
    processor: BaseOutputProcessor[OutputDataT],
    *,
    text: str,
    run_context: RunContext[AgentDepsT],
    capability: AbstractCapability[AgentDepsT],
    schema: OutputSchema[Any],
    allow_partial: bool = False,
    wrap_validation_errors: bool = True,
    output_validators: Sequence[OutputValidator[AgentDepsT, Any]] = (),
) -> OutputDataT:
    """Process output text through the processor with capability output hooks.

    Validate hooks only fire for structured output (BaseObjectOutputProcessor) where
    real parsing occurs. Process hooks fire for all output types.

    Output validators (`@agent.output_validator`) run inside process hooks, ensuring
    `wrap_output_process` wraps the complete output pipeline.
    """
    output_context = processor.get_output_context(schema)
    do_validate, base_do_process = _build_output_handlers(
        processor, run_context=run_context, allow_partial=allow_partial, wrap_validation_errors=wrap_validation_errors
    )

    # Wrap output validators into do_process so they run inside wrap_output_process.
    # Validators use wrap_validation_errors=False — the outer run_output_process_hooks
    # handles wrapping ModelRetry as ToolRetryError when appropriate.
    async def do_process(output: Any) -> Any:
        result = await base_do_process(output)
        for validator in output_validators:
            result = await validator.validate(result, run_context)
        return result

    if isinstance(processor, BaseObjectOutputProcessor):
        # Structured output: fire validate hooks (real parsing) then process hooks
        validated = await run_output_validate_hooks(
            capability,
            run_context=run_context,
            output_context=output_context,
            output=text,
            do_validate=do_validate,
            allow_partial=allow_partial,
            wrap_validation_errors=wrap_validation_errors,
        )
    else:
        # Text output: no real validation, just pass through the text
        validated = await do_validate(text)

    result = await run_output_process_hooks(
        capability,
        run_context=run_context,
        output_context=output_context,
        output=validated,
        do_process=do_process,
        wrap_validation_errors=wrap_validation_errors,
    )

    return cast(OutputDataT, result)


async def execute_output_function(
    function_schema: _function_schema.FunctionSchema,
    *,
    run_context: RunContext[AgentDepsT],
    args: dict[str, Any],
    wrap_validation_errors: bool = True,
) -> Any:
    """Execute an output function with error handling, converting `ModelRetry` to `ToolRetryError`.

    Tracing for output-function execution is provided by the
    [`Instrumentation`][pydantic_ai.capabilities.Instrumentation] capability's
    `wrap_output_process` hook — this function executes the function plain.

    Args:
        function_schema: The function schema containing the function to execute
        run_context: The current run context containing tool information
        args: Arguments to pass to the function
        wrap_validation_errors: If True, wrap `ModelRetry` exceptions in `ToolRetryError`

    Returns:
        The result of the function execution

    Raises:
        ToolRetryError: When `wrap_validation_errors` is True and a `ModelRetry` is caught
        ModelRetry: When `wrap_validation_errors` is False and a `ModelRetry` occurs
    """
    try:
        return await function_schema.call(args, run_context)
    except ModelRetry as r:
        if wrap_validation_errors:
            # Only text, native and prompted output wrap here: an output *tool* call reaches this
            # with `wrap_validation_errors=False` and rebuilds the retry from its own call in
            # `make_retry_signal`, so there is never a call for this one to answer.
            raise ToolRetryError(
                _messages.RetryFeedbackPart(content=r.message, retry=_messages.RetryInfo(cause='model_retry'))
            ) from r
        else:
            raise


async def execute_choice_action(action: Callable[[], Any]) -> Any:
    """Call the action the model picked from a `Choices` set.

    The action takes no arguments and may be async; a plain `def` runs in a thread the way an output
    function's does, and may still return an awaitable. A `ModelRetry` it raises propagates to the output
    process hooks, which turn it into a retry prompt exactly as they do for an output function.
    """
    if _utils.is_async_callable(action):
        return await action()
    return await _utils.await_maybe(await _utils.run_in_executor(action))


@dataclass
class OutputValidator(Generic[AgentDepsT, OutputDataT_inv]):
    function: OutputValidatorFunc[AgentDepsT, OutputDataT_inv]
    _takes_ctx: bool = field(init=False)
    _is_async: bool = field(init=False)

    def __post_init__(self):
        self._takes_ctx = len(inspect.signature(self.function).parameters) > 1
        self._is_async = _utils.is_async_callable(self.function)

    async def validate(
        self,
        result: T,
        run_context: RunContext[AgentDepsT],
    ) -> T:
        """Run the validator function on `result`.

        Propagates `ModelRetry` raised by the user's validator unwrapped; the caller
        (`run_output_process_hooks`, `stream_text`, etc.) decides whether to wrap in
        `ToolRetryError` for retry handling or re-raise.
        """
        if self._takes_ctx:
            args = run_context, result
        else:
            args = (result,)

        if self._is_async:
            function = cast(Callable[[Any], Awaitable[T]], self.function)
            return await function(*args)
        # A plain `def` may still return an awaitable, which `run_in_executor` would leave un-awaited.
        function = cast(Callable[[Any], T | Awaitable[T]], self.function)
        return await _utils.await_maybe(await _utils.run_in_executor(function, *args))


@dataclass(kw_only=True)
class OutputSchema(ABC, Generic[OutputDataT]):
    allows_none: bool
    text_processor: BaseOutputProcessor[OutputDataT] | None = None
    toolset: OutputToolset[Any] | None = None
    object_def: OutputObjectDefinition | None = None
    allows_deferred_tools: bool = False
    allows_image: bool = False
    allows_pending_model_response: bool = False

    @property
    def mode(self) -> OutputMode:
        raise NotImplementedError()

    @property
    def allows_text(self) -> bool:
        return self.text_processor is not None

    @classmethod
    def build(
        cls,
        output_spec: OutputSpec[OutputDataT],
        *,
        name: str | None = None,
        description: str | None = None,
        strict: bool | None = None,
    ) -> OutputSchema[OutputDataT]:
        """Build an OutputSchema dataclass from an output type."""
        outputs = _flatten_output_spec(output_spec)
        # A pending response isn't something the model outputs, so it doesn't shape the output mode or schema.
        allows_pending_model_response = PendingModelResponse in outputs
        if allows_pending_model_response:
            outputs = [output for output in outputs if output is not PendingModelResponse]
            if len(outputs) == 0:
                raise UserError('At least one output type must be provided other than `PendingModelResponse`.')
        schema = cls._build(outputs, name=name, description=description, strict=strict)
        schema.allows_pending_model_response = allows_pending_model_response
        return schema

    @classmethod
    def _build(
        cls,
        outputs: Sequence[_OutputSpecItem[OutputDataT]],
        *,
        name: str | None,
        description: str | None,
        strict: bool | None,
    ) -> OutputSchema[OutputDataT]:
        none_outputs, outputs = _split_none_outputs(outputs)
        allows_none = bool(none_outputs)

        allows_deferred_tools = DeferredToolRequests in outputs
        if allows_deferred_tools:
            outputs = [output for output in outputs if output is not DeferredToolRequests]
            if len(outputs) == 0:
                raise UserError('At least one output type must be provided other than `DeferredToolRequests`.')

        allows_image = _messages.BinaryImage in outputs
        if allows_image:
            outputs = [output for output in outputs if output is not _messages.BinaryImage]

        if output := next((output for output in outputs if isinstance(output, NativeOutput)), None):  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
            return NativeOutputSchema(
                template=output.template,
                processor=cls._build_processor(
                    _structured_text_outputs(output.outputs, outputs, marker='NativeOutput', kind='native'),  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
                    name=output.name,
                    description=output.description,
                    strict=output.strict,
                ),
                allows_deferred_tools=allows_deferred_tools,
                allows_image=allows_image,
                allows_none=allows_none,
            )
        elif output := next((output for output in outputs if isinstance(output, PromptedOutput)), None):  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
            return PromptedOutputSchema(
                template=output.template,
                processor=cls._build_processor(
                    _structured_text_outputs(output.outputs, outputs, marker='PromptedOutput', kind='prompted'),  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
                    name=output.name,
                    description=output.description,
                ),
                allows_deferred_tools=allows_deferred_tools,
                allows_image=allows_image,
                allows_none=allows_none,
            )

        return cls._build_unmarked(
            outputs,
            none_outputs,
            name=name,
            description=description,
            strict=strict,
            allows_deferred_tools=allows_deferred_tools,
            allows_image=allows_image,
            allows_none=allows_none,
        )

    @classmethod
    def _build_unmarked(
        cls,
        outputs: Sequence[_OutputSpecItem[OutputDataT]],
        none_outputs: Sequence[_OutputSpecItem[OutputDataT]],
        *,
        name: str | None,
        description: str | None,
        strict: bool | None,
        allows_deferred_tools: bool,
        allows_image: bool,
        allows_none: bool,
    ) -> OutputSchema[OutputDataT]:
        """Build the schema for outputs that no `NativeOutput` or `PromptedOutput` marker wraps."""
        text_outputs, tool_outputs, other_outputs = _partition_outputs(outputs)

        # If `None` is allowed and we're building output tools, expose `NoneType` as its own
        # output tool so the model can commit to `None` through the structured schema alongside
        # any other output types, matching how the model would pick between them.
        if allows_none and (tool_outputs or other_outputs):
            none_output = next((output for output in none_outputs if output not in (NoneType, None)), NoneType)
            other_outputs.append(cast(OutputTypeOrFunction[OutputDataT], none_output))

        toolset = OutputToolset.build(tool_outputs + other_outputs, name=name, description=description, strict=strict)

        if (text_processor := _text_processor(text_outputs)) is not None:
            if toolset:
                return ToolOutputSchema(
                    toolset=toolset,
                    text_processor=text_processor,
                    allows_deferred_tools=allows_deferred_tools,
                    allows_image=allows_image,
                    allows_none=allows_none,
                )
            else:
                return TextOutputSchema(
                    text_processor=text_processor,
                    allows_deferred_tools=allows_deferred_tools,
                    allows_image=allows_image,
                    allows_none=allows_none,
                )

        if len(tool_outputs) > 0:
            return ToolOutputSchema(
                toolset=toolset,
                allows_deferred_tools=allows_deferred_tools,
                allows_image=allows_image,
                allows_none=allows_none,
            )

        if len(other_outputs) > 0:
            return AutoOutputSchema(
                processor=cls._build_processor(other_outputs, name=name, description=description, strict=strict),
                toolset=toolset,
                allows_deferred_tools=allows_deferred_tools,
                allows_image=allows_image,
                allows_none=allows_none,
            )

        if allows_image:
            return ImageOutputSchema(allows_deferred_tools=allows_deferred_tools, allows_none=allows_none)

        raise UserError('At least one output type must be provided.')

    @staticmethod
    def _build_processor(
        outputs: Sequence[OutputTypeOrFunction[OutputDataT]],
        name: str | None = None,
        description: str | None = None,
        strict: bool | None = None,
    ) -> BaseObjectOutputProcessor[OutputDataT]:
        outputs = _flatten_output_spec(outputs)
        if len(outputs) == 1:
            return ObjectOutputProcessor(output=outputs[0], name=name, description=description, strict=strict)

        return UnionOutputProcessor(outputs=outputs, strict=strict, name=name, description=description)


@dataclass(init=False)
class AutoOutputSchema(OutputSchema[OutputDataT]):
    processor: BaseObjectOutputProcessor[OutputDataT]

    def __init__(
        self,
        processor: BaseObjectOutputProcessor[OutputDataT],
        toolset: OutputToolset[Any] | None,
        allows_deferred_tools: bool,
        allows_image: bool,
        allows_none: bool,
    ):
        # We set a toolset here as they're checked for name conflicts with other toolsets in the Agent constructor.
        # At that point we may not know yet what output mode we're going to use if no model was provided or it was deferred until agent.run time,
        # but we cover ourselves just in case we end up using the tool output mode.
        super().__init__(
            toolset=toolset,
            object_def=processor.object_def,
            text_processor=processor,
            allows_deferred_tools=allows_deferred_tools,
            allows_image=allows_image,
            allows_none=allows_none,
        )
        self.processor = processor

    @property
    def mode(self) -> OutputMode:
        return 'auto'


@dataclass(init=False)
class TextOutputSchema(OutputSchema[OutputDataT]):
    def __init__(
        self,
        *,
        text_processor: TextOutputProcessor[OutputDataT],
        allows_deferred_tools: bool,
        allows_image: bool,
        allows_none: bool,
    ):
        super().__init__(
            text_processor=text_processor,
            allows_deferred_tools=allows_deferred_tools,
            allows_image=allows_image,
            allows_none=allows_none,
        )

    @property
    def mode(self) -> OutputMode:
        return 'text'


class ImageOutputSchema(OutputSchema[OutputDataT]):
    def __init__(self, *, allows_deferred_tools: bool, allows_none: bool):
        super().__init__(allows_deferred_tools=allows_deferred_tools, allows_image=True, allows_none=allows_none)

    @property
    def mode(self) -> OutputMode:
        return 'image'


@dataclass(init=False)
class StructuredTextOutputSchema(OutputSchema[OutputDataT], ABC):
    processor: BaseObjectOutputProcessor[OutputDataT]
    template: str | Literal[False] | None

    def __init__(
        self,
        *,
        template: str | Literal[False] | None = None,
        processor: BaseObjectOutputProcessor[OutputDataT],
        allows_deferred_tools: bool,
        allows_image: bool,
        allows_none: bool,
    ):
        super().__init__(
            text_processor=processor,
            object_def=processor.object_def,
            allows_deferred_tools=allows_deferred_tools,
            allows_image=allows_image,
            allows_none=allows_none,
        )
        self.processor = processor
        self.template = template

    @classmethod
    def build_instructions(cls, template: str, object_def: OutputObjectDefinition) -> str:
        """Build instructions from a template and an object definition."""
        schema = object_def.json_schema.copy()
        if object_def.name:
            schema['title'] = object_def.name
        if object_def.description:
            schema['description'] = object_def.description

        if '{schema}' not in template:
            template = '\n\n'.join([template, '{schema}'])

        return template.format(schema=json.dumps(schema))


class NativeOutputSchema(StructuredTextOutputSchema[OutputDataT]):
    @property
    def mode(self) -> OutputMode:
        return 'native'


@dataclass(init=False)
class PromptedOutputSchema(StructuredTextOutputSchema[OutputDataT]):
    @property
    def mode(self) -> OutputMode:
        return 'prompted'


@dataclass(init=False)
class ToolOutputSchema(OutputSchema[OutputDataT]):
    def __init__(
        self,
        *,
        toolset: OutputToolset[Any] | None,
        text_processor: BaseOutputProcessor[OutputDataT] | None = None,
        allows_deferred_tools: bool,
        allows_image: bool,
        allows_none: bool,
    ):
        super().__init__(
            toolset=toolset,
            allows_deferred_tools=allows_deferred_tools,
            text_processor=text_processor,
            allows_image=allows_image,
            allows_none=allows_none,
        )

    @property
    def mode(self) -> OutputMode:
        return 'tool'


class BaseOutputProcessor(ABC, Generic[OutputDataT]):
    def validate(
        self,
        data: str | dict[str, Any] | None,
        *,
        allow_partial: bool = False,
        validation_context: Any | None = None,
    ) -> Any:
        """Validate/parse raw output. Default: identity (returns data as-is)."""
        return data

    async def call(
        self,
        output: Any,
        *,
        run_context: RunContext[AgentDepsT],
        wrap_validation_errors: bool = True,
    ) -> Any:
        """Execute output function on validated output. Default: identity (returns output as-is)."""
        return output

    def hook_validate(
        self,
        data: str | dict[str, Any] | None,
        *,
        run_context: RunContext[AgentDepsT],
        allow_partial: bool = False,
    ) -> tuple[Any, Any]:
        """Validate raw data and return `(semantic_value, state)`.

        `semantic_value` is what output hooks see — the logical value the model was asked to
        produce (e.g., `MyModel(...)`, `42`, the input to a single-arg output function).
        `state` is opaque per-invocation data that `hook_execute` needs to complete processing
        (e.g., the resolved union member), or `None` if unused.

        Default: runs `self.validate()` and returns the result as the semantic value.
        """
        validated = self.validate(data, allow_partial=allow_partial, validation_context=run_context.validation_context)
        return validated, None

    async def hook_execute(
        self,
        semantic: Any,
        state: Any,
        *,
        run_context: RunContext[AgentDepsT],
        wrap_validation_errors: bool = True,
    ) -> Any:
        """Execute the post-validation stage on a (possibly hook-modified) semantic value.

        `state` is the second element of the tuple returned by `hook_validate`.
        Default: calls `self.call()` with the semantic value.
        """
        return await self.call(semantic, run_context=run_context, wrap_validation_errors=wrap_validation_errors)

    @abstractmethod
    def get_output_context(
        self,
        schema: OutputSchema[Any],
        *,
        mode: OutputMode | None = None,
        tool_call: _messages.ToolCallPart | None = None,
        tool_def: ToolDefinition | None = None,
    ) -> OutputContext:
        """Return context information about this processor for output hooks.

        `schema` provides the run-wide output configuration (what the schema accepts).
        `mode` overrides the reported mode for the current dispatch path (e.g. `'tool'`
        when validating an output tool call within an `'auto'` schema); defaults to
        `schema.mode`.
        """
        raise NotImplementedError()


def _output_type_name(output: Any) -> str | None:
    """What to call an output type where its name is shown to the model.

    `NoneType` is Python's name for the type of `None`; `None` is what the user wrote. A model offered
    `final_result_NoneType` has to know a Python implementation detail to read it as "no answer", so the
    route is named for the value instead. Both spellings arrive here: `int | None` resolves to the type,
    while `ToolOutput(None)` and a bare `None` in a list of output types are unwrapped to the value, which
    has no `__name__` at all and would otherwise leave its route named `final_result_`. An `Annotated[X, ...]`
    is named for `X`: its own `__name__` is `Annotated`, which every annotated member of a union would share.
    """
    output = _utils.unwrap_annotated(output)
    if output is NoneType or output is None:
        return 'None'
    return getattr(output, '__name__', None)


@dataclass(kw_only=True)
class BaseObjectOutputProcessor(BaseOutputProcessor[OutputDataT]):
    object_def: OutputObjectDefinition


@dataclass(init=False)
class ObjectOutputProcessor(BaseObjectOutputProcessor[OutputDataT]):
    output_type: type[Any] | None = None
    """The resolved semantic output type (e.g. `MyModel`, `int`). For output functions,
    this is the function's *input* type — i.e. what the model produces — not its return
    type. `None` only for processors without a resolvable input type."""
    outer_typed_dict_key: str | None = None
    validator: SchemaValidator
    _function_schema: _function_schema.FunctionSchema | None = None
    _choice_values: Mapping[str | int, Any] | None = None
    """What each key of a `Choices` set with callable values stands for, resolved by `call()`."""

    def __init__(
        self,
        output: OutputTypeOrFunction[OutputDataT],
        *,
        name: str | None = None,
        description: str | None = None,
        strict: bool | None = None,
    ):
        self.output_type = None

        if (choices := _ChoicesActions.of(output)) is not None:
            # A `Choices` set with a callable choice value asks for the picked action to be *called*, the way
            # an output function is. A Pydantic validator has nowhere to await, and streaming re-validates a
            # completed value on every later chunk, so the model just picks a key and the value is resolved
            # and called in `call()`, where the framework awaits it once, for the final output.
            self._choice_values = choices.values
            output = choices.keys_type

        if inspect.isfunction(output) or inspect.ismethod(output):
            json_schema = self._function_json_schema(output)
        else:
            json_schema = self._type_json_schema(output)

        if name is None and (json_schema_title := json_schema.get('title', None)):
            name = json_schema_title

        if json_schema_description := json_schema.pop('description', None):
            if description is None:
                description = json_schema_description
            else:
                description = f'{description}. {json_schema_description}'

        super().__init__(
            object_def=OutputObjectDefinition(
                name=name or _output_type_name(output),
                description=description,
                json_schema=json_schema,
                strict=strict,
            )
        )

    def _function_json_schema(self, output: FunctionType | MethodType) -> ObjectJsonSchema:
        """Validate the arguments the output function `output` takes, and return their JSON schema."""
        self._function_schema = _function_schema.function_schema(output, GenerateToolJsonSchema)
        self.validator = self._function_schema.validator
        json_schema = self._function_schema.json_schema
        json_schema['description'] = self._function_schema.description

        # Extract the function's input type (what the model produces) for output_type
        type_hints = _utils.get_function_type_hints(output)
        for hint_name, hint_type in type_hints.items():  # pragma: no branch
            if hint_name != 'return' and not _function_schema.is_call_ctx(hint_type):
                self.output_type = hint_type
                break
        return json_schema

    def _type_json_schema(self, output: OutputTypeOrFunction[OutputDataT]) -> ObjectJsonSchema:
        """Validate a value of the type `output`, and return its JSON schema."""
        self.output_type = cast(type[Any], output)
        json_schema_type_adapter: TypeAdapter[Any]
        validation_type_adapter: TypeAdapter[Any]
        unwrapped_output = _utils.unwrap_annotated(output)
        if _utils.is_model_like(unwrapped_output):
            # Model detection unwraps `Annotated`; Pydantic needs the original metadata-bearing annotation.
            json_schema_type_adapter = validation_type_adapter = TypeAdapter(output)  # pyright: ignore[reportArgumentType]
        else:
            self.outer_typed_dict_key = 'response'
            output_type: type[OutputDataT] = cast(type[OutputDataT], output)

            response_data_typed_dict = TypedDict(  # noqa: UP013
                'response_data_typed_dict',
                {'response': output_type},  # pyright: ignore[reportInvalidTypeForm]
            )
            json_schema_type_adapter = TypeAdapter(response_data_typed_dict)

            # More lenient validator: allow either the native type or a JSON string containing it
            # i.e. `response: OutputDataT | Json[OutputDataT]`, as some models don't follow the schema correctly,
            # e.g. `BedrockConverseModel('us.meta.llama3-2-11b-instruct-v1:0')`
            response_validation_typed_dict = TypedDict(  # noqa: UP013
                'response_validation_typed_dict',
                {'response': output_type | Json[output_type]},  # pyright: ignore[reportInvalidTypeForm]
            )
            validation_type_adapter = TypeAdapter(response_validation_typed_dict)

        # Really a PluggableSchemaValidator, but it's API-compatible
        self.validator = cast(SchemaValidator, validation_type_adapter.validator)
        raw_json_schema = json_schema_type_adapter.json_schema(schema_generator=GenerateToolJsonSchema)
        # `Annotated[Model, Field(...)]` renders as a `$ref` to the model with the annotation's own keywords (`title`,
        # `description`, `examples`, ...) beside it, so keep them when `check_object_json_schema` swaps the `$ref`
        # for the model's own schema.
        annotation_keywords = (
            {k: v for k, v in raw_json_schema.items() if k not in ('$ref', '$defs')}
            if '$ref' in raw_json_schema
            else {}
        )
        json_schema = _utils.check_object_json_schema(raw_json_schema)
        json_schema.update(annotation_keywords)

        if self.outer_typed_dict_key:
            # including `response_data_typed_dict` as a title here doesn't add anything and could confuse the LLM
            json_schema.pop('title')
        return json_schema

    def validate(
        self,
        data: str | dict[str, Any] | None,
        *,
        allow_partial: bool = False,
        validation_context: Any | None = None,
    ) -> dict[str, Any]:
        if isinstance(data, str):
            data = _utils.strip_markdown_fences(data)
        pyd_allow_partial: Literal['off', 'trailing-strings'] = 'trailing-strings' if allow_partial else 'off'
        token = VALIDATING_PARTIAL_OUTPUT.set(allow_partial)
        try:
            if isinstance(data, str):
                return self.validator.validate_json(
                    data or '{}', allow_partial=pyd_allow_partial, context=validation_context
                )
            else:
                return self.validator.validate_python(
                    data or {}, allow_partial=pyd_allow_partial, context=validation_context
                )
        finally:
            VALIDATING_PARTIAL_OUTPUT.reset(token)

    async def call(
        self,
        output: dict[str, Any],
        *,
        run_context: RunContext[AgentDepsT],
        wrap_validation_errors: bool = True,
    ) -> Any:
        if k := self.outer_typed_dict_key:
            output = output[k]

        if self._function_schema:
            output = await execute_output_function(
                self._function_schema,
                run_context=run_context,
                args=output,
                wrap_validation_errors=wrap_validation_errors,
            )
        elif self._choice_values is not None and not run_context.partial_output:
            # Until the pick is final the key stands in for itself: an action runs once, for the final output.
            value = self._choice_values[cast('str | int', output)]
            output = await execute_choice_action(value) if callable(value) else value

        return output

    @property
    def hook_unwrap_key(self) -> str | None:
        """The internal envelope key around a single semantic value, or `None`.

        Output hooks see the **semantic value** the model was asked to produce (e.g. a
        `MyModel` instance, `42`, or the dict the user is producing as `dict[str, str]`).
        Pydantic validation works in dict-shape (`{'response': 42}`, `{'data': my_dict}`)
        for primitive and function-arg cases, so this property returns the key to peel off
        at the hook boundary and re-add when calling the inner processor.

        - `outer_typed_dict_key` — set when wrapping a bare primitive (`output_type=int`,
          `output_type=dict[str, str]`, etc.) so the model produces `{'response': value}`.
          The wrapper key is purely a transport detail; the value's own structure is
          unchanged.
        - `FunctionSchema.single_field_name` — set when the output function takes exactly
          one value-carrying arg (`def f(x: SomeType)`). The wrapper key is the arg name.

        Returns `None` for bare `BaseModel` outputs and multi-arg output functions, where
        the validated value is the semantic value as-is (no envelope to peel).
        """
        if self.outer_typed_dict_key is not None:
            return self.outer_typed_dict_key
        if self._function_schema is not None:
            return self._function_schema.single_field_name
        return None

    def hook_validate(
        self,
        data: str | dict[str, Any] | None,
        *,
        run_context: RunContext[AgentDepsT],
        allow_partial: bool = False,
    ) -> tuple[Any, Any]:
        validated = self.validate(data, allow_partial=allow_partial, validation_context=run_context.validation_context)
        if (k := self.hook_unwrap_key) is None:
            return validated, None
        return validated[k], None

    async def hook_execute(
        self,
        semantic: Any,
        state: Any,
        *,
        run_context: RunContext[AgentDepsT],
        wrap_validation_errors: bool = True,
    ) -> Any:
        # Re-wrap the (possibly hook-modified) semantic value into the internal dict shape `call()` expects.
        # No idempotency check: for `output_type=dict[...]`, the semantic value can itself be a dict
        # that happens to contain the unwrap key.
        if (k := self.hook_unwrap_key) is not None:
            semantic = {k: semantic}
        return await self.call(semantic, run_context=run_context, wrap_validation_errors=wrap_validation_errors)

    def get_output_context(
        self,
        schema: OutputSchema[Any],
        *,
        mode: OutputMode | None = None,
        tool_call: _messages.ToolCallPart | None = None,
        tool_def: ToolDefinition | None = None,
    ) -> OutputContext:
        return OutputContext(
            mode=mode if mode is not None else schema.mode,
            output_type=self.output_type,
            object_def=self.object_def,
            has_function=self._function_schema is not None,
            function_name=getattr(self._function_schema.function, '__name__', None) if self._function_schema else None,
            tool_call=tool_call,
            tool_def=tool_def,
            allows_text=schema.allows_text,
            allows_image=schema.allows_image,
            allows_deferred_tools=schema.allows_deferred_tools,
        )


@dataclass
class _UnionValidatedOutput:
    """Internal wrapper returned by `UnionOutputProcessor.validate()`.

    Holds the resolved union member's kind key and the **semantic value** already
    unwrapped by the inner processor (e.g. a `MyModel` instance or an `int`, not a
    `{'response': ...}` dict). `UnionOutputProcessor.call()` uses `kind` to find the
    right inner processor and rewraps `data` back into that processor's internal dict
    shape before delegating.

    This keeps `self._processors` lookup internal to the union processor — callers
    (validate hooks, `hook_validate`) get clean semantic data without private access.
    """

    kind: str
    data: Any


class UnionOutputResult(BaseModel):
    kind: str
    data: ObjectJsonSchema


class UnionOutputModel(BaseModel):
    result: UnionOutputResult


@dataclass(init=False)
class UnionOutputProcessor(BaseObjectOutputProcessor[OutputDataT]):
    _union_processor: ObjectOutputProcessor[UnionOutputModel]
    _processors: dict[str, ObjectOutputProcessor[OutputDataT]]

    @property
    def processors(self) -> Mapping[str, ObjectOutputProcessor[OutputDataT]]:
        """The member processors, keyed by the `kind` the model names in the union envelope."""
        return self._processors

    def __init__(
        self,
        outputs: Sequence[OutputTypeOrFunction[OutputDataT]],
        *,
        name: str | None = None,
        description: str | None = None,
        strict: bool | None = None,
    ):
        json_schemas: list[ObjectJsonSchema] = []
        self._processors = {}
        for output in outputs:
            processor = ObjectOutputProcessor(output=output, strict=strict)
            object_def = processor.object_def

            # Unions are flattened before this point, and `Annotated[...]` or `Literal[...]` has a `__name__` at
            # run time that `TypeForm` doesn't declare.
            object_key = object_def.name or getattr(output, '__name__')
            i = 1
            original_key = object_key
            while object_key in self._processors:
                i += 1
                object_key = f'{original_key}_{i}'

            self._processors[object_key] = processor

            json_schema = object_def.json_schema
            if object_def.name:  # pragma: no branch
                json_schema['title'] = object_def.name
            if object_def.description:
                json_schema['description'] = object_def.description

            json_schemas.append(json_schema)

        # Constrain `kind` to the registered discriminator keys so an unknown value fails as a
        # regular `ValidationError` (mirroring the `const` discriminator we advertise to the
        # provider) instead of slipping through to the `_processors` lookup in `validate()`.
        kind_type: TypeForm[str] = Literal[tuple(self._processors)]  # pyright: ignore[reportAssignmentType]
        constrained_result = create_model(UnionOutputResult.__name__, __base__=UnionOutputResult, kind=(kind_type, ...))
        union_model = create_model(
            UnionOutputModel.__name__, __base__=UnionOutputModel, result=(constrained_result, ...)
        )
        self._union_processor = ObjectOutputProcessor(output=union_model)

        json_schemas, all_defs = _utils.merge_json_schema_defs(json_schemas)

        discriminated_json_schemas: list[ObjectJsonSchema] = []
        for object_key, json_schema in zip(self._processors.keys(), json_schemas):
            title = json_schema.pop('title', None)
            # Don't shadow the outer `description` parameter: it carries the union's own
            # description (e.g. from `NativeOutput(..., description=...)`) into `super().__init__()` below.
            json_schema_description = json_schema.pop('description', None)

            discriminated_json_schema = {
                'type': 'object',
                'properties': {
                    'kind': {
                        'type': 'string',
                        'const': object_key,
                    },
                    'data': json_schema,
                },
                'required': ['kind', 'data'],
                'additionalProperties': False,
            }
            if title:  # pragma: no branch
                discriminated_json_schema['title'] = title
            if json_schema_description:
                discriminated_json_schema['description'] = json_schema_description

            discriminated_json_schemas.append(discriminated_json_schema)

        json_schema = {
            'type': 'object',
            'properties': {
                'result': {
                    'anyOf': discriminated_json_schemas,
                }
            },
            'required': ['result'],
            'additionalProperties': False,
        }
        if all_defs:
            json_schema['$defs'] = all_defs

        super().__init__(
            object_def=OutputObjectDefinition(
                json_schema=json_schema,
                strict=strict,
                name=name,
                description=description,
            )
        )

    def validate(
        self,
        data: str | dict[str, Any] | None,
        *,
        allow_partial: bool = False,
        validation_context: Any | None = None,
    ) -> _UnionValidatedOutput:
        """Validate the union envelope, resolve the kind, and return the inner semantic value.

        The returned wrapper holds the kind key and the unwrapped semantic value (not the
        inner processor's dict form). `call()` rewraps before delegating to the inner
        processor.
        """
        union_validated: UnionOutputModel = self._union_processor.validate(  # pyright: ignore[reportAssignmentType]
            data, allow_partial=allow_partial, validation_context=validation_context
        )

        result = union_validated.result
        kind: str = result.kind
        inner_data: dict[str, Any] = result.data

        # `_union_processor` validates `kind` against the registered keys, so the lookup is safe.
        inner = self._processors[kind]
        try:
            inner_validated = inner.validate(
                inner_data, allow_partial=allow_partial, validation_context=validation_context
            )
        except ValidationError as e:
            # Re-root member errors under the envelope path so retry feedback matches what the
            # model sent; shallow locs would have their input stripped when the retry prompt is rendered.
            raise ValidationError.from_exception_data(
                e.title,
                [_rerooted_member_error(error) for error in e.errors()],
            ) from e
        # Unwrap to semantic here so the wrapper's `data` is always what hooks / callers
        # expect — e.g. a `MyModel` instance or an `int`, not `{'response': 42}`.
        if (k := inner.hook_unwrap_key) is not None:
            inner_validated = inner_validated[k]
        return _UnionValidatedOutput(kind=kind, data=inner_validated)

    async def call(
        self,
        output: _UnionValidatedOutput,
        *,
        run_context: RunContext[AgentDepsT],
        wrap_validation_errors: bool = True,
    ) -> Any:
        """Delegate to the inner processor resolved by the kind key in the wrapper.

        Rewraps the semantic `data` into the inner processor's dict shape before calling,
        inverting the unwrap in `validate()`.
        """
        inner = self._processors[output.kind]
        inner_args: Any = output.data
        if (k := inner.hook_unwrap_key) is not None:
            inner_args = {k: inner_args}
        return await inner.call(inner_args, run_context=run_context, wrap_validation_errors=wrap_validation_errors)

    def hook_validate(
        self,
        data: str | dict[str, Any] | None,
        *,
        run_context: RunContext[AgentDepsT],
        allow_partial: bool = False,
    ) -> tuple[Any, Any]:
        # `validate()` already unwraps to semantic, so no private `_processors` access here.
        union_validated = self.validate(
            data, allow_partial=allow_partial, validation_context=run_context.validation_context
        )
        return union_validated.data, union_validated.kind

    async def hook_execute(
        self,
        semantic: Any,
        state: Any,
        *,
        run_context: RunContext[AgentDepsT],
        wrap_validation_errors: bool = True,
    ) -> Any:
        """Dispatch the (possibly hook-modified) semantic value to the right inner processor.

        If `state` (the resolved kind from `hook_validate`) is set and the semantic value's
        type still matches that inner's `output_type`, use that kind. Otherwise — hook swapped
        the value for a different union member, or we're on the error-recovery path with no
        kind — resolve by `isinstance` so the output function still runs for the new type.
        """
        kind: str | None = state
        if kind is not None:
            inner = self._processors[kind]
            if self._semantic_matches_inner(inner, semantic):
                return await self.call(
                    _UnionValidatedOutput(kind=kind, data=semantic),
                    run_context=run_context,
                    wrap_validation_errors=wrap_validation_errors,
                )
            # Type mismatch — hook returned a different union member than validation resolved.
            # Fall through to resolve-by-type so we reach the right inner processor.
        match = self._resolve_inner_for_value(semantic)
        if match is not None:
            return await self.call(match, run_context=run_context, wrap_validation_errors=wrap_validation_errors)
        # Value doesn't match any union member — pass through unmodified. The output function
        # (if any) doesn't run. Users hitting this should inspect their hook return type.
        return semantic

    @staticmethod
    def _semantic_matches_inner(inner: ObjectOutputProcessor[Any], semantic: Any) -> bool:
        """Check whether `semantic` matches the shape `inner` expects to receive.

        - **Multi-arg output function** (`def f(x: int, y: str) -> Foo`): no unwrap key, so
          `semantic` is the validated dict of args. `inner.output_type` is the first arg's
          type, which can't be compared against the dict, so just check `isinstance(dict)`.
        - **Single-value cases** (BaseModel, single-arg function, primitives): `semantic`
          is the unwrapped value, so isinstance against `inner.output_type` is correct.
        """
        # Both inners are `ObjectOutputProcessor` (same module), so `_function_schema` is internal,
        # not external; pyright's private-usage warning is a false positive here.
        fn_schema = inner._function_schema  # pyright: ignore[reportPrivateUsage]
        if fn_schema is not None and fn_schema.single_field_name is None:
            return isinstance(semantic, dict)
        if inner.output_type is None:
            return False  # pragma: no cover
        return _isinstance_maybe_generic(semantic, inner.output_type)

    def _resolve_inner_for_value(self, value: Any) -> _UnionValidatedOutput | None:
        """Find the inner processor whose `output_type` matches `value`.

        Used on the error-recovery and type-mismatch paths in `hook_execute`. Returns a
        `_UnionValidatedOutput` ready for `call()`, or `None` if no inner type matches.

        Multi-arg output function inners are skipped: their `output_type` is the first
        arg's type, not the dict shape `value` would have, so isinstance can't pick
        them out unambiguously. The kind-trust path in `hook_execute` already handles
        the normal multi-arg case (no swap).
        """
        for kind, inner in self._processors.items():
            if inner.output_type is None:  # pragma: no cover
                continue
            fn_schema = inner._function_schema  # pyright: ignore[reportPrivateUsage]
            if fn_schema is not None and fn_schema.single_field_name is None:
                continue  # multi-arg — see docstring
            if _isinstance_maybe_generic(value, inner.output_type):
                return _UnionValidatedOutput(kind=kind, data=value)
        return None

    def get_output_context(
        self,
        schema: OutputSchema[Any],
        *,
        mode: OutputMode | None = None,
        tool_call: _messages.ToolCallPart | None = None,
        tool_def: ToolDefinition | None = None,
    ) -> OutputContext:
        return OutputContext(
            mode=mode if mode is not None else schema.mode,
            output_type=None,
            object_def=self.object_def,
            has_function=any(p._function_schema is not None for p in self._processors.values()),  # pyright: ignore[reportPrivateUsage]
            tool_call=tool_call,
            tool_def=tool_def,
            allows_text=schema.allows_text,
            allows_image=schema.allows_image,
            allows_deferred_tools=schema.allows_deferred_tools,
        )


def _rerooted_member_error(error: ErrorDetails) -> InitErrorDetails:
    """A union member's validation error, under the envelope path `('result', 'data', ...)`."""
    loc = ('result', 'data', *error['loc'])
    error_context = error.get('ctx')
    if 'url' in error:
        error_type: str | PydanticCustomError = error['type']
    else:
        custom_error = PydanticCustomError(
            error['type'],  # pyright: ignore[reportArgumentType]
            error['msg'],  # pyright: ignore[reportArgumentType]
            error_context,
        )
        if custom_error.message() != error['msg']:
            # Keep the rendered message exact when it contains placeholders also present in its context.
            error_context = dict(error_context) if error_context is not None else {}
            message_key = '_pydantic_ai_message'
            while message_key in error_context:
                message_key += '_'
            error_context[message_key] = error['msg']
            custom_error = PydanticCustomError(
                error['type'],  # pyright: ignore[reportArgumentType]
                f'{{{message_key}}}',
                error_context,
            )
        error_type = custom_error

    error_details: InitErrorDetails = {
        'type': error_type,
        'loc': loc,
        'input': error['input'],
    }
    if error_context is not None:
        error_details['ctx'] = error_context
    return error_details


class TextOutputProcessor(BaseOutputProcessor[OutputDataT]):
    def get_output_context(
        self,
        schema: OutputSchema[Any],
        *,
        mode: OutputMode | None = None,
        tool_call: _messages.ToolCallPart | None = None,
        tool_def: ToolDefinition | None = None,
    ) -> OutputContext:
        return OutputContext(
            mode=mode if mode is not None else schema.mode,
            output_type=str,
            object_def=None,
            has_function=False,
            tool_call=tool_call,
            tool_def=tool_def,
            allows_text=schema.allows_text,
            allows_image=schema.allows_image,
            allows_deferred_tools=schema.allows_deferred_tools,
        )


@dataclass(init=False)
class TextFunctionOutputProcessor(TextOutputProcessor[OutputDataT]):
    _function_schema: _function_schema.FunctionSchema
    _str_argument_name: str

    def __init__(
        self,
        output_function: TextOutputFunc[OutputDataT],
    ):
        self._function_schema = _function_schema.function_schema(output_function, GenerateToolJsonSchema)

        # A model-like arg takes the model's own JSON schema, so a model with one `str` field would pass the
        # property check below, but the function would be handed the raw text instead of the model.
        if (
            self._function_schema.single_arg_name is not None
            or not (arguments_schema := self._function_schema.json_schema.get('properties', {}))
            or len(arguments_schema) != 1
            or not (argument_name := next(iter(arguments_schema.keys()), None))
            or arguments_schema.get(argument_name, {}).get('type') != 'string'
        ):
            raise UserError('TextOutput must take a function taking a single `str` argument')

        # The property is named after the parameter's alias, if it has one, but the function takes its Python name.
        self._str_argument_name = self._function_schema.parameter_names.get(argument_name) or argument_name

    async def call(
        self,
        output: Any,
        *,
        run_context: RunContext[AgentDepsT],
        wrap_validation_errors: bool = True,
    ) -> Any:
        """Execute the text output function."""
        args = {self._str_argument_name: output}
        return await execute_output_function(
            self._function_schema, run_context=run_context, args=args, wrap_validation_errors=wrap_validation_errors
        )

    def get_output_context(
        self,
        schema: OutputSchema[Any],
        *,
        mode: OutputMode | None = None,
        tool_call: _messages.ToolCallPart | None = None,
        tool_def: ToolDefinition | None = None,
    ) -> OutputContext:
        return OutputContext(
            mode=mode if mode is not None else schema.mode,
            output_type=str,
            object_def=None,
            has_function=True,
            function_name=getattr(self._function_schema.function, '__name__', None),
            tool_call=tool_call,
            tool_def=tool_def,
            allows_text=schema.allows_text,
            allows_image=schema.allows_image,
            allows_deferred_tools=schema.allows_deferred_tools,
        )


@dataclass(init=False)
class OutputToolset(AbstractToolset[AgentDepsT]):
    """A toolset that contains output tools for agent output types."""

    _tool_defs: list[ToolDefinition]
    """The tool definitions for the output tools in this toolset."""
    processors: dict[str, ObjectOutputProcessor[Any]]
    """The processors for the output tools in this toolset."""
    max_retries: int | None
    """Default max retries for output tools, set by the Agent. Per-tool overrides from `ToolOutput.max_retries` take priority."""
    _max_retries_overrides: dict[str, int]
    """Per-tool max_retries overrides from `ToolOutput(max_retries=N)`."""
    output_validators: list[OutputValidator[AgentDepsT, Any]]

    @classmethod
    def build(
        cls,
        outputs: list[OutputTypeOrFunction[OutputDataT] | ToolOutput[OutputDataT]],
        name: str | None = None,
        description: str | None = None,
        strict: bool | None = None,
    ) -> Self | None:
        if len(outputs) == 0:
            return None

        processors: dict[str, ObjectOutputProcessor[Any]] = {}
        tool_defs: list[ToolDefinition] = []

        default_name = name or DEFAULT_OUTPUT_TOOL_NAME
        default_description = description
        default_strict = strict

        max_retries_overrides: dict[str, int] = {}
        tool_max_retries: int | None = None

        multiple = len(outputs) > 1
        for output in outputs:
            name = None
            description = None
            strict = None
            sequential = False
            if isinstance(output, ToolOutput):
                # do we need to error on conflicts here? (DavidM): If this is internal maybe doesn't matter, if public, use overloads
                name = output.name
                description = output.description
                strict = output.strict
                tool_max_retries = output.max_retries
                sequential = output.sequential

                output = output.output  # pyright: ignore[reportUnknownVariableType,reportUnknownMemberType]

            description = description or default_description
            if strict is None:
                strict = default_strict

            processor = ObjectOutputProcessor(output=output, description=description, strict=strict)  # pyright: ignore[reportUnknownArgumentType]
            object_def = processor.object_def

            name = output_tool_name(
                default_name if name is None else name, object_def, suffix=name is None and multiple, taken=processors
            )
            tool_def = output_tool_def(name, processor, multiple=multiple, sequential=sequential)
            processors[name] = processor
            tool_defs.append(tool_def)
            if tool_max_retries is not None:
                max_retries_overrides[name] = tool_max_retries
            tool_max_retries = None

        return cls(processors=processors, tool_defs=tool_defs, max_retries_overrides=max_retries_overrides)

    def __init__(
        self,
        tool_defs: list[ToolDefinition],
        processors: dict[str, ObjectOutputProcessor[Any]],
        max_retries: int | None = None,
        max_retries_overrides: dict[str, int] | None = None,
        output_validators: list[OutputValidator[AgentDepsT, Any]] | None = None,
    ):
        self.processors = processors
        self._tool_defs = tool_defs
        self.max_retries = max_retries
        self._max_retries_overrides = max_retries_overrides or {}
        self.output_validators = output_validators or []

    @property
    def id(self) -> str | None:
        return OUTPUT_TOOLSET_ID

    @property
    def label(self) -> str:
        return "the agent's output tools"

    @property
    def tool_defs(self) -> list[ToolDefinition]:
        """The output tool definitions, before any `prepare_output_tools` hook has seen them."""
        return self._tool_defs

    async def for_run_step(self, ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT]:
        return self

    async def get_tools(self, ctx: RunContext[AgentDepsT]) -> dict[str, ToolsetTool[AgentDepsT]]:
        assert self.max_retries is not None, 'Agent must set OutputToolset.max_retries before the run'
        max_retries = self.max_retries
        return {
            tool_def.name: ToolsetTool(
                toolset=self,
                tool_def=tool_def,
                max_retries=self._max_retries_overrides.get(tool_def.name, max_retries),
                args_validator=self.processors[tool_def.name].validator,
            )
            for tool_def in self._tool_defs
        }

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[AgentDepsT], tool: ToolsetTool[AgentDepsT]
    ) -> Any:
        # Output tools are handled by ToolManager.validate_output_tool_call/execute_output_tool_call,
        # not through the normal toolset.call_tool path.
        raise NotImplementedError('Output tools use validate_output_tool_call/execute_output_tool_call')


@dataclass
class OutputSubmission:
    """What became of a tool call's [`RunContext.submit_output`][pydantic_ai.tools.RunContext.submit_output], for the step's tool call processor."""

    status: Literal['pending', 'accepted', 'rejected', 'refused'] = 'pending'
    output: Any = None
    """The processed output, once `'accepted'`."""
    refusal: str | None = None
    """What replaces the tool's return, once `'refused'`: the run had work or content pending, so the output wasn't
    processed."""
    refused_for: frozenset[str] | None = None
    """The pending work's IDs when a `'refused'` submission had nothing queued, for the registry's hold."""
    exhausted: UnexpectedModelBehavior | None = None
    """Set on a `'rejected'` submission that used up the output retries. Like a model's output tool call that
    does, it ends the run unless another output in the same response becomes the final result."""


_TEXT_SUBMISSION_KEY = 'response'


class _TextSubmission(TypedDict):
    response: str


_TEXT_SUBMISSION_TA = TypeAdapter(_TextSubmission)


@dataclass(frozen=True)
class OutputSubmissionTarget:
    """One output a tool can submit with [`RunContext.submit_output`][pydantic_ai.tools.RunContext.submit_output], and how it's processed."""

    tool_def: ToolDefinition
    route: Literal['tool', 'object', 'text']
    """`'tool'`: the run's output tool of this name. `'object'`: the schema's structured text processor, as if
    the model had written the arguments as native or prompted output. `'text'`: the plain text processor."""
    union_kind: str | None = None
    """The `kind` the arguments are wrapped in when the structured text processor is a union."""

    def raw_text(self, args: dict[str, Any]) -> str:
        """The text the model would have written to produce `args` through this target's text processor.

        Raises:
            ValidationError: If a `'text'` target's arguments aren't a single string `response`.
            ModelRetry: If the arguments hold a value that can't be encoded as JSON, which output tool
                validation would reject too.
        """
        if self.route == 'text':
            return _TEXT_SUBMISSION_TA.validate_python(args)[_TEXT_SUBMISSION_KEY]
        data: dict[str, Any] = args if self.union_kind is None else {'result': {'kind': self.union_kind, 'data': args}}
        try:
            return to_json(data).decode()
        except PydanticSerializationError as e:
            raise ModelRetry(f'The output could not be encoded as JSON: {e}') from e


def output_tool_name(name: str, object_def: OutputObjectDefinition, *, suffix: bool, taken: Container[str]) -> str:
    """The name of an output type's output tool: `name`, suffixed with the type's name if `suffix`, made unique in `taken`.

    Shared by tool output and `output_submission_targets`, so submission targets are named as tool output would name them.
    """
    if suffix:
        # strip unsupported characters like "[" and "]" from generic class names
        name += f'_{_utils.TOOL_NAME_SANITIZER.sub("", object_def.name or "")}'
    return _unique_name(name, taken)


def output_tool_def(
    name: str, processor: ObjectOutputProcessor[Any], *, multiple: bool, sequential: bool = False
) -> ToolDefinition:
    """The definition of an output type's output tool, as tool output and `output_submission_targets` both build it."""
    object_def = processor.object_def
    description = object_def.description
    if not description:
        description = DEFAULT_OUTPUT_TOOL_DESCRIPTION
        if multiple:
            description = f'{object_def.name}: {description}'
    return ToolDefinition(
        name=name,
        description=description,
        parameters_json_schema=object_def.json_schema,
        strict=object_def.strict,
        outer_typed_dict_key=processor.outer_typed_dict_key,
        kind='output',
        sequential=sequential,
    )


def _unique_name(name: str, taken: Container[str]) -> str:
    i = 1
    original_name = name
    while name in taken:
        i += 1
        name = f'{original_name}_{i}'
    return name


def output_submission_targets(schema: OutputSchema[Any]) -> dict[str, OutputSubmissionTarget]:
    """The outputs a tool can submit for `schema`, keyed by name: one per output type, whatever the output mode.

    With an output toolset (tool output, or a structured `output_type` in auto mode) they're its output tools.
    Native and prompted output get the definitions tool output would have used, and plain text output gets
    one that takes the text as `response`. Images and `DeferredToolRequests` can't be submitted.
    """
    targets: dict[str, OutputSubmissionTarget] = {}
    text_processor = schema.text_processor
    if schema.toolset is not None:
        for tool_def in schema.toolset.tool_defs:
            targets[tool_def.name] = OutputSubmissionTarget(tool_def, 'tool')
    elif isinstance(text_processor, UnionOutputProcessor):
        for kind, processor in text_processor.processors.items():
            name = output_tool_name(DEFAULT_OUTPUT_TOOL_NAME, processor.object_def, suffix=True, taken=targets)
            targets[name] = OutputSubmissionTarget(
                output_tool_def(name, processor, multiple=True), 'object', union_kind=kind
            )
    elif isinstance(text_processor, ObjectOutputProcessor):
        targets[DEFAULT_OUTPUT_TOOL_NAME] = OutputSubmissionTarget(
            output_tool_def(DEFAULT_OUTPUT_TOOL_NAME, text_processor, multiple=False), 'object'
        )

    if text_processor is not None and not isinstance(text_processor, BaseObjectOutputProcessor):
        name = _unique_name(f'{DEFAULT_OUTPUT_TOOL_NAME}_text' if targets else DEFAULT_OUTPUT_TOOL_NAME, targets)
        targets[name] = OutputSubmissionTarget(
            ToolDefinition(
                name=name,
                description=DEFAULT_OUTPUT_TOOL_DESCRIPTION,
                parameters_json_schema={
                    'type': 'object',
                    'properties': {_TEXT_SUBMISSION_KEY: {'type': 'string'}},
                    'required': [_TEXT_SUBMISSION_KEY],
                    'additionalProperties': False,
                },
                kind='output',
            ),
            'text',
        )
    return targets


def _split_none_outputs(
    outputs: Sequence[_OutputSpecItem[OutputDataT]],
) -> tuple[list[_OutputSpecItem[OutputDataT]], Sequence[_OutputSpecItem[OutputDataT]]]:
    """The `None` outputs among `outputs`, and the rest, which must not be empty."""
    # `str | None` produces NoneType (the class) via get_union_args; bare `None` value produces None itself.
    # `Annotated[None, Field(description=...)]` is still `None`, and its description goes to the `None` output tool.
    none_outputs = [output for output in outputs if _utils.unwrap_annotated(output) in (NoneType, None)]
    if none_outputs:
        outputs = [output for output in outputs if output not in none_outputs]
        if len(outputs) == 0:
            raise UserError('At least one output type must be provided other than `None`.')
    return none_outputs, outputs


def _structured_text_outputs(
    marked: OutputTypeOrFunction[OutputDataT] | Sequence[OutputTypeOrFunction[OutputDataT]],
    outputs: Sequence[_OutputSpecItem[OutputDataT]],
    *,
    marker: str,
    kind: str,
) -> Sequence[OutputTypeOrFunction[OutputDataT]]:
    """The outputs a `NativeOutput` or `PromptedOutput` marker wraps, which must be all the agent outputs."""
    if len(outputs) > 1:
        raise UserError(f'`{marker}` must be the only output type.')

    flattened_outputs = _flatten_output_spec(marked)
    for excluded in (DeferredToolRequests, PendingModelResponse, _messages.BinaryImage):
        if excluded in flattened_outputs:
            raise UserError(
                f'`{marker}` cannot contain `{excluded.__name__}`. Include it alongside the {kind} output marker '
                f'instead: `output_type=[{marker}(...), {excluded.__name__}]`'
            )
    return flattened_outputs


def _partition_outputs(
    outputs: Sequence[_OutputSpecItem[OutputDataT]],
) -> tuple[
    list[type[str] | TextOutput[OutputDataT]], list[ToolOutput[OutputDataT]], list[OutputTypeOrFunction[OutputDataT]]
]:
    """Sort `outputs` into text outputs, `ToolOutput`s and the rest."""
    text_outputs: list[type[str] | TextOutput[OutputDataT]] = []
    tool_outputs: list[ToolOutput[OutputDataT]] = []
    other_outputs: list[OutputTypeOrFunction[OutputDataT]] = []
    for output in outputs:
        if output is str:
            text_outputs.append(cast(type[str], output))
        elif isinstance(output, TextOutput):
            text_outputs.append(output)  # pyright: ignore[reportUnknownArgumentType]
        elif isinstance(output, ToolOutput):
            tool_outputs.append(output)  # pyright: ignore[reportUnknownArgumentType]
        elif isinstance(output, NativeOutput):
            # We can never get here because this is checked for above.
            raise UserError('`NativeOutput` must be the only output type.')  # pragma: no cover
        elif isinstance(output, PromptedOutput):
            # We can never get here because this is checked for above.
            raise UserError('`PromptedOutput` must be the only output type.')  # pragma: no cover
        else:
            other_outputs.append(output)
    return text_outputs, tool_outputs, other_outputs


def _text_processor(
    text_outputs: Sequence[type[str] | TextOutput[OutputDataT]],
) -> TextOutputProcessor[OutputDataT] | None:
    """The processor for the agent's text output, or `None` when the agent takes no text output."""
    if len(text_outputs) == 0:
        return None
    if len(text_outputs) > 1:
        raise UserError('Only one `str` or `TextOutput` is allowed.')
    text_output = text_outputs[0]

    if isinstance(text_output, TextOutput):
        return TextFunctionOutputProcessor(text_output.output_function)
    return TextOutputProcessor()


@overload
def _flatten_output_spec(
    output_spec: OutputTypeOrFunction[T] | Sequence[OutputTypeOrFunction[T]],
) -> Sequence[OutputTypeOrFunction[T]]: ...


@overload
def _flatten_output_spec(output_spec: OutputSpec[T]) -> Sequence[_OutputSpecItem[T]]: ...


def _flatten_output_spec(output_spec: OutputSpec[T]) -> Sequence[_OutputSpecItem[T]]:
    outputs: Sequence[OutputSpec[T] | _NoneOutput[T]]
    if isinstance(output_spec, Sequence):
        outputs = output_spec  # pyright: ignore[reportUnknownVariableType]
    else:
        outputs = (output_spec,)

    outputs_flat: list[_OutputSpecItem[T]] = []
    for output in outputs:
        if isinstance(output, Sequence):
            outputs_flat.extend(_flatten_output_spec(cast(OutputSpec[T], output)))
        # A union's members keep their `Annotated` metadata, as they do when listed: `X | Y` is `[X, Y]`.
        elif union_types := _utils.get_union_args(output, unwrap_members=False):
            outputs_flat.extend(union_types)
        else:
            outputs_flat.append(cast(_OutputSpecItem[T], output))
    return outputs_flat


def _function_return_types(func: Callable[..., Any]) -> Sequence[Any]:
    """The output types described by `func`'s return annotation, or `str` when it has none."""
    # A `partial`'s hints would resolve in the `functools` namespace, so read them off the wrapped function.
    if isinstance(func, partial):
        func = func.func
    if return_annotation := get_function_type_hints(func).get('return', None):
        return types_from_output_spec(return_annotation)
    return [str]


def types_from_output_spec(output_spec: OutputSpec[T]) -> Sequence[TypeForm[object]]:
    outputs: Sequence[OutputSpec[T] | _NoneOutput[T]]
    if isinstance(output_spec, Sequence):
        outputs = output_spec  # pyright: ignore[reportUnknownVariableType]
    else:
        outputs = (output_spec,)

    outputs_flat: list[TypeForm[object]] = []
    for output in outputs:
        if isinstance(output, NativeOutput):
            outputs_flat.extend(types_from_output_spec(output.outputs))  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        elif isinstance(output, PromptedOutput):
            outputs_flat.extend(types_from_output_spec(output.outputs))  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        elif isinstance(output, TextOutput):
            outputs_flat.extend(_function_return_types(output.output_function))
        elif isinstance(output, ToolOutput):
            outputs_flat.extend(types_from_output_spec(output.output))  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        # A union's members keep their `Annotated` metadata, as they do when listed: `X | Y` is `[X, Y]`.
        elif union_types := _utils.get_union_args(output, unwrap_members=False):
            outputs_flat.extend(union_types)
        elif inspect.isfunction(output) or inspect.ismethod(output):
            outputs_flat.extend(_function_return_types(output))
        elif (choices := _ChoicesActions.of(output)) is not None:
            # What a `Choices` set with callable values asks the model for is a key; what the action it
            # stands for returns is only known once it has run, so the keys are what a schema can describe.
            outputs_flat.append(choices.keys_type)
        else:
            # Function/method detection does not narrow the remaining output specs to type expressions.
            outputs_flat.append(output)  # pyright: ignore[reportArgumentType]

    return outputs_flat

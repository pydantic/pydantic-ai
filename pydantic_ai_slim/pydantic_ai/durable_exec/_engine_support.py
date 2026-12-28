"""Helpers shared by Pydantic AI's own durable execution engines, in core and in `pydantic-ai-harness`.

This module is private: its contents can change in any release, with no stability promise. Third-party engines
build on the public `pydantic_ai.durable_exec` surface instead. The shared dispatch still runs
`dump_function_call_args` for them too, whenever their `ParameterTransports` overrides `prepare_function_call`,
so a change to what it dumps reaches third-party engines as well.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import ValidationError
from pydantic_core import ErrorDetails, InitErrorDetails, PydanticCustomError

from pydantic_ai import FunctionToolset, ToolsetTool
from pydantic_ai.toolsets.function import FunctionToolsetTool

from ._operation import ParameterTransports

if TYPE_CHECKING:
    from pydantic_ai._function_schema import FunctionSchema

T = TypeVar('T')


def dump_function_call_args(
    transports: ParameterTransports,
    toolset: FunctionToolset[Any],
    tool: ToolsetTool[Any],
    tool_args: dict[str, Any],
) -> dict[str, Any]:
    """The arguments the shared dispatch hands a function tool call's parameter transport.

    An engine that overrides `ParameterTransports.prepare_function_call` revalidates the arguments
    worker-side after they crossed the boundary as JSON, so they're dumped with `dump_json_function_args`
    first, with the `by_alias` the engine's transport dumps them with, and the `round_trip` the engine
    chose: whether computed fields are left out, which needn't match how its transport dumps them.
    Every other engine gets them as they are.
    """
    if type(transports).prepare_function_call is ParameterTransports.prepare_function_call:
        return tool_args
    return dump_json_function_args(
        toolset,
        tool,
        tool_args,
        by_alias=transports._function_args_by_alias,  # pyright: ignore[reportPrivateUsage]
        round_trip=transports._function_args_round_trip,  # pyright: ignore[reportPrivateUsage]
    )


def revalidate_function_args(
    toolset: FunctionToolset[Any],
    tool: ToolsetTool[Any],
    tool_args: dict[str, Any],
    *,
    context: Any = None,
    drop_rejected_computed_fields: bool = False,
) -> dict[str, Any]:
    """Validate a function tool's already-validated arguments again after they crossed a durable boundary as JSON.

    A `ValidationError` leaves without the inputs, as an engine records it and logs it, see `_without_inputs`.

    With `drop_rejected_computed_fields`, arguments rejected only for computed fields are validated again without
    them, see `without_rejected_computed_fields`.
    """

    def validate(args: dict[str, Any]) -> dict[str, Any]:
        if (function_schema := _validating_function_schema(toolset, tool)) is not None:
            return function_schema.revalidate(args, context=context)
        return tool.args_validator.validate_python(args, context=context)

    # Nothing is raised inside an `except` block, which would chain the error that holds the inputs.
    try:
        return validate(tool_args)
    except ValidationError as e:
        error = e
    if drop_rejected_computed_fields:
        stripped = without_rejected_computed_fields(toolset, tool, tool_args, error)
        if stripped is not None:
            try:
                return validate(stripped)
            except ValidationError as e:
                error = e
    raise _without_inputs(error, title=tool.tool_def.name)


def validate_leaving_out_inputs(validate: Callable[[], T], *, title: str) -> T:
    """Call `validate`, raising its `ValidationError` without the inputs, see `_without_inputs`."""
    try:
        return validate()
    except ValidationError as e:
        error = e
    raise _without_inputs(error, title=title)


def _without_inputs(error: ValidationError, *, title: str) -> ValidationError:
    """A copy of `error` with a fixed text in place of the input of each of its errors.

    Each location and message stays as it is, including any part of the input it quotes, like a dict key.
    """
    return ValidationError.from_exception_data(
        title, [_without_input(detail) for detail in error.errors()], hide_input=True
    )


def _without_input(detail: ErrorDetails) -> InitErrorDetails:
    # A fixed text, as a model the error reaches would read `None` as `null` it sent.
    rebuilt = InitErrorDetails(type=detail['type'], loc=detail['loc'], input='[not shown]')
    if 'ctx' in detail:
        rebuilt['ctx'] = detail['ctx']
    try:
        [check] = ValidationError.from_exception_data('', [rebuilt]).errors()
    except (KeyError, TypeError):
        pass  # A custom error: its type isn't one of Pydantic's.
    else:
        if check['msg'] == detail['msg']:
            return rebuilt
    # A custom error's template is gone, and its message as the template would have its placeholders filled in again.
    # `PydanticCustomError` asks for a literal type, and the one of an error at hand is only known at runtime.
    custom = PydanticCustomError(
        detail['type'],  # pyright: ignore[reportArgumentType]
        '{message}',
        {'message': detail['msg']},
    )
    return InitErrorDetails(type=custom, loc=detail['loc'], input=rebuilt['input'])


def without_rejected_computed_fields(
    toolset: FunctionToolset[Any], tool: ToolsetTool[Any], tool_args: dict[str, Any], error: ValidationError
) -> dict[str, Any] | None:
    """`tool_args` without the computed fields `revalidate_function_args` rejected with `error`, or `None` if it rejected more.

    For an engine whose transport dumps the arguments with their computed fields and can't stop, as what it
    records for a call has to stay the same for a run in flight to replay.
    """
    function_schema = _validating_function_schema(toolset, tool)
    return None if function_schema is None else function_schema.without_rejected_computed_fields(tool_args, error)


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

    A `SecretStr`, `SecretBytes` or `Secret[T]` dumps in JSON mode as `'**********'`, which the tool
    would get as the secret. So each argument whose parameter takes one is dumped by its schema in
    JSON mode, with each secret replaced by its value: the secret is sent to the durable unit and
    lands in the engine's history, as the model response that requested the call already does,
    including a secret a hook added or a validator built, which that response doesn't hold.

    With `round_trip`, each argument whose parameter has computed fields is dumped without them, as
    the tool's schema may reject them, like a model with `extra='forbid'` does, while a `FileUrl`,
    `BinaryContent` or `UploadedFile` keeps the `media_type` and `identifier` its caller set.

    Pass the `by_alias` the engine dumps the arguments with, so the rest of the argument dumps as it
    did. Every other argument is returned as it is, so what the engine journals for it doesn't change.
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

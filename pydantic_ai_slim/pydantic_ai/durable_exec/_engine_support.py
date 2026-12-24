"""Helpers shared by Pydantic AI's own durable execution engines, in core and in `pydantic-ai-harness`.

This module is private: its contents can change in any release, with no stability promise. Third-party engines
build on the public `pydantic_ai.durable_exec` surface instead. The shared dispatch still runs
`dump_function_call_args` for them too, whenever their `ParameterTransports` overrides `prepare_function_call`,
so a change to what it dumps reaches third-party engines as well.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from pydantic_ai import FunctionToolset, ToolsetTool
from pydantic_ai.toolsets.function import FunctionToolsetTool

from ._operation import ParameterTransports
from ._patches import LABELLED_UNION_SECRETS_PATCH, replay_patched

if TYPE_CHECKING:
    from pydantic_ai import RunContext
    from pydantic_ai._function_schema import FunctionSchema


def dump_function_call_args(
    transports: ParameterTransports,
    toolset: FunctionToolset[Any],
    tool: ToolsetTool[Any],
    tool_args: dict[str, Any],
    *,
    reveals_labelled_secrets: bool = False,
) -> dict[str, Any]:
    """The arguments the shared dispatch hands a function tool call's parameter transport.

    An engine that overrides `ParameterTransports.prepare_function_call` revalidates the arguments
    worker-side after they crossed the boundary as JSON, so they're dumped with `dump_json_function_args`
    first, with the `by_alias` the engine's transport dumps them with, and the `round_trip` the engine
    chose: whether computed fields are left out, which needn't match how its transport dumps them.
    Every other engine gets them as they are.

    `reveals_labelled_secrets` is whether a secret inside a labelled-union choice may be revealed in the
    dump. It defaults to `False`, so a call that forgets to ask the patch behaves as the dump did before
    labelled-union secrets were revealed. Ask with `labelled_secrets_revealed`, which answers it from the
    replay patch where a replay checks these arguments.
    """
    if type(transports).prepare_function_call is ParameterTransports.prepare_function_call:
        return tool_args
    return dump_json_function_args(
        toolset,
        tool,
        tool_args,
        by_alias=transports._function_args_by_alias,  # pyright: ignore[reportPrivateUsage]
        round_trip=transports._function_args_round_trip,  # pyright: ignore[reportPrivateUsage]
        reveals_labelled_secrets=reveals_labelled_secrets,
    )


async def labelled_secrets_revealed(
    ctx: RunContext[Any], transports: ParameterTransports, toolset: FunctionToolset[Any], tool: ToolsetTool[Any]
) -> bool:
    """Whether dumping this tool call's arguments may reveal a secret inside a labelled-union choice.

    Where the transports do not check arguments on replay, or this tool takes no such secret, nothing recorded
    can disagree with the dump, so it may reveal without asking. An engine that does not dump arguments at all
    likewise never asks. Otherwise the answer is the replay patch's: see `LABELLED_UNION_SECRETS_PATCH`.
    """
    if type(transports).prepare_function_call is ParameterTransports.prepare_function_call:
        return True
    if not transports._function_args_checked_on_replay:  # pyright: ignore[reportPrivateUsage]
        return True
    function_schema = _validating_function_schema(toolset, tool)
    if function_schema is None or not function_schema.takes_labelled_secrets:
        return True
    return await replay_patched(ctx, LABELLED_UNION_SECRETS_PATCH)


def revalidate_function_args(
    toolset: FunctionToolset[Any], tool: ToolsetTool[Any], tool_args: dict[str, Any], *, context: Any = None
) -> dict[str, Any]:
    """Validate a function tool's already-validated arguments again after they crossed a durable boundary as JSON."""
    if (function_schema := _validating_function_schema(toolset, tool)) is not None:
        return function_schema.revalidate(tool_args, context=context)
    return tool.args_validator.validate_python(tool_args, context=context)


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
    reveals_labelled_secrets: bool = True,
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
    `reveals_labelled_secrets` is whether a secret inside a labelled-union choice may be revealed: it
    defaults to revealing, as every caller that does not gate the dump wants.
    """
    function_schema = _validating_function_schema(toolset, tool)
    return (
        tool_args
        if function_schema is None
        else function_schema.dump_json_parameters(
            tool_args, by_alias=by_alias, round_trip=round_trip, reveals_labelled_secrets=reveals_labelled_secrets
        )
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

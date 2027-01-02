from __future__ import annotations as _annotations

import inspect
import warnings
import weakref
from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from functools import cached_property, partial
from operator import attrgetter
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Concatenate,
    Generic,
    Literal,
    Protocol,
    Self,
    TypeAlias,
    Union,
    cast,
    overload,
)

from pydantic import AliasChoices, Field
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core import SchemaValidator, core_schema
from typing_extensions import ParamSpec, TypeVar

from . import _function_schema, _utils, messages as _messages
from ._deferred import (
    DeferredToolApprovalResult as DeferredToolApprovalResult,
    DeferredToolCallResult as DeferredToolCallResult,
    DeferredToolKind as DeferredToolKind,
    DeferredToolRequests as DeferredToolRequests,
    DeferredToolResult as DeferredToolResult,
    DeferredToolResults as DeferredToolResults,
    ToolApproved as ToolApproved,
    ToolDenied as ToolDenied,
)
from ._json_schema import UseAsRubric, UseEnumMemberDocstrings, require_rubric_scale
from ._run_context import AgentDepsT, RunContext
from ._run_durability import RunDurability
from ._telemetry import RunInstrumentation, SpanReference
from ._warnings import PydanticAIDeprecationWarning
from .exceptions import EnumDocstringsUnavailableWarning, UserError
from .function_signature import FunctionSignature
from .messages import (
    Authority,
    ToolPartKind,
    ToolReturn,
    ToolUIVisibility as ToolUIVisibility,
    _tool_kind_id,  # pyright: ignore[reportPrivateUsage]
)
from .native_tools import AbstractNativeTool

__all__ = (
    'AgentDepsT',
    'ArgsValidatorFunc',
    'DocstringFormat',
    'RunContext',
    'RunDurability',
    'RunInstrumentation',
    'SpanReference',
    'SystemPromptFunc',
    'ToolFuncContext',
    'ToolFuncPlain',
    'ToolFuncEither',
    'ToolParams',
    'ToolPrepareFunc',
    'ToolsPrepareFunc',
    'ToolSelectorFunc',
    'ToolSelector',
    'matches_tool_selector',
    'AgentNativeTool',
    'NativeToolFunc',
    'Tool',
    'ObjectJsonSchema',
    'ToolDefinition',
    'ToolUIVisibility',
    'DeferredToolRequests',
    'DeferredToolResults',
    'ToolApproved',
    'ToolDenied',
)


ToolParams = ParamSpec('ToolParams', default=...)
"""Retrieval function param spec."""

SystemPromptFunc: TypeAlias = (
    Callable[[RunContext[AgentDepsT]], str | None]
    | Callable[[RunContext[AgentDepsT]], Awaitable[str | None]]
    | Callable[[], str | None]
    | Callable[[], Awaitable[str | None]]
)
"""A function that may or may not take `RunContext` as an argument, and may or may not be async.

Functions which return None are excluded from model requests.

Usage `SystemPromptFunc[AgentDepsT]`.
"""

ToolFuncContext: TypeAlias = Callable[Concatenate[RunContext[AgentDepsT], ToolParams], Any]
"""A tool function that takes `RunContext` as the first argument.

Usage `ToolFuncContext[AgentDepsT, ToolParams]`.
"""
ToolFuncPlain: TypeAlias = Callable[ToolParams, Any]
"""A tool function that does not take `RunContext` as the first argument.

Usage `ToolFuncPlain[ToolParams]`.
"""
ToolFuncEither: TypeAlias = ToolFuncContext[AgentDepsT, ToolParams] | ToolFuncPlain[ToolParams]
"""Either kind of tool function.

This is just a union of [`ToolFuncContext`][pydantic_ai.tools.ToolFuncContext] and
[`ToolFuncPlain`][pydantic_ai.tools.ToolFuncPlain].

Usage `ToolFuncEither[AgentDepsT, ToolParams]`.
"""
ArgsValidatorFunc: TypeAlias = (
    Callable[Concatenate[RunContext[AgentDepsT], ToolParams], Awaitable[None]]
    | Callable[Concatenate[RunContext[AgentDepsT], ToolParams], None]
)
"""A function that validates tool arguments before execution.

The validator receives the same typed parameters as the tool function,
with [`RunContext`][pydantic_ai.tools.RunContext] as the first argument for dependency access.
For a function tool with positional-only or `*args` parameters, the validator can mirror them: it is called
the way the tool function is, unless it also accepts the arguments by keyword (for example through `**kwargs`).

Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to ask the model to correct the arguments and try
again, or [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] to report a terminal failure the model should
adapt to instead of retrying. Return `None` on success.
"""
ToolPrepareFunc: TypeAlias = Callable[
    [RunContext[AgentDepsT], 'ToolDefinition'],
    Union[Awaitable['ToolDefinition | None'], 'ToolDefinition', None],
]
"""Definition of a function that can prepare a tool definition at call time.
Both sync and async functions are accepted.

See [tool docs](../tools-advanced.md#tool-prepare) for more information.

Example — here `only_if_42` is valid as a `ToolPrepareFunc`:

```python {noqa="I001"}
from pydantic_ai import RunContext, Tool
from pydantic_ai.tools import ToolDefinition

def only_if_42(
    ctx: RunContext[int], tool_def: ToolDefinition
) -> ToolDefinition | None:
    if ctx.deps == 42:
        return tool_def

def hitchhiker(ctx: RunContext[int], answer: str) -> str:
    return f'{ctx.deps} {answer}'

hitchhiker_tool = Tool(hitchhiker, prepare=only_if_42)
```

Usage `ToolPrepareFunc[AgentDepsT]`.
"""

ToolsPrepareFunc: TypeAlias = Callable[
    [RunContext[AgentDepsT], list['ToolDefinition']],
    Awaitable[list['ToolDefinition']] | list['ToolDefinition'],
]
"""Definition of a function that can prepare the tool definition of all tools for each step.
This is useful if you want to customize the definition of multiple tools or you want to register
a subset of tools for a given step. Both sync and async functions are accepted.

Example — here `turn_on_strict_if_supported` is valid as a `ToolsPrepareFunc`. It reads the profile's
`supports_json_schema_output` as a stand-in, since there's no provider-agnostic strict-tools flag:

```python {noqa="I001"}
from dataclasses import replace

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import PrepareTools
from pydantic_ai.models import Model
from pydantic_ai.tools import ToolDefinition


def turn_on_strict_if_supported(
    ctx: RunContext, tool_defs: list[ToolDefinition]
) -> list[ToolDefinition]:
    if isinstance(ctx.model, Model) and ctx.model.profile.get('supports_json_schema_output', False):
        return [replace(tool_def, strict=True) for tool_def in tool_defs]
    return tool_defs

agent = Agent('openai:gpt-5.2', capabilities=[PrepareTools(turn_on_strict_if_supported)])
```

Usage `ToolsPrepareFunc[AgentDepsT]`.
"""

ToolSelectorFunc: TypeAlias = Callable[
    [RunContext[AgentDepsT], 'ToolDefinition'],
    bool | Awaitable[bool],
]
"""A callable that decides whether a tool matches a selection criterion.

Receives the run context and a tool definition, returns `True` if the tool is selected.
Both sync and async functions are accepted.

Usage `ToolSelectorFunc[AgentDepsT]`.
"""

ToolSelector: TypeAlias = Literal['all'] | Sequence[str] | dict[str, Any] | ToolSelectorFunc[AgentDepsT]
"""Specifies which tools a capability or toolset wrapper should apply to.

- `'all'`: matches every tool (default for most capabilities).
- `Sequence[str]`: matches tools whose names are in the sequence.
- `dict[str, Any]`: matches tools whose
  [`metadata`][pydantic_ai.tools.ToolDefinition.metadata] contains all the
  specified key-value pairs (deep inclusion check — nested dicts are compared
  recursively, and the tool's metadata may have additional keys).
- `Callable[[RunContext, ToolDefinition], bool | Awaitable[bool]]`:
  custom sync or async predicate.

The first three forms are serializable for use in agent specs (YAML/JSON).

Usage `ToolSelector[AgentDepsT]`.
"""


def _metadata_includes(metadata: dict[str, Any], selector: dict[str, Any]) -> bool:
    """Check whether *metadata* deeply includes all key-value pairs from *selector*."""
    for key, expected in selector.items():
        if key not in metadata:
            return False
        actual = metadata[key]
        if isinstance(expected, dict) and isinstance(actual, dict):
            if not _metadata_includes(cast(dict[str, Any], actual), cast(dict[str, Any], expected)):
                return False
        elif actual != expected:
            return False
    return True


async def matches_tool_selector(
    selector: ToolSelector[AgentDepsT],
    ctx: RunContext[AgentDepsT],
    tool_def: ToolDefinition,
) -> bool:
    """Check whether a tool definition matches a [`ToolSelector`][pydantic_ai.tools.ToolSelector].

    Args:
        selector: The selector to check against.
        ctx: The current run context.
        tool_def: The tool definition to test.

    Returns:
        `True` if the tool matches the selector.
    """
    if selector == 'all':
        return True
    if callable(selector):
        result = selector(ctx, tool_def)
        if inspect.isawaitable(result):
            return await result
        return result
    if isinstance(selector, dict):
        metadata: dict[str, Any] = tool_def.metadata or {}
        return _metadata_includes(metadata, selector)
    if isinstance(selector, str):
        return tool_def.name == selector
    # Sequence[str] — match by tool name
    return tool_def.name in selector


NativeToolFunc: TypeAlias = Callable[
    [RunContext[AgentDepsT]], Awaitable[AbstractNativeTool | None] | AbstractNativeTool | None
]
"""Definition of a function that can prepare a native tool at call time.

This is useful if you want to customize the native tool based on the run context (e.g. user dependencies),
or omit it completely from a step.

Returning `None` omits the tool. The one exception is a
[`NativeOrLocalTool`][pydantic_ai.capabilities.NativeOrLocalTool] capability that routes native configuration
into a `fallback_subagent_model` subagent, where the subagent has already been invoked and cannot omit; see
[`XSearch`][pydantic_ai.capabilities.XSearch] and [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration].
"""

AgentNativeTool: TypeAlias = AbstractNativeTool | NativeToolFunc[AgentDepsT]
"""A native tool or a function that dynamically produces one.

This is a convenience alias for `AbstractNativeTool | NativeToolFunc[AgentDepsT]`.
"""

DocstringFormat: TypeAlias = Literal['google', 'numpy', 'sphinx', 'auto']
"""Supported docstring formats.

* `'google'` — [Google-style](https://google.github.io/styleguide/pyguide.html#381-docstrings) docstrings.
* `'numpy'` — [Numpy-style](https://numpydoc.readthedocs.io/en/latest/format.html) docstrings.
* `'sphinx'` — [Sphinx-style](https://sphinx-rtd-tutorial.readthedocs.io/en/latest/docstrings.html#the-sphinx-docstring-format) docstrings.
* `'auto'` — Automatically infer the format based on the structure of the docstring.
"""


A = TypeVar('A')

_warned_enum_source_unavailable: weakref.WeakSet[type[Enum]] = weakref.WeakSet()


def _warn_enum_source_unavailable(enum_cls: type[Enum]) -> None:
    """Say once per enum that it opted into its member docstrings, but they could not be read."""
    if enum_cls in _warned_enum_source_unavailable:
        return
    _warned_enum_source_unavailable.add(enum_cls)
    warnings.warn(
        f'`{enum_cls.__qualname__}` mixes in `UseEnumMemberDocstrings`, but its source could not be read, so its '
        'members are described to the model by their values alone. Define it with a `class` statement in a notebook '
        'cell or in a module whose `.py` source is installed (not only its bytecode), or describe the options with '
        '`Choices`.',
        EnumDocstringsUnavailableWarning,
    )


def _bound_rubric_levels(enum_cls: type[Enum], json_schema: JsonSchemaValue) -> None:
    """Make the lowest and highest level of a `UseAsRubric` enum its `minimum` and `maximum`.

    Plain JSON Schema bounds say the levels lie on one scale, where a custom keyword would be rejected by a
    provider's strict mode.
    """
    levels = json_schema.get('enum', ())
    if not levels or not all(isinstance(level, int) and not isinstance(level, bool) for level in levels):
        raise UserError(
            f'`{enum_cls.__qualname__}` mixes in `UseAsRubric`, so its members have to be whole numbers, '
            f'one per level, but its values are {list(levels)!r}.'
        )
    # An alias member repeats its level in the schema's `enum`, so the scale is checked on the distinct levels.
    require_rubric_scale(sorted(set(levels)), f'`{enum_cls.__qualname__}`', pick_one='a plain `IntEnum`')
    json_schema['minimum'] = min(levels)
    json_schema['maximum'] = max(levels)


def _require_rubric_descriptions(enum_cls: type[Enum], declared: dict[str, str] | None) -> None:
    """Refuse a `UseAsRubric` enum with a level whose docstring is missing or cannot be read.

    Refused here rather than by a decision model, so that the bounds only ever mark levels that are all described: a
    bounded whole-number set without descriptions is how a plain bounded choice is often written by hand, and a
    decision model has to keep asking it as one.
    """
    if declared is None:
        raise UserError(
            f'`{enum_cls.__qualname__}` mixes in `UseAsRubric`, but the source its level docstrings are read from is '
            'not available, and every level of a rubric has to say what it means. Define it with a `class` statement '
            'in a notebook cell or in a module whose `.py` source is installed, or build the levels with `Rubric()`.'
        )
    # An alias's docstring describes the member it is an alias of, as in `GenerateToolJsonSchema.enum_schema`.
    # A blank docstring says nothing about its level, so it counts as missing.
    described = {member.name for name, member in enum_cls.__members__.items() if declared.get(name, '').strip()}
    if undescribed := [member.name for member in enum_cls if member.name not in described]:
        raise UserError(
            f'`{enum_cls.__qualname__}` mixes in `UseAsRubric`, but {undescribed!r} have no docstring, and every '
            'level of a rubric has to say what it means. Write a docstring under each member.'
        )


class GenerateToolJsonSchema(GenerateJsonSchema):
    def enum_schema(self, schema: core_schema.EnumSchema) -> JsonSchemaValue:
        # A docstring under an enum member describes that option, as `anyOf` of `const`s with descriptions
        # (the JSON Schema way to describe single values), so models can tell the options apart.
        #
        # Opted into by mixing in `UseEnumMemberDocstrings`, rather than by the enclosing model's
        # `use_attribute_docstrings` config: that config is pushed while the *core* schema is built and nothing
        # pushes it while the JSON schema is generated, so an enum reached from a tool's parameters never sees it
        # even though `_function_schema` sets it. A base class is also the only marker an `Enum` can carry — a
        # plain class attribute, annotated or not, becomes a member — so the opt-in is read off the class itself.
        json_schema = super().enum_schema(schema)
        # `schema['cls']` is `Any`, and narrowing an `Any` by `issubclass` loses the enum along with it, so the
        # declared type is spelled out here to keep both sides of the intersection.
        enum_cls: type[Enum] = schema['cls']
        if not issubclass(enum_cls, UseEnumMemberDocstrings):
            return json_schema
        if issubclass(enum_cls, UseAsRubric):
            _bound_rubric_levels(enum_cls, json_schema)
        # A docstring is read under the name it was declared under, but an alias (`urgent = 'high'` beside
        # `high = 'high'`) is the same member, so the schema only ever names the canonical one. Resolve the
        # declared names through `__members__` so an alias's docstring describes the option it was written
        # for; `setdefault` keeps the canonical name's own docstring when both have one, since `__members__`
        # lists a member before its aliases.
        declared = _utils.enum_member_docstrings(enum_cls)
        if issubclass(enum_cls, UseAsRubric):
            _require_rubric_descriptions(enum_cls, declared)
        if declared is None:
            _warn_enum_source_unavailable(enum_cls)
            return json_schema
        docstrings: dict[str, str] = {}
        for name, member in enum_cls.__members__.items():
            if (docstring := declared.get(name)) is not None:
                docstrings.setdefault(member.name, docstring)
        # A `None` member has no `const` a schema can carry: `{'const': None}` reads as "no const" to anything
        # that looks the key up with a default, and the option silently loses its constraint. Such an enum keeps
        # the plain `enum` list, which states every value including the null.
        if docstrings and all(value is not None for value in json_schema.get('enum', ())):
            json_schema['anyOf'] = [
                {'const': value, **({'description': docstrings[member.name]} if member.name in docstrings else {})}
                for member, value in zip(schema['members'], json_schema.pop('enum'))
            ]
        return json_schema

    def _named_required_fields_schema(self, named_required_fields: Sequence[tuple[str, bool, Any]]) -> JsonSchemaValue:
        # Remove largely-useless property titles
        s = super()._named_required_fields_schema(named_required_fields)
        for p in s.get('properties', {}):
            s['properties'][p].pop('title', None)
        return s


ToolAgentDepsT = TypeVar('ToolAgentDepsT', default=object, contravariant=True)
"""Type variable for agent dependencies for a tool."""

_without_toolset_sequential_defer_loading: ContextVar[bool] = ContextVar(
    '_without_toolset_sequential_defer_loading', default=False
)
"""Set while Temporal and DBOS list tools for a workflow started before `FunctionToolset` applied its `sequential` and `defer_loading` to `Tool` instances."""


def _validate_max_retries(max_retries: int | None) -> None:
    if max_retries is not None and max_retries < 0:
        raise UserError(f'max_retries must be >= 0, got {max_retries}')


def _validate_timeout(timeout: float | None) -> None:
    if timeout is not None and timeout <= 0:
        raise UserError(f'timeout must be > 0, got {timeout}')


@dataclass(init=False)
class Tool(Generic[ToolAgentDepsT]):
    """A tool function for an agent."""

    function: ToolFuncEither[ToolAgentDepsT]
    takes_ctx: bool
    max_retries: int | None
    name: str
    description: str | None
    prepare: ToolPrepareFunc[ToolAgentDepsT] | None
    args_validator: ArgsValidatorFunc[ToolAgentDepsT, ...] | None
    docstring_format: DocstringFormat
    require_parameter_descriptions: bool
    strict: bool | None
    sequential: bool
    requires_approval: bool
    metadata: dict[str, Any] | None
    tool_kind: ToolPartKind | None
    annotations: ToolAnnotations | None
    timeout: float | None
    durable: bool | None
    ui_visibility: ToolUIVisibility | None
    defer_loading: bool
    include_return_schema: bool | None
    function_schema: _function_schema.FunctionSchema
    """
    The base JSON schema for the tool's parameters.

    This schema may be modified by the `prepare` function or by the Model class prior to including it in an API request.
    """
    # Set when a `FunctionToolset` turned on `sequential` or `defer_loading` from its own value. Temporal and
    # DBOS list the tool without them, wherever it is held, for workflows started before `FunctionToolset` did so.
    # Unannotated, so they aren't dataclass fields: a dataclass subclass adding a required field stays valid.
    _sequential_from_toolset = False
    _defer_loading_from_toolset = False

    def __init__(
        self,
        function: ToolFuncEither[ToolAgentDepsT, ToolParams],
        *,
        takes_ctx: bool | None = None,
        max_retries: int | None = None,
        name: str | None = None,
        description: str | None = None,
        prepare: ToolPrepareFunc[ToolAgentDepsT] | None = None,
        args_validator: ArgsValidatorFunc[ToolAgentDepsT, ToolParams] | None = None,
        docstring_format: DocstringFormat = 'auto',
        require_parameter_descriptions: bool = False,
        schema_generator: type[GenerateJsonSchema] = GenerateToolJsonSchema,
        strict: bool | None = None,
        sequential: bool = False,
        requires_approval: bool = False,
        metadata: dict[str, Any] | None = None,
        tool_kind: _messages.ToolKindLike | None = None,
        annotations: ToolAnnotations | None = None,
        timeout: float | None = None,
        durable: bool | None = None,
        ui_visibility: ToolUIVisibility | None = None,
        defer_loading: bool = False,
        include_return_schema: bool | None = None,
        function_schema: _function_schema.FunctionSchema | None = None,
    ):
        """Create a new tool instance.

        Example usage:

        ```python {noqa="I001"}
        from pydantic_ai import Agent, RunContext, Tool

        async def my_tool(ctx: RunContext[int], x: int, y: int) -> str:
            return f'{ctx.deps} {x} {y}'

        agent = Agent('test', tools=[Tool(my_tool)], deps_type=int)
        ```

        or with a custom prepare method:

        ```python {noqa="I001"}

        from pydantic_ai import Agent, RunContext, Tool
        from pydantic_ai.tools import ToolDefinition

        async def my_tool(ctx: RunContext[int], x: int, y: int) -> str:
            return f'{ctx.deps} {x} {y}'

        async def prep_my_tool(
            ctx: RunContext[int], tool_def: ToolDefinition
        ) -> ToolDefinition | None:
            # only register the tool if `deps == 42`
            if ctx.deps == 42:
                return tool_def

        agent = Agent('test', tools=[Tool(my_tool, prepare=prep_my_tool)], deps_type=int)
        ```


        Args:
            function: The Python function to call as the tool.
            takes_ctx: Whether the function takes a [`RunContext`][pydantic_ai.tools.RunContext] first argument,
                this is inferred if unset.
            max_retries: Maximum number of retries allowed for this tool, set to the agent default if `None`.
            name: Name of the tool, inferred from the function if `None`.
            description: Description of the tool, inferred from the function if `None`.
            prepare: custom method to prepare the tool definition for each step, return `None` to omit this
                tool from a given step. This is useful if you want to customise a tool at call time,
                or omit it completely from a step. See [`ToolPrepareFunc`][pydantic_ai.tools.ToolPrepareFunc].
            args_validator: custom method to validate tool arguments after schema validation has passed,
                before execution. The validator receives the already-validated and type-converted parameters,
                with `RunContext` as the first argument.
                Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to ask the model to correct the
                arguments and try again, or [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] to report a
                terminal failure the model should adapt to instead of retrying. Return `None` on success.
                See [`ArgsValidatorFunc`][pydantic_ai.tools.ArgsValidatorFunc].
            docstring_format: The format of the docstring, see [`DocstringFormat`][pydantic_ai.tools.DocstringFormat].
                Defaults to `'auto'`, such that the format is inferred from the structure of the docstring.
            require_parameter_descriptions: If True, raise an error if a parameter description is missing. Defaults to False.
            schema_generator: The JSON schema generator class to use. Defaults to `GenerateToolJsonSchema`.
            strict: Whether to enforce (vendor-specific) strict schema adherence for tool calls (supported by OpenAI, Anthropic, Google, Mistral, and Bedrock).
                See [`ToolDefinition`][pydantic_ai.tools.ToolDefinition] for more info.
            sequential: Whether this tool acts as a barrier that runs alone, not overlapping with other tool calls.
                See [`ToolDefinition`][pydantic_ai.tools.ToolDefinition] for more info. Defaults to False.
            requires_approval: Whether this tool requires human-in-the-loop approval. Defaults to False.
                See the [tools documentation](../deferred-tools.md#human-in-the-loop-tool-approval) for more info.
            metadata: Optional metadata for the tool. This is not sent to the model but can be used for filtering and tool behavior customization.
            tool_kind: What the tool is, independent of its name: a [`ToolKind`][pydantic_ai.messages.ToolKind], or the id of one.
                Its call and return parts are then promoted to the typed parts registered for the kind.
                See [Typed Tool Parts](../tools-advanced.md#typed-tool-parts) for more info.
            annotations: Optional [behavior hints][pydantic_ai.tools.ToolAnnotations] (read-only, destructive, idempotent, open-world, long-running, model-facing) describing
                how the tool behaves. They are not sent to the model.
            timeout: Timeout in seconds for tool execution. If the tool takes longer, a retry prompt is returned to the model.
                Defaults to None (no timeout).
            durable: Where a [durable execution](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit) engine runs this tool: `False` runs it
                outside its durable unit, in workflow code, and `True` keeps the engine's default placement.
                Defaults to `None`, the engine's default placement.
            ui_visibility: What a [UI adapter](../ui/overview.md#tool-visibility) sends a client for this tool's calls
                and returns: `'public'`, `'redacted'` or `'private'`.
                Defaults to `None`, the adapter's `default_ui_visibility`.
            defer_loading: Whether to hide this tool until it's revealed by tool search, `load_capability`,
                or another tool's `ToolReturn.tools`. Defaults to False.
                See [Tool Search](../tools-advanced.md#tool-search) for more info.
            include_return_schema: Whether to include the return schema in the tool definition sent to the model.
                If `None`, defaults to `False` unless the [`IncludeToolReturnSchemas`][pydantic_ai.capabilities.IncludeToolReturnSchemas] capability is used.
            function_schema: The function schema to use for the tool. If not provided, it will be generated.
        """
        _validate_max_retries(max_retries)
        _validate_timeout(timeout)
        self.function = function
        self.name = name or function.__name__
        self.function_schema = function_schema or _function_schema.function_schema(
            function,
            schema_generator,
            tool_name=self.name,
            takes_ctx=takes_ctx,
            docstring_format=docstring_format,
            require_parameter_descriptions=require_parameter_descriptions,
        )
        self.takes_ctx = self.function_schema.takes_ctx
        self.max_retries = max_retries
        self.description = description if description is not None else self.function_schema.description
        self.prepare = prepare
        self.args_validator = args_validator
        self.docstring_format = docstring_format
        self.require_parameter_descriptions = require_parameter_descriptions
        self.strict = strict
        self.sequential = sequential
        self.requires_approval = requires_approval
        self.metadata = metadata
        self.tool_kind = _tool_kind_id(tool_kind)
        self.annotations = annotations
        self.timeout = timeout
        self.durable = durable
        self.ui_visibility = ui_visibility
        self.defer_loading = defer_loading
        self.include_return_schema = include_return_schema

    @classmethod
    def from_schema(
        cls,
        function: Callable[..., Any],
        name: str,
        description: str | None,
        json_schema: JsonSchemaValue,
        takes_ctx: bool = False,
        sequential: bool = False,
        args_validator: ArgsValidatorFunc[Any, ...] | None = None,
        *,
        strict: bool | None = None,
        max_retries: int | None = None,
        prepare: ToolPrepareFunc[Any] | None = None,
        requires_approval: bool = False,
        metadata: dict[str, Any] | None = None,
        timeout: float | None = None,
        defer_loading: bool = False,
        tool_kind: _messages.ToolKindLike | None = None,
        annotations: ToolAnnotations | None = None,
        durable: bool | None = None,
        ui_visibility: ToolUIVisibility | None = None,
        include_return_schema: bool | None = None,
    ) -> Self:
        """Creates a Pydantic tool from a function and a JSON schema.

        Args:
            function: The function to call.
                This will be called with keywords only. Schema validation of
                the arguments is skipped, but a custom `args_validator` will
                still run if provided.
            name: The unique name of the tool that clearly communicates its purpose
            description: Used to tell the model how/when/why to use the tool.
                You can provide few-shot examples as a part of the description.
            json_schema: The schema for the function arguments
            takes_ctx: An optional boolean parameter indicating whether the function
                accepts the context object as an argument.
            sequential: Whether this tool acts as a barrier that runs alone, not overlapping with other tool calls.
                See [`ToolDefinition`][pydantic_ai.tools.ToolDefinition] for more info. Defaults to False.
            args_validator: custom method to validate tool arguments after schema validation has passed,
                before execution. The validator receives the already-validated and type-converted parameters,
                with `RunContext` as the first argument.
                Raise [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] to ask the model to correct the
                arguments and try again, or [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] to report a
                terminal failure the model should adapt to instead of retrying. Return `None` on success.
                See [`ArgsValidatorFunc`][pydantic_ai.tools.ArgsValidatorFunc].
            strict: Whether to enforce (vendor-specific) strict schema adherence for tool calls (supported by OpenAI, Anthropic, Google, Mistral, and Bedrock).
                See [`ToolDefinition`][pydantic_ai.tools.ToolDefinition] for more info.
            max_retries: Maximum number of retries allowed for this tool, set to the agent default if `None`.
            prepare: custom method to prepare the tool definition for each step, return `None` to omit this
                tool from a given step. This is useful if you want to customise a tool at call time,
                or omit it completely from a step. See [`ToolPrepareFunc`][pydantic_ai.tools.ToolPrepareFunc].
            requires_approval: Whether this tool requires human-in-the-loop approval. Defaults to False.
                See the [tools documentation](../deferred-tools.md#human-in-the-loop-tool-approval) for more info.
            metadata: Optional metadata for the tool. This is not sent to the model but can be used for filtering and tool behavior customization.
            timeout: Timeout in seconds for tool execution. If the tool takes longer, a retry prompt is returned to the model.
                Defaults to None (no timeout).
            defer_loading: Whether to hide this tool until it's revealed by tool search, `load_capability`,
                or another tool's `ToolReturn.tools`. Defaults to False.
                See [Tool Search](../tools-advanced.md#tool-search) for more info.
            tool_kind: What the tool is, independent of its name: a [`ToolKind`][pydantic_ai.messages.ToolKind], or the id of one.
                Its call and return parts are then promoted to the typed parts registered for the kind.
                See [Typed Tool Parts](../tools-advanced.md#typed-tool-parts) for more info.
            annotations: Optional [behavior hints][pydantic_ai.tools.ToolAnnotations] (read-only, destructive, idempotent, open-world, long-running, model-facing) describing
                how the tool behaves. They are not sent to the model.
            durable: Where a [durable execution](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit) engine runs this tool: `False` runs it
                outside its durable unit, in workflow code, and `True` keeps the engine's default placement.
                Defaults to `None`, the engine's default placement.
            ui_visibility: What a [UI adapter](../ui/overview.md#tool-visibility) sends a client for this tool's calls
                and returns: `'public'`, `'redacted'` or `'private'`.
                Defaults to `None`, the adapter's `default_ui_visibility`.
            include_return_schema: Whether to include the return schema in the tool definition sent to the model.
                If `None`, defaults to `False` unless the [`IncludeToolReturnSchemas`][pydantic_ai.capabilities.IncludeToolReturnSchemas] capability is used.

        Returns:
            A Pydantic tool that calls the function
        """
        function_schema = _function_schema.FunctionSchema(
            function=function,
            name=name,
            description=description,
            validator=SchemaValidator(schema=core_schema.any_schema()),
            json_schema=json_schema,
            takes_ctx=takes_ctx,
            is_async=_utils.is_async_callable(function),
        )

        tool = cls(
            function,
            takes_ctx=takes_ctx,
            name=name,
            description=description,
            function_schema=function_schema,
            sequential=sequential,
            args_validator=args_validator,
            strict=strict,
            max_retries=max_retries,
            prepare=prepare,
            requires_approval=requires_approval,
            metadata=metadata,
            timeout=timeout,
            defer_loading=defer_loading,
            tool_kind=tool_kind,
            annotations=annotations,
            durable=durable,
            ui_visibility=ui_visibility,
            include_return_schema=include_return_schema,
        )
        return tool

    @property
    def tool_def(self) -> ToolDefinition:
        # Set while Temporal and DBOS list tools for a workflow started before `FunctionToolset` applied its
        # `sequential` and `defer_loading` to `Tool` instances: drop those, so `prepare` sees what it saw then.
        return self._build_tool_def(without_toolset=_without_toolset_sequential_defer_loading.get())

    def _build_tool_def(self, *, without_toolset: bool) -> ToolDefinition:
        function_schema = self.function_schema
        tool_kind = self.tool_kind
        if tool_kind is not None and tool_kind.__class__ is not str:
            tool_kind = _tool_kind_id(tool_kind)
        tool_def: ToolDefinition = _NEW_TOOL_DEF()
        tool_def.name = self.name
        tool_def.parameters_json_schema = function_schema.json_schema
        tool_def.description = self.description
        tool_def.outer_typed_dict_key = None
        tool_def.strict = self.strict
        tool_def.sequential = self.sequential and not (without_toolset and self._sequential_from_toolset)
        tool_def.kind = 'unapproved' if self.requires_approval else 'function'
        tool_def.metadata = self.metadata
        tool_def.annotations = self.annotations
        tool_def.timeout = self.timeout
        tool_def.durable = self.durable
        tool_def.ui_visibility = self.ui_visibility
        tool_def.defer_loading = self.defer_loading and not (without_toolset and self._defer_loading_from_toolset)
        tool_def.unless_native = None
        tool_def.with_native = None
        tool_def.tool_kind = tool_kind
        tool_def.unless_tool_kind = None
        tool_def.return_schema = function_schema.return_schema
        tool_def.include_return_schema = self.include_return_schema
        tool_def.toolset_id = None
        tool_def.capability_id = None
        tool_def.description_authority = 'operator'
        return tool_def

    async def prepare_tool_def(self, ctx: RunContext[ToolAgentDepsT]) -> ToolDefinition | None:
        """Get the tool definition.

        By default, this method creates a tool definition, then either returns it, or calls `self.prepare`
        if it's set.

        Returns:
            return a `ToolDefinition` or `None` if the tools should not be registered for this run.
        """
        tool_def = self.tool_def

        if self.prepare is not None:
            result = self.prepare(ctx, tool_def)
            if inspect.isawaitable(result):
                return await result
            return result
        else:
            return tool_def


_DEFAULT_PREPARE_TOOL_DEF = Tool.prepare_tool_def
_DEFAULT_TOOL_DEF_PROP = Tool.tool_def


ObjectJsonSchema: TypeAlias = dict[str, Any]
"""Type representing JSON schema of an object, e.g. where `"type": "object"`.

This type is used to define tools parameters (aka arguments) in [ToolDefinition][pydantic_ai.tools.ToolDefinition].

With PEP-728 this should be a TypedDict with `type: Literal['object']`, and `extra_parts=Any`
"""

ToolDefinitionKind: TypeAlias = Literal['function', 'output', 'external', 'unapproved']
"""How a tool is invoked: see [`ToolDefinition.kind`][pydantic_ai.tools.ToolDefinition.kind].

Distinct from [`ToolKind`][pydantic_ai.messages.ToolKind], which says what a tool is.
"""

if TYPE_CHECKING:
    # TODO(v3): remove this deprecated alias and the `__getattr__` at the bottom of this module.
    ToolKind: TypeAlias = ToolDefinitionKind


if TYPE_CHECKING:

    class _ToolKindField:
        """How type checkers see `ToolDefinition.tool_kind`: set as a `ToolKind` or its id, read as the id.

        At runtime the field is a plain `ToolPartKind | None`, which `ToolDefinition.__post_init__`
        normalizes, so reading it costs nothing.
        """

        @overload
        def __get__(self, obj: None, owner: type[Any]) -> None: ...

        @overload
        def __get__(self, obj: object, owner: type[Any]) -> ToolPartKind | None: ...

        def __get__(self, obj: object | None, owner: type[Any]) -> ToolPartKind | None: ...

        def __set__(self, obj: object, value: _messages.ToolKindLike | None) -> None: ...


KindArgsT = TypeVar('KindArgsT')
"""The arguments shape of the [`ToolKind`][pydantic_ai.messages.ToolKind] given to a tool decorator."""

KindContentT = TypeVar('KindContentT')
"""The result shape of the [`ToolKind`][pydantic_ai.messages.ToolKind] given to a tool decorator."""

_KindArgsT_co = TypeVar('_KindArgsT_co', covariant=True)
_KindContentT = TypeVar('_KindContentT')
_DecoratorDepsT = TypeVar('_DecoratorDepsT')
_KindParams = ParamSpec('_KindParams')

KindedToolResult: TypeAlias = (
    'KindContentT | ToolReturn[KindContentT] | Awaitable[KindContentT] | Awaitable[ToolReturn[KindContentT]]'
)
"""What a tool function with a [`ToolKind`][pydantic_ai.messages.ToolKind] returns: the kind's result shape, maybe wrapped in a `ToolReturn` and awaitable."""


class KindedToolPlainDecorator(Protocol[_KindArgsT_co, _KindContentT]):
    """The decorator `tool_plain(tool_kind=...)` returns, which checks the function against the kind's shapes.

    The function either takes the kind's arguments shape as its one parameter, or the shape's fields as
    separate parameters; either way it returns the kind's result shape. Type checkers can only check the
    parameters of the first form; the second is checked when the agent collects its tools.
    """

    @overload
    def __call__(
        self, func: Callable[[_KindArgsT_co], KindedToolResult[_KindContentT]], /
    ) -> Callable[[_KindArgsT_co], KindedToolResult[_KindContentT]]: ...

    @overload
    def __call__(
        self, func: Callable[_KindParams, KindedToolResult[_KindContentT]], /
    ) -> Callable[_KindParams, KindedToolResult[_KindContentT]]: ...


class KindedToolDecorator(Protocol[_DecoratorDepsT, _KindArgsT_co, _KindContentT]):
    """The decorator `tool(tool_kind=...)` returns, which checks the function against the kind's shapes.

    Like [`KindedToolPlainDecorator`][pydantic_ai.tools.KindedToolPlainDecorator], for a function that
    takes [`RunContext`][pydantic_ai.tools.RunContext] as its first parameter.
    """

    @overload
    def __call__(
        self,
        func: Callable[[RunContext[_DecoratorDepsT], _KindArgsT_co], KindedToolResult[_KindContentT]],
        /,
    ) -> Callable[[RunContext[_DecoratorDepsT], _KindArgsT_co], KindedToolResult[_KindContentT]]: ...

    @overload
    def __call__(
        self,
        func: Callable[Concatenate[RunContext[_DecoratorDepsT], _KindParams], KindedToolResult[_KindContentT]],
        /,
    ) -> Callable[Concatenate[RunContext[_DecoratorDepsT], _KindParams], KindedToolResult[_KindContentT]]: ...


@dataclass(repr=False, kw_only=True)
class ToolAnnotations:
    """Hints describing how a tool behaves, mirroring the [MCP `ToolAnnotations`](https://modelcontextprotocol.io/specification/2025-11-25/server/tools#tool) vocabulary, plus `long_running` and `model_facing`.

    They state the tool author's intent so that capabilities (permission safelists, mutation tracking,
    staleness/checkpointing) can reason about how a tool behaves without pattern-matching tool
    names. A capability may act on an annotation that's set, since it was set on purpose; one left `None`
    means nothing and never changes behavior. They are not part of the tool schema a model receives; a
    realtime session acts on [`long_running`][pydantic_ai.tools.ToolAnnotations.long_running] per
    provider. Annotations on tools from an MCP server are what that server declares, so only act on them
    for servers you trust.

    The default for every hint is `None`, meaning "unknown/unspecified", which is distinct from an
    explicit `True` or `False`.
    """

    read_only: bool | None = None
    """If `True`, the tool does not modify its environment (MCP `readOnlyHint`)."""

    destructive: bool | None = None
    """If `True`, the tool may perform destructive updates; if `False`, it performs only additive updates (MCP `destructiveHint`).

    Only meaningful when `read_only` is not `True`.
    """

    idempotent: bool | None = None
    """If `True`, calling the tool repeatedly with the same arguments has no additional effect (MCP `idempotentHint`).

    Only meaningful when `read_only` is not `True`.
    """

    open_world: bool | None = None
    """If `True`, the tool may interact with an "open world" of external entities; if `False`, its domain of interaction is closed (MCP `openWorldHint`).

    For example, a web search tool's world is open, whereas a memory tool's is not.
    """

    long_running: bool | None = None
    """If `True`, the tool typically takes seconds or more to complete; if `False`, it returns quickly.

    Consumers such as realtime sessions, durable execution engines, and UIs may act on it when it's set. MCP has
    no equivalent hint, so it's never set on tools loaded from an MCP server.
    """

    model_facing: bool | None = None
    """If `True`, the tool exists to give the model something it has to receive itself (tool definitions, instructions, a screenshot to look at).

    The tool then only does its job when the model calls it and sees the result directly, so consumers that run
    tools on the model's behalf, such as code that calls tools, should leave it to the model. Pydantic AI sets it on
    the `search_tools` and `load_capability` tools. MCP has no equivalent hint, so it's never set on tools loaded
    from an MCP server.
    """

    __repr__ = _utils.dataclasses_no_defaults_repr


@dataclass(repr=False, kw_only=True)
class ToolDefinition:
    """Definition of a tool passed to a model.

    This is used for both function tools and output tools.
    """

    name: str
    """The name of the tool."""

    parameters_json_schema: ObjectJsonSchema = field(default_factory=lambda: {'type': 'object', 'properties': {}})
    """The JSON schema for the tool's parameters."""

    description: str | None = None
    """The description of the tool."""

    outer_typed_dict_key: str | None = None
    """The key in the outer [TypedDict] that wraps an output tool.

    This will only be set for output tools which don't have an `object` JSON schema.
    """

    strict: bool | None = None
    """Whether to enforce (vendor-specific) strict schema adherence for tool calls.

    Setting this to `True` while using a supported model requests the provider's native schema-enforcement
    feature. On some providers that imposes restrictions on the tool's JSON schema (e.g. every property
    required, `additionalProperties: false`) in exchange for constrained generation; on Google it maps to
    Gemini's `VALIDATED` function-calling mode, which needs no schema rewrites.

    When `False`, never use strict mode for the tool. On Google, any function or output tool with
    `strict=False` keeps the whole request on `AUTO` (Gemini's mode is request-wide, not per-tool).
    When `None` (the default), the value is inferred per provider: OpenAI enables strict mode when the
    `parameters_json_schema` is strict-compatible; Google defaults to `VALIDATED` on supported models
    (Gemini 2.5+); Anthropic, Bedrock and Mistral leave it off unless you explicitly set `strict=True`.

    Note: this is currently supported by OpenAI, Anthropic, Google, Mistral, and Bedrock models. See
    [Strict Mode](https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#strict-mode) for the full per-provider table.
    """

    sequential: bool = False
    """Whether this tool acts as a barrier that runs alone, not overlapping with other tool calls.

    A `sequential=True` tool acts as a barrier: it runs alone, with tools the model emitted before it
    completing first and tools emitted after it starting only once it finishes. Other tools still run
    in parallel around it. To run an entire run's tools serially, use
    [`ToolManager.parallel_execution_mode('sequential')`][pydantic_ai.tool_manager.ToolManager.parallel_execution_mode]
    instead.
    """

    kind: ToolDefinitionKind = field(default='function')
    """The kind of tool:

    - `'function'`: a tool that will be executed by Pydantic AI during an agent run and has its result returned to the model
    - `'output'`: a tool that passes through an output value that ends the run
    - `'external'`: a tool whose result will be produced outside of the Pydantic AI agent run in which it was called, because it depends on an upstream service (or user) or could take longer to generate than it's reasonable to keep the agent process running.
        See the [tools documentation](../deferred-tools.md#deferred-tools) for more info.
    - `'unapproved'`: a tool that requires human-in-the-loop approval.
        See the [tools documentation](../deferred-tools.md#human-in-the-loop-tool-approval) for more info.
    """

    metadata: dict[str, Any] | None = None
    """Tool metadata that can be set by the toolset this tool came from. It is not sent to the model, but can be used for filtering and tool behavior customization.

    For MCP tools, this contains the `meta` and `annotations` fields from the tool definition, as well as a `task` flag indicating whether the toolset will use task-augmented execution for the tool. The typed form of an MCP tool's annotations is [`annotations`][pydantic_ai.tools.ToolDefinition.annotations]; the raw `annotations` entry here is kept as the server sent it.
    """

    annotations: ToolAnnotations | None = None
    """Optional [behavior hints][pydantic_ai.tools.ToolAnnotations] describing how this tool behaves (read-only, destructive, idempotent, open-world, long-running, model-facing).

    They are not part of the tool schema a model receives; a realtime session acts on
    [`long_running`][pydantic_ai.tools.ToolAnnotations.long_running] per provider. They let capabilities
    reason about tool behavior instead of pattern-matching tool names. Populated from a tool's MCP
    `ToolAnnotations` or from the `annotations` argument on `@agent.tool` / `Tool(...)`. Defaults to `None`
    (unknown).
    """

    timeout: float | None = None
    """Timeout in seconds for tool execution.

    If the tool takes longer than this, a retry prompt is returned to the model.
    Defaults to None (no timeout).
    """

    durable: bool | None = None
    """Where a [durable execution](../durable_execution/overview.md#running-a-tool-outside-the-durable-unit) engine runs this tool.

    `False` runs it outside its durable unit (activity, step or task), in workflow code, on every engine built on
    the durable execution backend. Only async function tools can do that; an engine raises a
    [`UserError`][pydantic_ai.exceptions.UserError] for any other tool it wraps.
    `None` (the default) and `True` keep the engine's default placement; `True` lets a `prepare` function undo an
    earlier `durable=False`, but not an opt-out in the engine's own per-tool config, such as Temporal's
    `tool_activity_config`. An engine's own metadata key, such as `metadata={'temporal': ...}`, wins when it's set
    on the tool.

    Not sent to the model.
    """

    ui_visibility: ToolUIVisibility | None = None
    """What a [UI adapter](../ui/overview.md#tool-visibility) sends a client for this tool's calls and returns.

    - `'public'`: the call and the result, in full.
    - `'redacted'`: the call, with its arguments, and a placeholder instead of the result.
    - `'private'`: neither the call nor the result.

    `None` (the default) means the adapter's `default_ui_visibility`, which is `'public'` unless you set it.
    The value is stamped on the call and return parts when the model calls the tool, and the adapters read the
    stamp, so a conversation reloaded from history is sent the way it was streamed. The stored history always
    keeps the full return.

    An `'external'` tool is always `'public'`, since its result comes from the client, as is an output tool, whose
    arguments are the run's answer. An `'unapproved'` tool set to `'private'` is shown as `'redacted'`, so the user
    can see the call they're asked to approve; so is a `'private'` tool that defers its call at runtime.

    It covers the call and its return value. Content sent with [`ToolReturn.content`][pydantic_ai.messages.ToolReturn]
    is a separate user message, which `dump_messages` sends to the client as one.

    Not sent to the model.
    """

    defer_loading: bool = False
    """Whether this tool should be hidden from the model until something explicitly surfaces it.

    Set on `Tool(defer_loading=True)` (or via a custom toolset) to opt this tool into
    deferred loading. This author intent remains stable after the tool is revealed;
    current wire placement is tracked separately by
    [`ModelRequestParameters.tool_visibility`][pydantic_ai.models.ModelRequestParameters.tool_visibility].

    See [Tool Search](../tools-advanced.md#tool-search) for more info.
    """

    unless_native: Annotated[
        str | None,
        # Old names were `prefer_builtin` and (after the builtin → native rename in https://github.com/pydantic/pydantic-ai/issues/5338)
        # `prefer_native`; keep accepting both for serialized-history backward compat.
        Field(validation_alias=AliasChoices('unless_native', 'prefer_native', 'prefer_builtin')),
    ] = None
    """If set, this tool is dropped from the wire when the named native tool is supported by the model.

    Generic version of the old `prefer_builtin` flag: a function tool carrying
    `unless_native='web_search'` is treated as a local fallback for the
    [`WebSearchTool`][pydantic_ai.native_tools.WebSearchTool] native tool and silently
    removed from the request whenever the model handles `WebSearchTool` natively. It
    stays in the request when the native tool isn't supported.
    """

    with_native: str | None = None
    """If set, this tool is a member of a corpus the named native tool manages.

    Symmetric pair with `unless_native`:

    * `unless_native='X'` — drop me from the wire when X is supported (local fallback).
    * `with_native='X'` — I belong to X's corpus, so X's adapter decides my wire format.

    Set by `ToolSearchToolset` on the deferred tools the model may search for, and only those: a
    tool an on-demand capability gates is deferred without being searchable, and carries
    `defer_loading` alone. When the named native tool isn't supported by the model, this is cleared
    — a corpus with no manager is not a corpus — which is independent of whether the tool stays on
    the wire; that's `defer_loading`'s question.
    """

    if TYPE_CHECKING:
        tool_kind: _ToolKindField = _ToolKindField()
    else:
        tool_kind: ToolPartKind | None = None
    """What this tool is, independent of its name (e.g. `'tool-search'`), for tools with typed parts.

    Set it to a [`ToolKind`][pydantic_ai.messages.ToolKind] or its id; either way it reads back as the id.

    The tool's call and return parts carry it and are promoted to the typed subclasses
    registered for it (such as [`ToolSearchCallPart`][pydantic_ai.messages.ToolSearchCallPart]
    and [`ToolSearchReturnPart`][pydantic_ai.messages.ToolSearchReturnPart]), so code can
    recognize the tool with `isinstance` even when it has been renamed or prefixed. A run whose
    tools include a kind that isn't defined, or whose parameters or return type don't fit their
    kind's shapes, raises `UserError` (see [Typed tool parts](../tools-advanced.md#typed-tool-parts)),
    while a stored definition with one still loads. Leave as `None` for tools that have no typed parts.

    `part.tool_kind == 'tool-search'` answers which tool a part belongs to, whatever its outcome
    and whether search ran server-side or locally. To read a search result, check
    `isinstance(part, ToolSearchReturnPart | NativeToolSearchReturnPart)` instead: a failed or
    denied return keeps its `tool_kind`, but its content is an error, not the typed result.

    Distinct from [`kind`][pydantic_ai.tools.ToolDefinition.kind], which is about invocation
    semantics (`'function'` / `'output'` / `'external'` / `'unapproved'`).
    """

    if TYPE_CHECKING:
        unless_tool_kind: _ToolKindField = _ToolKindField()
    else:
        unless_tool_kind: ToolPartKind | None = None
    """If set, this tool is left out of the run step when another tool in it has this [`tool_kind`][pydantic_ai.tools.ToolDefinition.tool_kind].

    Set it to a [`ToolKind`][pydantic_ai.messages.ToolKind] or its id; either way it reads back as the id.

    The local-tool counterpart of [`unless_native`][pydantic_ai.tools.ToolDefinition.unless_native]: a
    capability's own reader tool can name the kind of a general file reader, and then steps aside
    whenever such a reader is on the agent, whatever that tool is called. It is resolved when the run
    step's tools are collected, after `prepare_tools`, so the tool left out is neither sent to the model
    nor callable, and [`RunContext.tool_name_for_kind`][pydantic_ai.tools.RunContext.tool_name_for_kind]
    doesn't return it. A tool hidden by deferred loading counts as present, so the decision doesn't
    change when that tool is revealed mid-run.

    A tool is only left out in favor of a tool that stays. When tools would each be left out in favor
    of the other, the one listed first in the step's tools stays, and every tool whose kind it names
    steps aside. A tool is never left out unless a tool it names stays, so a cycle that can't meet every
    rule can keep a tool beside one whose kind it names.
    See [Superseding a tool by kind](../tools-advanced.md#unless-tool-kind).
    """

    return_schema: ObjectJsonSchema | None = None
    """The JSON schema for the tool's return value.

    For models that natively support return schemas (e.g. Google Gemini), this is passed as a
    structured field in the API request. For other models, it is injected into the tool's
    description as JSON text. Only included when `include_return_schema` resolves to `True`.
    """

    include_return_schema: bool | None = None
    """Whether to include the return schema in the tool definition sent to the model.

    When `True`, the `return_schema` will be preserved and sent to the model.
    When `False`, the `return_schema` will be cleared before sending.
    When `None` (default), defaults to `False` unless the
    [`IncludeToolReturnSchemas`][pydantic_ai.capabilities.IncludeToolReturnSchemas] capability is used.
    """

    toolset_id: str | None = None
    """The ID of the toolset that this tool belongs to.

    Set automatically when tools are collected from toolsets. Can be used by capabilities
    (e.g. durable execution) to apply per-toolset configuration to tool operations.
    """

    capability_id: str | None = None
    """The id of the capability that contributed this tool, or `None` if the tool is not owned by a capability.

    Assigned once when the run's capabilities are set up and then carried on the `ToolDefinition`
    for the rest of that run — it does not change or reset between steps. For a tool owned by a
    deferred capability it gates visibility: the tool is revealed once that capability's id appears
    in [`RunContext.loaded_capability_ids`][pydantic_ai.tools.RunContext.loaded_capability_ids].
    """

    description_authority: Annotated[Authority, Field(exclude_if=lambda authority: authority == 'operator')] = (
        'operator'
    )
    """Who wrote this definition's text, and so how much authority it carries: the description, and every description,
    title and example inside the parameter and return JSON schemas.

    `'operator'`, the default, is right for a tool defined in code. A toolset that builds definitions from data it
    doesn't control sets it from its source: an [`MCP`][pydantic_ai.capabilities.MCP] capability lowered below
    `'operator'`, for one. Text from below `'operator'` never goes to the model as the application's own, in a native
    tool slot or in a system or developer field: the tools of a toolset whose definitions are below it are offered
    through one tool that calls them by name, with their catalog stated as framed data at this authority.

    It only goes down. A wrapper that derives its definitions with `dataclasses.replace` keeps it, as the built-in
    ones do, and a `prepare` function can't raise it: its result is clamped to the level the definition came in with.
    A custom wrapper that builds a new `ToolDefinition` from a lowered one isn't clamped: it must copy
    `description_authority` over, or the text goes out as the operator's. Not sent to the model.
    """

    @cached_property
    def function_signature(self) -> FunctionSignature:
        """The function signature shape for this tool.

        Lazily computed from `parameters_json_schema` and `return_schema` on first access.
        Name and description are not stored on the signature — pass them at render time
        via `sig.render(body, name=td.name, description=td.description)`.
        """
        return FunctionSignature.from_schema(
            name=self.name,
            parameters_schema=self.parameters_json_schema,
            return_schema=self.return_schema,
        )

    def render_signature(self, body: str, **kwargs: Any) -> str:
        """Render the function signature with this tool's name and description.

        Convenience wrapper around `self.function_signature.render()` that
        supplies `name` and `description` from this tool definition.
        """
        return self.function_signature.render(body, name=self.name, description=self.description, **kwargs)

    def __post_init__(self) -> None:
        if self.tool_kind is not None and self.tool_kind.__class__ is not str:
            self.tool_kind = _tool_kind_id(self.tool_kind)
        if self.unless_tool_kind is not None and self.unless_tool_kind.__class__ is not str:
            self.unless_tool_kind = _tool_kind_id(self.unless_tool_kind)

    @property
    def defer(self) -> bool:
        """Whether calls to this tool will be deferred.

        See the [tools documentation](../deferred-tools.md#deferred-tools) for more info.
        """
        return self.kind in ('external', 'unapproved')

    __repr__ = _utils.dataclasses_no_defaults_repr


_OBJECT_NEW = object.__new__
_NEW_TOOL_DEF = partial(object.__new__, ToolDefinition)

_TOOL_DEF_FIELD_NAMES: frozenset[str] = frozenset(f.name for f in fields(ToolDefinition))
_TOOL_DEF_FIELD_GETTERS: tuple[tuple[str, Callable[[ToolDefinition], Any]], ...] = tuple(
    (f.name, attrgetter(f.name)) for f in fields(ToolDefinition)
)

_COPY_TOOL_DEF_INLINE_FIELDS = frozenset(
    {
        'with_native',
        'return_schema',
        'toolset_id',
        'defer_loading',
        'tool_kind',
        'unless_tool_kind',
        'capability_id',
        'description_authority',
    }
)


def _normalize_tool_kind_field(value: Any) -> ToolPartKind | None:
    if value is None or value.__class__ is str:
        return value
    return _tool_kind_id(value)


def _copy_tool_def_with(tool_def: ToolDefinition, field_name: str, value: Any) -> ToolDefinition:  # pyright: ignore[reportUnusedFunction]
    """Shallow-copy an exact `ToolDefinition` with a single field updated, keeping PEP 412 inline values.

    Preserves `dataclasses.replace` semantics: subclasses fall back to `dataclasses.replace`,
    the `function_signature` cached property is dropped, and `tool_kind` / `unless_tool_kind`
    values are normalized to their string ids.
    """
    if type(tool_def) is not ToolDefinition:
        return replace(tool_def, **{field_name: value})
    if field_name not in _COPY_TOOL_DEF_INLINE_FIELDS:
        return _replace_tool_def(tool_def, **{field_name: value})
    tool_kind = _normalize_tool_kind_field(value if field_name == 'tool_kind' else tool_def.tool_kind)
    unless_tool_kind = _normalize_tool_kind_field(
        value if field_name == 'unless_tool_kind' else tool_def.unless_tool_kind
    )
    new_def: Any = _NEW_TOOL_DEF()
    new_def.name = tool_def.name
    new_def.parameters_json_schema = tool_def.parameters_json_schema
    new_def.description = tool_def.description
    new_def.outer_typed_dict_key = tool_def.outer_typed_dict_key
    new_def.strict = tool_def.strict
    new_def.sequential = tool_def.sequential
    new_def.kind = tool_def.kind
    new_def.metadata = tool_def.metadata
    new_def.annotations = tool_def.annotations
    new_def.timeout = tool_def.timeout
    new_def.durable = tool_def.durable
    new_def.ui_visibility = tool_def.ui_visibility
    new_def.defer_loading = value if field_name == 'defer_loading' else tool_def.defer_loading
    new_def.unless_native = tool_def.unless_native
    new_def.with_native = value if field_name == 'with_native' else tool_def.with_native
    new_def.tool_kind = tool_kind
    new_def.unless_tool_kind = unless_tool_kind
    new_def.return_schema = value if field_name == 'return_schema' else tool_def.return_schema
    new_def.include_return_schema = tool_def.include_return_schema
    new_def.toolset_id = value if field_name == 'toolset_id' else tool_def.toolset_id
    new_def.capability_id = value if field_name == 'capability_id' else tool_def.capability_id
    new_def.description_authority = value if field_name == 'description_authority' else tool_def.description_authority
    return new_def


def _copy_tool_def_with_native(tool_def: ToolDefinition, with_native: str | None) -> ToolDefinition:  # pyright: ignore[reportUnusedFunction]
    """Shallow-copy an exact `ToolDefinition` with `with_native` updated, keeping PEP 412 inline values."""
    if type(tool_def) is not ToolDefinition:
        return replace(tool_def, with_native=with_native)
    tool_kind = _normalize_tool_kind_field(tool_def.tool_kind)
    unless_tool_kind = _normalize_tool_kind_field(tool_def.unless_tool_kind)
    new_def: ToolDefinition = _NEW_TOOL_DEF()
    new_def.name = tool_def.name
    new_def.parameters_json_schema = tool_def.parameters_json_schema
    new_def.description = tool_def.description
    new_def.outer_typed_dict_key = tool_def.outer_typed_dict_key
    new_def.strict = tool_def.strict
    new_def.sequential = tool_def.sequential
    new_def.kind = tool_def.kind
    new_def.metadata = tool_def.metadata
    new_def.annotations = tool_def.annotations
    new_def.timeout = tool_def.timeout
    new_def.durable = tool_def.durable
    new_def.ui_visibility = tool_def.ui_visibility
    new_def.defer_loading = tool_def.defer_loading
    new_def.unless_native = tool_def.unless_native
    new_def.with_native = with_native
    new_def.tool_kind = tool_kind
    new_def.unless_tool_kind = unless_tool_kind
    new_def.return_schema = tool_def.return_schema
    new_def.include_return_schema = tool_def.include_return_schema
    new_def.toolset_id = tool_def.toolset_id
    new_def.capability_id = tool_def.capability_id
    new_def.description_authority = tool_def.description_authority
    return new_def


def _copy_tool_def_resolved(  # pyright: ignore[reportUnusedFunction]
    tool_def: ToolDefinition,
    description: str | None,
    return_schema: dict[str, Any] | None,
    with_native: str | None,
) -> ToolDefinition:
    """Shallow-copy an exact `ToolDefinition` with resolved description, return schema, and `with_native`."""
    if type(tool_def) is not ToolDefinition:
        return replace(tool_def, description=description, return_schema=return_schema, with_native=with_native)
    tool_kind = _normalize_tool_kind_field(tool_def.tool_kind)
    unless_tool_kind = _normalize_tool_kind_field(tool_def.unless_tool_kind)
    new_def: ToolDefinition = _NEW_TOOL_DEF()
    new_def.name = tool_def.name
    new_def.parameters_json_schema = tool_def.parameters_json_schema
    new_def.description = description
    new_def.outer_typed_dict_key = tool_def.outer_typed_dict_key
    new_def.strict = tool_def.strict
    new_def.sequential = tool_def.sequential
    new_def.kind = tool_def.kind
    new_def.metadata = tool_def.metadata
    new_def.annotations = tool_def.annotations
    new_def.timeout = tool_def.timeout
    new_def.durable = tool_def.durable
    new_def.ui_visibility = tool_def.ui_visibility
    new_def.defer_loading = tool_def.defer_loading
    new_def.unless_native = tool_def.unless_native
    new_def.with_native = with_native
    new_def.tool_kind = tool_kind
    new_def.unless_tool_kind = unless_tool_kind
    new_def.return_schema = return_schema
    new_def.include_return_schema = tool_def.include_return_schema
    new_def.toolset_id = tool_def.toolset_id
    new_def.capability_id = tool_def.capability_id
    new_def.description_authority = tool_def.description_authority
    return new_def


def _replace_tool_def(tool_def: ToolDefinition, /, **changes: Any) -> ToolDefinition:
    """Shallow-copy an exact `ToolDefinition` without `dataclasses.replace` field reflection.

    Preserves `dataclasses.replace` semantics: subclasses fall back to `dataclasses.replace`,
    unknown field names raise `TypeError`, the `function_signature` cached property and any
    ad-hoc dynamic attributes are dropped, and `tool_kind` / `unless_tool_kind` values are
    always normalized to their string ids.
    """
    if type(tool_def) is not ToolDefinition:
        return replace(tool_def, **changes)
    if not changes.keys() <= _TOOL_DEF_FIELD_NAMES:
        unknown = ', '.join(sorted((changes.keys() - _TOOL_DEF_FIELD_NAMES), key=str))
        raise TypeError(f'Invalid field name(s) for ToolDefinition: {unknown}')
    tool_kind = _normalize_tool_kind_field(changes['tool_kind'] if 'tool_kind' in changes else tool_def.tool_kind)
    unless_tool_kind = _normalize_tool_kind_field(
        changes['unless_tool_kind'] if 'unless_tool_kind' in changes else tool_def.unless_tool_kind
    )
    new_def: Any = _NEW_TOOL_DEF()
    for field_name, getter in _TOOL_DEF_FIELD_GETTERS:
        setattr(new_def, field_name, changes[field_name] if field_name in changes else getter(tool_def))
    new_def.tool_kind = tool_kind
    new_def.unless_tool_kind = unless_tool_kind
    return new_def


def __getattr__(name: str) -> object:
    if name == 'ToolKind':
        warnings.warn(
            '`pydantic_ai.tools.ToolKind` has been renamed to `ToolDefinitionKind`; `ToolKind` is now the '
            '`pydantic_ai.ToolKind` class that says what a tool is. Update your imports; this deprecated alias will '
            'be removed in v3.',
            PydanticAIDeprecationWarning,
            stacklevel=2,
        )
        return ToolDefinitionKind
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

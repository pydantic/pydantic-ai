from __future__ import annotations

import copy
import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Final, Generic, Literal, Protocol, TypeGuard, cast, overload

from pydantic import GetCoreSchemaHandler, GetJsonSchemaHandler
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import PydanticCustomError, core_schema
from typing_extensions import TypeAliasType, TypeForm, TypeVar

from . import _utils, exceptions
from ._json_schema import InlineDefsJsonSchemaTransformer, require_rubric_scale
from ._json_schema_validation import json_schema_validator
from ._removed_names import removed_names_getattr
from ._run_context import RunContext
from .messages import (
    _OUTPUT_TOOL_PART_KIND,  # pyright: ignore[reportPrivateUsage]
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]
    ToolCallPart,
    ToolReturnPart,
)
from .tools import ObjectJsonSchema, ToolDefinition

__all__ = (
    # classes
    'ToolOutput',
    'NativeOutput',
    'PromptedOutput',
    'TextOutput',
    'PendingModelResponse',
    'StructuredDict',
    'Choice',
    'Choices',
    'Rubric',
    'BoolCriteria',
    'OutputObjectDefinition',
    'OutputContext',
    # types
    'OutputDataT',
    'OutputMode',
    'StructuredOutputMode',
    'OutputSpec',
    'OutputTypeOrFunction',
    'TextOutputFunc',
    'DEFAULT_OUTPUT_TOOL_NAME',
    'is_output_tool_part',
)

T = TypeVar('T')
T_co = TypeVar('T_co', covariant=True)
ChoiceValueT = TypeVar('ChoiceValueT')
"""Function-scoped type variable for what a `Choice` stands for, so `Choice.__init__` can specialize `self`."""

OutputDataT = TypeVar('OutputDataT', default=str, covariant=True)
"""Covariant type variable for the output data type of a run."""

# TODO(v3): remove the `tool_or_text` output mode
OutputMode = Literal['text', 'tool', 'native', 'prompted', 'tool_or_text', 'image', 'auto']
"""All output modes.

- `tool_or_text` is deprecated and no longer in use.
- `auto` means the model will automatically choose a structured output mode based on the model's `ModelProfile.default_structured_output_mode`.
"""
StructuredOutputMode = Literal['tool', 'native', 'prompted']
"""Output modes that can be used for structured output. Used by ModelProfile.default_structured_output_mode"""


OutputTypeOrFunction = TypeAliasType(
    'OutputTypeOrFunction',
    type[T_co] | TypeForm[T_co] | Callable[..., Awaitable[T_co] | T_co],
    type_params=(T_co,),
)
"""Definition of an output type or function.

You should not need to import or use this type directly.

See [output docs](../output.md) for more information.
"""


class _NoneOutput(Protocol[T_co]):
    """The type of a bare `None` output type, as seen by a type checker.

    `None` in `output_type=[Foo, None]` or `ToolOutput(None)` is a value, not a type, so `type[T]` cannot match it
    and would not add `None` to the output type if it did. Matching `None` structurally binds `T` to `None` through
    `__class__`, while `__bool__` returning `Literal[False]` keeps other values out (a class annotating its own
    `__bool__` that way would also match). A list of only `None` still type-checks, though it is refused at run time.

    Pyright 1.1.412 and later also matches `None` as a `TypeForm`, so this is for older Pyright versions.
    """

    @property
    def __class__(self) -> type[T_co]: ...  # pyright: ignore[reportIncompatibleMethodOverride]

    def __bool__(self) -> Literal[False]: ...


TextOutputFunc = TypeAliasType(
    'TextOutputFunc',
    Callable[[RunContext[Any], str], Awaitable[T_co] | T_co] | Callable[[str], Awaitable[T_co] | T_co],
    type_params=(T_co,),
)
"""Definition of a function that will be called to process the model's plain text output. The function must take a single string argument.

You should not need to import or use this type directly.

See [text output docs](../output.md#text-output) for more information.
"""


@dataclass(init=False)
class ToolOutput(Generic[OutputDataT]):
    """Marker class to use a tool for output and optionally customize the tool.

    Example:
    ```python {title="tool_output.py"}
    from pydantic import BaseModel

    from pydantic_ai import Agent, ToolOutput


    class Fruit(BaseModel):
        name: str
        color: str


    class Vehicle(BaseModel):
        name: str
        wheels: int


    agent = Agent(
        'openai:gpt-5.2',
        output_type=[
            ToolOutput(Fruit, name='return_fruit'),
            ToolOutput(Vehicle, name='return_vehicle'),
        ],
    )
    result = agent.run_sync('What is a banana?')
    print(repr(result.output))
    #> Fruit(name='banana', color='yellow')
    ```
    """

    output: OutputTypeOrFunction[OutputDataT]
    """An output type or function."""
    name: str | None
    """The name of the tool that will be passed to the model. If not specified and only one output is provided, `final_result` will be used. If multiple outputs are provided, the name of the output type or function will be added to the tool name."""
    description: str | None
    """The description of the tool that will be passed to the model. If not specified, the docstring of the output type or function will be used."""
    max_retries: int | None
    """Per-tool retry limit for this output tool.

    Overrides the output side of the agent's retry budget, which itself acts as the per-tool default
    for output tools that do not specify their own limit. If not set, the agent-level value is used.
    """
    strict: bool | None
    """Whether to use strict mode for the tool."""
    sequential: bool
    """Whether this output tool must run as a barrier, not overlapping with other tool calls.

    Only meaningful under `end_strategy='exhaustive'`, where tools otherwise run in parallel: a
    `sequential=True` output tool runs alone, so function tools the model emitted before it complete
    first. Under `'early'`/`'graceful'` output tools already run sequentially, so this has no effect.
    """

    def __init__(
        self,
        type_: OutputTypeOrFunction[OutputDataT] | _NoneOutput[OutputDataT],
        *,
        name: str | None = None,
        description: str | None = None,
        max_retries: int | None = None,
        strict: bool | None = None,
        sequential: bool = False,
    ):
        if max_retries is not None and max_retries < 0:
            raise exceptions.UserError(f'max_retries must be >= 0, got {max_retries}')
        # A bare `None` is kept as is: the output schema treats it as the `None` output type.
        self.output = cast(OutputTypeOrFunction[OutputDataT], type_)
        self.name = name
        self.description = description
        self.max_retries = max_retries
        self.strict = strict
        self.sequential = sequential


@dataclass(init=False)
class NativeOutput(Generic[OutputDataT]):
    """Marker class to use the model's native structured outputs functionality for outputs and optionally customize the name and description.

    Example:
    ```python {title="native_output.py" requires="tool_output.py"}
    from pydantic_ai import Agent, NativeOutput

    from tool_output import Fruit, Vehicle

    agent = Agent(
        'openai:gpt-5.2',
        output_type=NativeOutput(
            [Fruit, Vehicle],
            name='Fruit or vehicle',
            description='Return a fruit or vehicle.'
        ),
    )
    result = agent.run_sync('What is a Ford Explorer?')
    print(repr(result.output))
    #> Vehicle(name='Ford Explorer', wheels=4)
    ```
    """

    outputs: OutputTypeOrFunction[OutputDataT] | Sequence[OutputTypeOrFunction[OutputDataT]]
    """The output types or functions."""
    name: str | None
    """The name of the structured output that will be passed to the model. If not specified and only one output is provided, the name of the output type or function will be used."""
    description: str | None
    """The description of the structured output that will be passed to the model. If not specified and only one output is provided, the docstring of the output type or function will be used."""
    strict: bool | None
    """Whether to use strict mode for the output, if the model supports it."""
    template: str | Literal[False] | None
    """Template for the prompt passed to the model.
    The '{schema}' placeholder will be replaced with the output JSON schema.
    If no template is specified but the model's profile indicates that it requires the schema to be sent as a prompt, the default template specified on the profile will be used.
    Set to `False` to disable the schema prompt entirely.
    """

    def __init__(
        self,
        outputs: OutputTypeOrFunction[OutputDataT]
        | Sequence[OutputTypeOrFunction[OutputDataT] | _NoneOutput[OutputDataT]],
        *,
        name: str | None = None,
        description: str | None = None,
        strict: bool | None = None,
        template: str | Literal[False] | None = None,
    ):
        # A bare `None` item stays in the list: the output schema treats it as the `None` output type.
        self.outputs = cast(OutputTypeOrFunction[OutputDataT] | Sequence[OutputTypeOrFunction[OutputDataT]], outputs)
        self.name = name
        self.description = description
        self.strict = strict
        self.template = template


@dataclass(init=False)
class PromptedOutput(Generic[OutputDataT]):
    """Marker class to use a prompt to tell the model what to output and optionally customize the prompt.

    Example:
    ```python {title="prompted_output.py" requires="tool_output.py"}
    from pydantic import BaseModel

    from pydantic_ai import Agent, PromptedOutput

    from tool_output import Vehicle


    class Device(BaseModel):
        name: str
        kind: str


    agent = Agent(
        'openai:gpt-5.2',
        output_type=PromptedOutput(
            [Vehicle, Device],
            name='Vehicle or device',
            description='Return a vehicle or device.'
        ),
    )
    result = agent.run_sync('What is a MacBook?')
    print(repr(result.output))
    #> Device(name='MacBook', kind='laptop')

    agent = Agent(
        'openai:gpt-5.2',
        output_type=PromptedOutput(
            [Vehicle, Device],
            template='Gimme some JSON: {schema}'
        ),
    )
    result = agent.run_sync('What is a Ford Explorer?')
    print(repr(result.output))
    #> Vehicle(name='Ford Explorer', wheels=4)
    ```
    """

    outputs: OutputTypeOrFunction[OutputDataT] | Sequence[OutputTypeOrFunction[OutputDataT]]
    """The output types or functions."""
    name: str | None
    """The name of the structured output that will be passed to the model. If not specified and only one output is provided, the name of the output type or function will be used."""
    description: str | None
    """The description that will be passed to the model. If not specified and only one output is provided, the docstring of the output type or function will be used."""
    template: str | Literal[False] | None
    """Template for the prompt passed to the model.
    The '{schema}' placeholder will be replaced with the output JSON schema.
    If not specified, the default template specified on the model's profile will be used.
    Set to `False` to disable the schema prompt entirely.
    """

    def __init__(
        self,
        outputs: OutputTypeOrFunction[OutputDataT]
        | Sequence[OutputTypeOrFunction[OutputDataT] | _NoneOutput[OutputDataT]],
        *,
        name: str | None = None,
        description: str | None = None,
        template: str | Literal[False] | None = None,
    ):
        # A bare `None` item stays in the list: the output schema treats it as the `None` output type.
        self.outputs = cast(OutputTypeOrFunction[OutputDataT] | Sequence[OutputTypeOrFunction[OutputDataT]], outputs)
        self.name = name
        self.description = description
        self.template = template


@dataclass(kw_only=True)
class PendingModelResponse:
    """A model response that the provider is still working on, such as a batch request or an OpenAI background response.

    This can be used as an agent's `output_type`, alongside the output the model produces. The run then ends with this
    as its output as soon as a model request is left waiting on the provider, instead of waiting for it to finish.

    The run's message history ends in the pending response, so running the agent again with that history checks on
    the same request: the run continues when the response has arrived, or ends with a `PendingModelResponse` again.

    See [Submitting now and collecting later](../batch.md#ending-a-run-while-it-waits) for more information.
    """

    response: ModelResponse
    """The pending response, with [`state`][pydantic_ai.messages.ModelResponse.state] `'suspended'`."""


@dataclass
class OutputObjectDefinition:
    """Definition of an output object used for structured output generation."""

    json_schema: ObjectJsonSchema
    name: str | None = None
    description: str | None = None
    strict: bool | None = None


@dataclass
class OutputContext:
    """Context about the output being processed, passed to output hooks."""

    mode: OutputMode
    """The schema's output mode ('text', 'native', 'prompted', 'tool', 'image', 'auto').

    This reflects the configured schema, not the format of this particular response. For
    example, a `ToolOutputSchema` with a `text_processor` (hybrid mode) reports `'tool'`
    even if the model returned text — check [`tool_call`][pydantic_ai.output.OutputContext.tool_call]
    to distinguish."""
    output_type: type[Any] | None
    """The resolved output type (e.g. MyModel, str). For output functions, the function's input type (what the model produces)."""
    object_def: OutputObjectDefinition | None
    """The output object definition (schema, name, description), if structured output."""
    has_function: bool
    """Whether there's an output function to call in the execute step."""
    function_name: str | None = None
    """Name of the output function that will run, when known. `None` for union processors that dispatch
    by output subtype, or when the schema has no function."""
    tool_call: ToolCallPart | None = None
    """The tool call part, for tool-based output. `None` when the current output did not arrive via a tool call (text or image)."""
    tool_def: ToolDefinition | None = None
    """The tool definition, for tool-based output. `None` when the current output did not arrive via a tool call."""
    allows_text: bool = False
    """Whether the schema accepts text output (including via a `text_processor` on a `ToolOutputSchema`)."""
    allows_image: bool = False
    """Whether the schema accepts image output."""
    allows_deferred_tools: bool = False
    """Whether the schema accepts deferred tool requests as output."""


@dataclass
class TextOutput(Generic[OutputDataT]):
    """Marker class to use text output for an output function taking a string argument.

    Example:
    ```python
    from pydantic_ai import Agent, TextOutput


    def split_into_words(text: str) -> list[str]:
        return text.split()


    agent = Agent(
        'openai:gpt-5.2',
        output_type=TextOutput(split_into_words),
    )
    result = agent.run_sync('Who was Albert Einstein?')
    print(result.output)
    #> ['Albert', 'Einstein', 'was', 'a', 'German-born', 'theoretical', 'physicist.']
    ```

    !!! note
        When streaming, [`stream_text()`][pydantic_ai.result.StreamedRunResult.stream_text] does not apply the
        wrapped function. Use [`stream_output()`][pydantic_ai.result.StreamedRunResult.stream_output] to stream
        the value it produces.
    """

    output_function: TextOutputFunc[OutputDataT]
    """The function that will be called to process the model's plain text output. The function must take a single string argument."""


def StructuredDict(
    json_schema: JsonSchemaValue,
    name: str | None = None,
    description: str | None = None,
    *,
    validate: bool = False,
) -> type[JsonSchemaValue]:
    """Returns a `dict[str, Any]` subclass with a JSON schema attached that will be used for structured output.

    By default the model's output isn't validated against the JSON schema. With `validate=True`, a missing required
    field, a value outside an `enum` or a property that `additionalProperties: false` forbids is sent back to the model
    to fix, like any other output validation error.

    Args:
        json_schema: A JSON schema of type `object` defining the structure of the dictionary content.
        name: Optional name of the structured output. If not provided, the `title` field of the JSON schema will be used if it's present.
        description: Optional description of the structured output. If not provided, the `description` field of the JSON schema will be used if it's present.
        validate: Whether to validate the output against the JSON schema. Values are not converted: `"42"` where the
            schema asks for an integer is an error, not `42`. Partial outputs streamed before the run ends aren't
            checked, so they can be incomplete; the final output is. `pattern` and `patternProperties` are checked with a
            linear-time regex engine, so a pattern that uses lookarounds or backreferences raises a `UserError` here.
            Requires the `jsonschema` package, installed with `pip install "pydantic-ai-slim[jsonschema]"`.

    Example:
    ```python {title="structured_dict.py"}
    from pydantic_ai import Agent, StructuredDict

    schema = {
        'type': 'object',
        'properties': {
            'name': {'type': 'string'},
            'age': {'type': 'integer'}
        },
        'required': ['name', 'age']
    }

    agent = Agent('openai:gpt-5.2', output_type=StructuredDict(schema))
    result = agent.run_sync('Create a person')
    print(result.output)
    #> {'name': 'John Doe', 'age': 30}
    ```
    """
    json_schema = _utils.check_object_json_schema(json_schema)
    # Validation uses the schema as given: inlining `$defs` below overwrites a `$ref`'s sibling keywords, which
    # Draft 2020-12 applies alongside the referenced schema.
    validate_json_schema = json_schema_validator(copy.deepcopy(json_schema)) if validate else None

    # Pydantic `TypeAdapter` fails when `object.__get_pydantic_json_schema__` has `$defs`, so we inline them
    # See https://github.com/pydantic/pydantic/issues/12145
    if '$defs' in json_schema:
        json_schema = InlineDefsJsonSchemaTransformer(json_schema).walk()
        if '$defs' in json_schema:
            raise exceptions.UserError(
                '`StructuredDict` does not currently support recursive `$ref`s and `$defs`. See https://github.com/pydantic/pydantic/issues/12145 for more information.'
            )

    if name:
        json_schema['title'] = name

    if description:
        json_schema['description'] = description

    class _StructuredDict(JsonSchemaValue):
        __is_model_like__ = True

        @classmethod
        def __get_pydantic_core_schema__(
            cls, source_type: Any, handler: GetCoreSchemaHandler
        ) -> core_schema.CoreSchema:
            dict_schema = core_schema.dict_schema(
                keys_schema=core_schema.str_schema(),
                values_schema=core_schema.any_schema(),
            )
            if validate_json_schema is None:
                return dict_schema
            return core_schema.no_info_after_validator_function(validate_json_schema, dict_schema)

        @classmethod
        def __get_pydantic_json_schema__(
            cls, core_schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
        ) -> JsonSchemaValue:
            return json_schema

    return _StructuredDict


@dataclass(init=False)
class Choice(Generic[T_co]):
    """One choice in a [`Choices`][pydantic_ai.output.Choices] set: what it means, and what it stands for.

    Building a set from descriptions alone yields the key the model picked, so `Choice` is only reached for
    when a choice stands for something other than its key:

    ```python {title="choice.py"}
    from pydantic_ai import Agent, Choice, Choices

    Card = Choices(
        {
            'visa': Choice('Any card starting with a 4.', value=4),
            'amex': Choice('Any card starting with a 3.', value=3),
        }
    )

    agent = Agent('openai:gpt-5.2', output_type=Card)
    result = agent.run_sync('4111 1111 1111 1111')
    print(result.output)
    #> 4
    ```
    """

    description: str | None
    """What this choice means, shown to the model beside the choice itself."""

    value: T_co
    """What the picked choice resolves to. Defaults to the choice's own key.

    A callable value is *called* when the model picks this choice, the way an
    [output function](../output.md#output-functions) is, so the run's output is what the action returned.
    It is called with no arguments, so bind what it needs with `functools.partial` or a closure, and it can
    be `async`. A `Choices` set with a callable value can only be used as an agent's `output_type`.
    """

    @overload
    def __init__(self: Choice[str], description: str | None = None) -> None: ...

    @overload
    def __init__(
        self: Choice[ChoiceValueT], description: str | None = None, *, value: Callable[[], Awaitable[ChoiceValueT]]
    ) -> None: ...

    @overload
    def __init__(
        self: Choice[ChoiceValueT], description: str | None = None, *, value: Callable[[], ChoiceValueT]
    ) -> None: ...

    @overload
    def __init__(self: Choice[ChoiceValueT], description: str | None = None, *, value: ChoiceValueT) -> None: ...

    def __init__(self, description: str | None = None, *, value: Any = _utils.UNSET) -> None:
        if _requires_arguments(value):
            raise exceptions.UserError(
                'A callable `Choice` value is called with no arguments when the model picks it, '
                f'but {value!r} requires some. Bind them with `functools.partial` or a closure.'
            )
        self.description = description
        self.value = value


def _requires_arguments(value: Any) -> bool:
    """Whether `value` is a callable that would fail when called with no arguments."""
    if not callable(value):
        return False
    try:
        parameters = inspect.signature(value).parameters.values()
    except (TypeError, ValueError):
        # Some C callables have no introspectable signature; assume the best and let the call speak for itself.
        return False
    return any(
        parameter.default is parameter.empty
        and parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
        for parameter in parameters
    )


class _ChoicesActions:
    """Base class of the type [`Choices`][pydantic_ai.output.Choices] returns when a choice value is callable.

    Such a set is only meaningful as an agent's `output_type`, where `_output.py` validates the pick against
    `keys_type` and resolves and calls the value itself. Anywhere else there is nothing to call the action, so
    the core schema refuses to be built at all.
    """

    keys_type: ClassVar[type[Any]]
    """The same set of keys with no values attached, which is what validates the model's pick."""

    values: ClassVar[Mapping[str | int, Any]]
    """What each key stands for, resolved once the pick is final."""

    @staticmethod
    def of(output: Any) -> type[_ChoicesActions] | None:
        """`output` if it is a `Choices` set whose values include callables, else `None`."""
        if isinstance(output, type) and issubclass(output, _ChoicesActions):
            return output
        return None


@overload
def Choices(
    choices: Sequence[str] | Mapping[str, str], *, name: str | None = None, description: str | None = None
) -> type[str]: ...


@overload
def Choices(
    choices: Sequence[int] | Mapping[int, str], *, name: str | None = None, description: str | None = None
) -> type[int]: ...


@overload
def Choices(
    choices: Mapping[str, Choice[T_co]] | Mapping[int, Choice[T_co]],
    *,
    name: str | None = None,
    description: str | None = None,
) -> type[T_co]: ...


@overload
def Choices(
    choices: Mapping[str, str | Choice[T_co]], *, name: str | None = None, description: str | None = None
) -> type[str | T_co]: ...


@overload
def Choices(
    choices: Mapping[int, str | Choice[T_co]], *, name: str | None = None, description: str | None = None
) -> type[int | T_co]: ...


def Choices(
    choices: Sequence[str] | Sequence[int] | Mapping[str, str | Choice[Any]] | Mapping[int, str | Choice[Any]],
    *,
    name: str | None = None,
    description: str | None = None,
) -> type[Any]:
    """Returns a type the model can only fill with one of `choices`, each described where it is built.

    Use it when the set is only known once the run is under way -- the actions available on the screen in front
    of an agent, the records a search returned. For a set you know when you write the code, use a `Literal` or
    an `Enum` (with [`UseEnumMemberDocstrings`][pydantic_ai.UseEnumMemberDocstrings] to describe its
    members), which give you exhaustiveness checking that a run-time set cannot.

    Like [`StructuredDict`][pydantic_ai.output.StructuredDict] it returns a type, so it works as an
    `output_type`, as a field of a Pydantic model, and as a tool parameter.

    The keys are strings, or whole numbers, and the value is the picked key with its own type:
    `Choices({200: 'It worked.', 404: 'There is nothing there.'})` gives an `int`.

    Args:
        choices: The choices, as a sequence of keys, a mapping from key to its description, or a mapping from
            key to a [`Choice`][pydantic_ai.output.Choice] carrying both a description and what the key stands
            for. The keys are all strings or all whole numbers.
        name: Name of the output tool or structured output. Defaults to `'Choices'`.
        description: What the model is being asked to pick, e.g. `'Which action to take next.'`.

    Example:
    ```python {title="choices.py"}
    from pydantic_ai import Agent, Choices

    Intent = Choices(
        {
            'refund': 'The customer wants their money back.',
            'replace': 'The customer wants a working unit instead.',
            'escalate': 'Nobody on this tier can resolve it.',
        },
        name='customer_intent',
        description='What the customer is asking for.',
    )

    agent = Agent('openai:gpt-5.2', output_type=Intent)
    result = agent.run_sync('The blender arrived smashed. Just send me another one.')
    print(result.output)
    #> replace
    ```
    """
    return _build_choices(_resolve_choices(choices), name=name or 'Choices', description=description, ordered=False)


def Rubric(
    levels: Sequence[str] | Mapping[int, str], *, name: str | None = None, description: str | None = None
) -> type[int]:
    """Returns a type the model can only fill with one of the levels of a rubric, each described where it is built.

    A rubric is ordered levels on one scale, where each level says what a text at that point looks like: how
    urgent a ticket is, how polite a reply. It is how a [decision model](../models/decision.md) knows that a
    whole-number field is *scored* along the scale, rather than picked from like the options of
    [`Choices()`][pydantic_ai.output.Choices], which have no order. Any other model reads the descriptions
    as it would those of any other described whole numbers.

    Use it when the levels are only known once the run is under way. For levels you know when you write the
    code, mix [`UseAsRubric`][pydantic_ai.UseAsRubric] into an `IntEnum`.

    Like [`Choices()`][pydantic_ai.output.Choices] it returns a type, so it works as an `output_type`, and as a
    field of a Pydantic model or a tool parameter through `Annotated[int, MyRubric]`. As `Annotated[float, MyRubric]`
    a decision model fills the field with the position it scored, such as `1.04`, rather than the nearest level.

    Args:
        levels: The levels, as a sequence of descriptions, where each level's number is its position from 0, or
            a mapping from level number to description, for a scale that does not start at 0 (a 1 to 5 scale
            keeps its numbers). The numbers are whole numbers with no gaps, and there are at least two.
        name: Name of the output tool or structured output. Defaults to `'Rubric'`.
        description: What the model is being asked to rate, e.g. `'How urgent the ticket is.'`.

    Example:
    ```python {title="rubric.py"}
    from pydantic_ai import Agent, Rubric

    Urgency = Rubric(
        {
            1: 'It can wait a few days.',
            2: 'It should be handled today.',
            3: 'Money is at risk until someone acts.',
        },
        name='urgency',
        description='How urgent the ticket is.',
    )

    agent = Agent('openai:gpt-5.6', output_type=Urgency)
    result = agent.run_sync('Our payment run fails in an hour and finance is waiting on a fix.')
    print(result.output)
    #> 3
    ```
    """
    if isinstance(levels, str):
        raise exceptions.UserError('`Rubric` takes a sequence or mapping of level descriptions, not a single string.')
    described = dict(levels.items()) if isinstance(levels, Mapping) else dict(enumerate(levels))
    if not all(isinstance(number, int) and not isinstance(number, bool) for number in described):
        raise exceptions.UserError(f'`Rubric` levels are numbered with whole numbers, but got {list(described)!r}.')
    numbers = sorted(described)
    require_rubric_scale(numbers, '`Rubric`', pick_one='`Choices`')
    if undescribed := [number for number in numbers if not described[number].strip()]:
        raise exceptions.UserError(f'`Rubric` levels each need a description, but {undescribed!r} lack one.')
    return _build_choices(
        {number: Choice(described[number]) for number in numbers},
        name=name or 'Rubric',
        description=description,
        ordered=True,
    )


_RUBRIC_POSITION = 'pydantic_ai_rubric_position'
"""Marks the core schema of a rubric typed `float`, so its JSON schema lists the levels beside the span between them."""


def _within_rubric(position: float, *, lowest: int, highest: int) -> float:
    """*position* if it lies on the rubric's scale, from its lowest level to its highest."""
    if not lowest <= position <= highest:
        raise PydanticCustomError(
            'rubric_position',
            'Input should be between {lowest} and {highest}, the lowest and highest levels of the rubric',
            {'lowest': lowest, 'highest': highest},
        )
    return position


def _build_choices(
    resolved: dict[str | int, Choice[Any]], *, name: str, description: str | None, ordered: bool
) -> type[Any]:
    """The type `Choices` and `Rubric` return, where `ordered` makes the whole-number keys a scale."""
    choice_values: dict[str | int, Any] = {
        key: choice.value if _utils.is_set(choice.value) else key for key, choice in resolved.items()
    }
    # The values are only worth resolving when at least one of them isn't the key itself.
    resolves_values = any(value is not key for key, value in choice_values.items())
    has_actions = any(callable(value) for value in choice_values.values())
    json_schema = _choices_json_schema(resolved, description, ordered=ordered)

    class _Choices:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, source_type: Any, handler: GetCoreSchemaHandler
        ) -> core_schema.CoreSchema:
            if source_type is float:
                if not ordered:
                    raise exceptions.UserError(
                        '`Choices` are not on a scale, so they cannot be a `float`. Use `Rubric` for a position.'
                    )
                # `Annotated[float, MyRubric]` is the position along the scale, between the levels, so the
                # levels are only its bounds. They're checked after the field's own float schema, so what it
                # adds, like `StrictFloat` or a `Field` constraint, still applies: neither can widen the scale.
                # A rubric's keys are its whole-number levels, which `Rubric()` checked.
                levels = cast('list[int]', list(choice_values))
                return core_schema.no_info_after_validator_function(
                    partial(_within_rubric, lowest=min(levels), highest=max(levels)),
                    handler(source_type),
                    metadata={_RUBRIC_POSITION: True},
                )
            if ordered and source_type is not int and source_type is not _Choices:
                raise exceptions.UserError(
                    f'A `Rubric` can only be used as `int` or `float`, not {source_type!r}: '
                    'use `Annotated[int, MyRubric]` for a level or `Annotated[float, MyRubric]` for a position.'
                )
            schema = core_schema.literal_schema(list(choice_values))
            # An action's value is resolved and called once the pick is final, not here: a validator has
            # nowhere to await, and streaming re-validates a completed value on every later chunk.
            if resolves_values and not has_actions:
                schema = core_schema.no_info_after_validator_function(choice_values.__getitem__, schema)
            return schema

        @classmethod
        def __get_pydantic_json_schema__(
            cls, core_schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
        ) -> JsonSchemaValue:
            if core_schema.get('metadata', {}).get(_RUBRIC_POSITION):
                # The levels stay described, as the points a position is read against, and the range beside them
                # lets through every position between them: without it the `const`s would say only the levels
                # themselves are valid.
                span = {'type': 'number', 'minimum': json_schema['minimum'], 'maximum': json_schema['maximum']}
                return {**json_schema, 'type': 'number', 'anyOf': [*json_schema['anyOf'], span]}
            return dict(json_schema)

    _Choices.__name__ = _Choices.__qualname__ = name
    if not has_actions:
        return _Choices

    class _ChoicesWithActions(_ChoicesActions):
        keys_type = _Choices
        values = choice_values

        @classmethod
        def __get_pydantic_core_schema__(
            cls, source_type: Any, handler: GetCoreSchemaHandler
        ) -> core_schema.CoreSchema:
            raise exceptions.UserError(
                "A `Choices` set with a callable `Choice` value can only be used as an agent's `output_type`, "
                'as that is the only place Pydantic AI can call the action the model picked. '
                'To pick one as a tool parameter or a model field, give the choices plain values and call the '
                'action yourself.'
            )

    _ChoicesWithActions.__name__ = _ChoicesWithActions.__qualname__ = name
    return _ChoicesWithActions


def _resolve_choices(
    choices: Sequence[str] | Sequence[int] | Mapping[str, str | Choice[Any]] | Mapping[int, str | Choice[Any]],
) -> dict[str | int, Choice[Any]]:
    """Each of `choices` as a `Choice`, keyed by its key."""
    if isinstance(choices, str):
        raise exceptions.UserError('`Choices` takes a sequence or mapping of choices, not a single string.')

    # Checked before the keys go into a dict, where `True` would merge into an equal `1` and go unseen.
    keys: list[str | int] = list(choices)
    if not keys:
        raise exceptions.UserError('`Choices` requires at least one choice.')
    # `bool` is an `int` in Python, but `True` is not a whole number a model picks or scores.
    if not (
        all(isinstance(key, str) for key in keys)
        or all(isinstance(key, int) and not isinstance(key, bool) for key in keys)
    ):
        raise exceptions.UserError(f'`Choices` keys are all strings or all whole numbers, but got {keys!r}.')
    if isinstance(choices, Mapping):
        return {key: Choice(choice) if isinstance(choice, str) else choice for key, choice in choices.items()}
    return {key: Choice() for key in choices}


def _choices_json_schema(
    choices: dict[str | int, Choice[Any]], description: str | None, *, ordered: bool = False
) -> JsonSchemaValue:
    """The JSON schema of a string or whole number that is one of `choices`' keys, with what each key means.

    `ordered` is a rubric: the lowest and highest level are also the `minimum` and `maximum`, which says the
    levels lie on one scale. Plain JSON Schema carries that, where a custom keyword would be rejected by a
    provider's strict mode.
    """
    descriptions = {key: choice.description for key, choice in choices.items() if choice.description}
    json_type = 'string' if all(isinstance(key, str) for key in choices) else 'integer'
    if descriptions:
        # The same `anyOf`-of-`const`s shape `GenerateToolJsonSchema.enum_schema` emits for an enum whose
        # members carry docstrings, so that "pick one of these, and here is what each means" has one shape on
        # the wire however it was authored.
        options: list[JsonSchemaValue] = []
        for key in choices:
            option: JsonSchemaValue = {'const': key}
            if choice_description := descriptions.get(key):
                option['description'] = choice_description
            options.append(option)
        json_schema: JsonSchemaValue = {'type': json_type, 'anyOf': options}
    else:
        json_schema = {'type': json_type, 'enum': list(choices)}
    if ordered:
        json_schema['minimum'] = min(choices)
        json_schema['maximum'] = max(choices)
    if description:
        json_schema['description'] = description
    return json_schema


@dataclass(frozen=True, kw_only=True)
class BoolCriteria:
    """What a yes and what a no would each mean, for a `bool` field or parameter to carry in `Annotated`.

    A `bool` field's description says what is being asked; these two say what either answer amounts to,
    which is what a set of options gets from [`Choices()`][pydantic_ai.output.Choices] and an `Enum` gets
    from [`UseEnumMemberDocstrings`][pydantic_ai.UseEnumMemberDocstrings]. Both descriptions reach the model
    in the schema, as a description on each of the two constants a boolean can be.

    It is a marker rather than a type, so the field stays a plain `bool` to every type checker, and the
    value you get back is a plain `True` or `False`:

    ```python {title="bool_criteria.py"}
    from typing import Annotated

    from pydantic import BaseModel, Field

    from pydantic_ai import Agent, BoolCriteria


    class Settled(BaseModel):
        refunded: Annotated[
            bool,
            BoolCriteria(true='Money was returned to the customer.', false='No refund was issued.'),
        ] = Field(description='Was a refund issued?')


    agent = Agent('openai:gpt-5.2', output_type=Settled)
    result = agent.run_sync('We have sent the 40 pounds back to your card.')
    print(result.output.refunded)
    #> True
    ```

    On [TypeSafe's Jev](../models/typesafe.md), which asks a yes/no as its own primitive, the two land in
    that question's `criteria` as `true` and `false`, sent verbatim.
    """

    true: str
    """What it means for the answer to be `True`."""

    false: str
    """What it means for the answer to be `False`."""

    def __get_pydantic_json_schema__(
        self, core_schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        json_schema = handler(core_schema)
        # A `Literal` of `True` and/or `False` renders as a `boolean` too, but already pins its values in a
        # `const` or `enum` that the two meanings below would contradict or be shadowed by. The rendered schema
        # rather than the core schema is checked, so a `bool` wrapped in a validator is still accepted.
        if json_schema.get('type') != 'boolean' or 'const' in json_schema or 'enum' in json_schema:
            raise exceptions.UserError(
                '`BoolCriteria` says what each answer of a `bool` means, so it can only annotate a plain `bool`, '
                'not a `Literal` of `True` and/or `False` or any other type.'
            )
        # The same `anyOf`-of-`const`s shape `Choices()` and a described `Enum` produce, on the two constants a
        # boolean can be.
        return {
            **json_schema,
            'anyOf': [{'const': True, 'description': self.true}, {'const': False, 'description': self.false}],
        }


_OutputSpecItem = TypeAliasType(
    '_OutputSpecItem',
    OutputTypeOrFunction[T_co] | ToolOutput[T_co] | NativeOutput[T_co] | PromptedOutput[T_co] | TextOutput[T_co],
    type_params=(T_co,),
)


# `_NoneOutput` stays out of the recursive sequence: in there, mypy can't solve `T_co` when a generic `OutputSpec[T]`
# is passed on, so a list with a bare `None` has its own branch, one level deep.
OutputSpec = TypeAliasType(
    'OutputSpec',
    _OutputSpecItem[T_co] | Sequence['OutputSpec[T_co]'] | Sequence[_OutputSpecItem[T_co] | _NoneOutput[T_co]],
    type_params=(T_co,),
)
"""Specification of the agent's output data.

This can be a single type, a function, a sequence of types and/or functions (which can include `None` to allow no output), or an instance of one of the output mode marker classes:
- [`ToolOutput`][pydantic_ai.output.ToolOutput]
- [`NativeOutput`][pydantic_ai.output.NativeOutput]
- [`PromptedOutput`][pydantic_ai.output.PromptedOutput]
- [`TextOutput`][pydantic_ai.output.TextOutput]

You should not need to import or use this type directly.

See [output docs](../output.md) for more information.
"""

DEFAULT_OUTPUT_TOOL_NAME: Final = 'final_result'
"""The name of the output tool a [`ToolOutput`][pydantic_ai.output.ToolOutput] gets when it doesn't set `name`.

With several output types, each tool gets a suffix: `final_result_{type name}`. To tell an output tool's parts
apart in a message history, use [`is_output_tool_part`][pydantic_ai.output.is_output_tool_part] rather than this name.
"""


def is_output_tool_part(
    part: ModelRequestPart | ModelResponsePart,
) -> TypeGuard[ToolCallPart | ToolReturnPart | RetryPromptPart]:  # pyright: ignore[reportDeprecated]
    """Whether `part` is the call to an output tool, or the result answering one, rather than a function tool's.

    Output tool parts carry `tool_kind='output'`, whatever the tool is named. Parts recorded before Pydantic AI
    marked them have no `tool_kind`, so those are recognized by the default output tool name,
    [`DEFAULT_OUTPUT_TOOL_NAME`][pydantic_ai.output.DEFAULT_OUTPUT_TOOL_NAME], instead: an unmarked part of an
    output tool with a custom name or a suffixed default name isn't recognized, and a function tool you named
    `final_result` yourself is taken for an output tool.

    A part it returns `True` for is narrowed to a tool call or return part, so its `tool_name` and `tool_call_id`
    can be read without another `isinstance` check.

    See [Output tool parts in message history](../output.md#output-tool-parts-in-message-history).
    """
    # TODO(v3): drop `RetryPromptPart` along with it
    if not isinstance(part, ToolCallPart | ToolReturnPart | RetryPromptPart):  # pyright: ignore[reportDeprecated]
        return False
    tool_kind = None if isinstance(part, RetryPromptPart) else part.tool_kind  # pyright: ignore[reportDeprecated]
    if tool_kind is not None:
        return tool_kind == _OUTPUT_TOOL_PART_KIND
    return part.tool_name == DEFAULT_OUTPUT_TOOL_NAME


_REMOVED_IN_V2 = {
    'DeferredToolCalls': 'use `pydantic_ai.tools.DeferredToolRequests`, whose `calls` replaces `tool_calls`.',
}

# Kept from type checkers, which would otherwise accept any name on this module.
if not TYPE_CHECKING:  # pragma: no branch
    __getattr__ = removed_names_getattr(__name__, _REMOVED_IN_V2)

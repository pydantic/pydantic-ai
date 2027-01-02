from __future__ import annotations as _annotations

import functools
import itertools
import math
import string
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Generator, Iterable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import InitVar, dataclass, field
from datetime import date, datetime
from fractions import Fraction
from typing import Any, ClassVar, Literal, TypeVar, assert_never, cast
from uuid import UUID

import pydantic_core

from .. import _utils
from .._json_schema import resolve_json_pointer
from .._run_context import RunContext
from ..exceptions import UserError
from ..messages import (
    CompactionPart,
    FilePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    ModelResponseStreamEvent,
    NativeToolCallPart,
    NativeToolReturnPart,
    SpeechPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
)
from ..native_tools import SUPPORTED_NATIVE_TOOLS, AbstractNativeTool
from ..native_tools._tool_search import ToolSearchTool
from ..profiles import ModelProfileSpec
from ..settings import ModelSettings
from ..tools import ObjectJsonSchema, ToolDefinition
from ..usage import RequestUsage
from . import ModelRequestParameters, StreamedResponse
from ._in_memory_batch import InMemoryBatchModel
from .function import _estimate_response_part_tokens, _estimate_string_tokens, _estimate_usage  # pyright: ignore[reportPrivateUsage]


@dataclass
class _WrappedTextOutput:
    """A private wrapper class to tag an output that came from the custom_output_text field."""

    value: str | None


@dataclass(init=False)
class _WrappedToolOutput:
    """A wrapper class to tag an output that came from the custom_output_args field."""

    value: dict[str, Any] | None

    def __init__(self, value: Any | None):
        self.value = pydantic_core.to_jsonable_python(value)


@dataclass(init=False)
class TestModel(InMemoryBatchModel):
    """A model specifically for testing purposes.

    This will (by default) call all tools in the agent, then return a tool response if possible,
    otherwise a plain response.

    How useful this model is will vary significantly.

    Apart from `__init__` derived by the `dataclass` decorator, all methods are private or match those
    of the base class.
    """

    # A test double has no wire, so its "renderer" is whatever the test simulates: declaring every
    # mode makes the `profile=` handed to it the whole simulation (no claim still means no channel),
    # instead of requiring a subclass to restate what the profile already says.
    supported_tool_deferral_modes = frozenset({'standalone', 'with_tool_search'})
    supported_tool_addition_modes = frozenset({'by_reference', 'with_definitions'})
    # Nor is there a model to tell what the `<system>` tag means, and the announcement would show up in every
    # history a test inspects.
    _announces_lookalike_notes = False

    # NOTE: Avoid test discovery by pytest.
    __test__ = False

    call_tools: list[str] | Literal['all'] = 'all'
    """List of tools to call. If `'all'`, all tools will be called."""
    custom_output_text: str | None = None
    """If set, this text is returned as the final output."""
    custom_output_args: Any | None = None
    """If set, these args will be passed to the output tool."""
    seed: int = 0
    """Seed for generating random data."""
    last_model_request_parameters: ModelRequestParameters | None = field(default=None, init=False)
    """The last ModelRequestParameters passed to the model in a request.

    The ModelRequestParameters contains information about the function and output tools available during request handling.

    This is set when a request is made, so will reflect the function tools from the last step of the last run.
    """
    _model_name: str = field(default='test', repr=False)
    _system: str = field(default='test', repr=False)

    def __init__(
        self,
        *,
        call_tools: list[str] | Literal['all'] = 'all',
        custom_output_text: str | None = None,
        custom_output_args: Any | None = None,
        seed: int = 0,
        model_name: str = 'test',
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ):
        """Initialize TestModel with optional settings and profile."""
        self.call_tools = call_tools
        self.custom_output_text = custom_output_text
        self.custom_output_args = custom_output_args
        self.seed = seed
        self.last_model_request_parameters = None
        self._model_name = model_name
        self._system = 'test'
        super().__init__(settings=settings, profile=profile)

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )
        self.last_model_request_parameters = model_request_parameters
        model_response = self._request(messages, model_settings, model_request_parameters)
        model_response.usage = _estimate_usage(
            [*messages, model_response],
            allow_tool_availability_deltas=self.tool_addition_mode is not None,
        )
        model_response.provider_name = self._system
        return model_response

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        model_settings, model_request_parameters = self.prepare_request(
            model_settings,
            model_request_parameters,
        )
        self.last_model_request_parameters = model_request_parameters

        model_response = self._request(messages, model_settings, model_request_parameters)
        yield TestStreamedResponse(
            model_request_parameters=model_request_parameters,
            _model_name=self._model_name,
            _structured_response=model_response,
            _messages=messages,
            _provider_name=self._system,
            _allow_tool_availability_deltas=self.tool_addition_mode is not None,
        )

    @property
    def provider(self) -> None:
        return None

    @property
    def model_name(self) -> str:
        """The model name."""
        return self._model_name

    @property
    def system(self) -> str:
        """The model provider."""
        return self._system

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """TestModel accepts native tools for testing flexibility.

        They're recorded on `last_model_request_parameters` but never called, so responses
        contain no native tool calls or results.

        `ToolSearchTool` is excluded because TestModel can't emulate provider-native
        tool search. Auto-injected `ToolSearch` capabilities work transparently thanks
        to the local `search_tools` fallback.
        """
        return SUPPORTED_NATIVE_TOOLS - {ToolSearchTool}

    def gen_tool_args(self, tool_def: ToolDefinition) -> Any:
        return _JsonSchemaTestData(tool_def.parameters_json_schema, self.seed).generate()

    def _get_tool_calls(self, model_request_parameters: ModelRequestParameters) -> list[tuple[str, ToolDefinition]]:
        # `declared_function_tools` alone would exclude `'via_history'` tools — revealed deferred
        # tools on a `tool_addition_mode='with_definitions'` profile, whose definitions travel via
        # history rather than the `tools` collection. They are callable, so the simulation must
        # include them; only `'withheld'` tools are invisible to the model.
        callable_function_tools = [
            tool
            for tool in model_request_parameters.function_tools
            if model_request_parameters.visibility_of(tool.name) != 'withheld'
        ]
        if self.call_tools == 'all':
            return [(r.name, r) for r in callable_function_tools]
        function_tools_lookup = {t.name: t for t in callable_function_tools}
        all_function_tools_lookup = {t.name: t for t in model_request_parameters.function_tools}
        tools_to_call: list[ToolDefinition] = []
        for name in self.call_tools:
            if tool_def := function_tools_lookup.get(name):
                tools_to_call.append(tool_def)
            elif tool_def := all_function_tools_lookup.get(name):
                raise UserError(
                    f'Tool {name!r} has visibility '
                    f'{model_request_parameters.visibility_of(name)!r}; it must be revealed '
                    'or configured without deferred loading before `TestModel` can call it.'
                )
            else:
                raise UserError(f'TestModel was configured to call unknown tool {name!r}.')
        return [(r.name, r) for r in tools_to_call]

    def _get_output(self, model_request_parameters: ModelRequestParameters) -> _WrappedTextOutput | _WrappedToolOutput:
        if self.custom_output_text is not None:
            # A text-accepting union (e.g. `[str, Out]`) reaches the model as `output_mode='tool'` with
            # `allow_text_output=True`, so the mode alone doesn't tell whether a plain response is allowed.
            assert model_request_parameters.output_mode != 'tool' or model_request_parameters.allow_text_output, (
                'Plain response not allowed, but `custom_output_text` is set.'
            )
            assert self.custom_output_args is None, 'Cannot set both `custom_output_text` and `custom_output_args`.'
            return _WrappedTextOutput(self.custom_output_text)
        elif self.custom_output_args is not None:
            assert model_request_parameters.output_tools is not None, (
                'No output tools provided, but `custom_output_args` is set.'
            )
            output_tool = model_request_parameters.output_tools[0]

            if k := output_tool.outer_typed_dict_key:
                return _WrappedToolOutput({k: self.custom_output_args})
            else:
                return _WrappedToolOutput(self.custom_output_args)
        elif model_request_parameters.allow_text_output:
            return _WrappedTextOutput(None)
        elif model_request_parameters.output_tools:
            return _WrappedToolOutput(None)
        else:
            return _WrappedTextOutput(None)

    def _request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        tool_calls = self._get_tool_calls(model_request_parameters)
        output_wrapper = self._get_output(model_request_parameters)
        output_tools = model_request_parameters.output_tools

        # if there are tools, the first thing we want to do is call all of them
        if tool_calls and not any(isinstance(m, ModelResponse) for m in messages):
            return self._tool_calls_response(tool_calls)

        if messages:  # pragma: no branch
            last_message = messages[-1]
            assert isinstance(last_message, ModelRequest), 'Expected last message to be a `ModelRequest`.'

            # check if there are any retries, if so retry them. `prepare_messages` has already
            # translated every retry, so a tool-bound one is a `'retried'` tool return and a
            # tool-less one is the system-voice part it renders as.
            new_retry_names = {
                p.tool_name for p in last_message.parts if isinstance(p, ToolReturnPart) and p.outcome == 'retried'
            }
            if new_retry_names:
                return self._retry_response(new_retry_names, tool_calls, output_wrapper, output_tools)

        if isinstance(output_wrapper, _WrappedTextOutput):
            return self._text_response(messages, output_wrapper.value)
        else:
            assert output_tools, 'No output tools provided'
            return self._output_tool_response(output_tools, output_wrapper.value)

    def _tool_calls_response(self, tool_calls: list[tuple[str, ToolDefinition]]) -> ModelResponse:
        # Multiple calls to the same tool would otherwise share the documented
        # `pyd_ai_tool_call_id__{name}` id, which tool execution rejects as ambiguous, so
        # uniquify only on collision, including with a tool whose own name ends in `__<n>`.
        emitted_ids: set[str] = set()
        parts: list[ToolCallPart] = []
        for name, args in tool_calls:
            base_id = f'pyd_ai_tool_call_id__{name}'
            tool_call_id = next(
                candidate
                for candidate in itertools.chain([base_id], (f'{base_id}__{n}' for n in itertools.count(2)))
                if candidate not in emitted_ids
            )
            emitted_ids.add(tool_call_id)
            parts.append(ToolCallPart(name, self.gen_tool_args(args), tool_call_id=tool_call_id))
        return ModelResponse(parts=parts, model_name=self._model_name)

    def _retry_response(
        self,
        retry_names: set[str],
        tool_calls: list[tuple[str, ToolDefinition]],
        output_wrapper: _WrappedTextOutput | _WrappedToolOutput,
        output_tools: list[ToolDefinition],
    ) -> ModelResponse:
        # Handle retries for both function tools and output tools
        # Check function tools first
        retry_parts: list[ModelResponsePart] = [
            ToolCallPart(name, self.gen_tool_args(args)) for name, args in tool_calls if name in retry_names
        ]
        # Check output tools
        if output_tools:
            retry_parts.extend(
                [
                    ToolCallPart(
                        tool.name,
                        output_wrapper.value
                        if isinstance(output_wrapper, _WrappedToolOutput) and output_wrapper.value is not None
                        else self.gen_tool_args(tool),
                        tool_call_id=f'pyd_ai_tool_call_id__{tool.name}',
                    )
                    for tool in output_tools
                    if tool.name in retry_names
                ]
            )
        return ModelResponse(parts=retry_parts, model_name=self._model_name)

    def _text_response(self, messages: list[ModelMessage], response_text: str | None) -> ModelResponse:
        if response_text is not None:
            return ModelResponse(parts=[TextPart(response_text)], model_name=self._model_name)
        # build up details of tool responses
        output: dict[str, Any] = {}
        for message in messages:
            if isinstance(message, ModelRequest):
                for part in message.parts:
                    if isinstance(part, ToolReturnPart):
                        output[part.tool_name] = part.content
        if output:
            return ModelResponse(
                parts=[TextPart(pydantic_core.to_json(output).decode())],
                model_name=self._model_name,
            )
        else:
            return ModelResponse(
                parts=[TextPart('success (no tool calls)')],
                model_name=self._model_name,
            )

    def _output_tool_response(
        self, output_tools: list[ToolDefinition], custom_output_args: dict[str, Any] | None
    ) -> ModelResponse:
        output_tool = output_tools[self.seed % len(output_tools)]
        if custom_output_args is not None:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        output_tool.name,
                        custom_output_args,
                        tool_call_id=f'pyd_ai_tool_call_id__{output_tool.name}',
                    )
                ],
                model_name=self._model_name,
            )
        else:
            response_args = self.gen_tool_args(output_tool)
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        output_tool.name,
                        response_args,
                        tool_call_id=f'pyd_ai_tool_call_id__{output_tool.name}',
                    )
                ],
                model_name=self._model_name,
            )


class _StreamCancelled(Exception):
    pass


@dataclass
class TestStreamedResponse(StreamedResponse):
    """A structured response that streams test data."""

    _model_name: str
    _structured_response: ModelResponse
    _messages: InitVar[Iterable[ModelMessage]]
    _provider_name: str
    _provider_url: str | None = None
    _allow_tool_availability_deltas: bool = False
    _timestamp: datetime = field(default_factory=_utils.now_utc, init=False)

    def __post_init__(self, _messages: Iterable[ModelMessage]):
        self._usage = _estimate_usage(_messages, allow_tool_availability_deltas=self._allow_tool_availability_deltas)

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        for i, part in enumerate(self._structured_response.parts):
            for event in self._map_part(i, part):
                yield event

    def _map_part(self, index: int, part: ModelResponsePart) -> Iterator[ModelResponseStreamEvent]:
        match part:
            case TextPart():
                yield from self._map_text_part(index, part)
            case ToolCallPart():
                self._usage += RequestUsage(output_tokens=_estimate_response_part_tokens(part))
                # `ToolCallPart` subclasses (e.g. `ToolSearchCallPart`) narrow `args` to a
                # `TypedDict`, which is structurally a `dict[str, Any]` but pyright keeps
                # the narrower union here.
                yield self._parts_manager.handle_tool_call_part(
                    vendor_part_id=index,
                    tool_name=part.tool_name,
                    args=cast('str | dict[str, Any] | None', part.args),
                    tool_call_id=part.tool_call_id,
                )
            case NativeToolCallPart() | NativeToolReturnPart():  # pragma: no cover
                # NOTE: These parts are not generated by TestModel, but we need to handle them for type checking
                assert False, f'Unexpected part type in TestModel: {type(part).__name__}'
            case ThinkingPart():  # pragma: no cover
                # NOTE: There's no way to reach this part of the code, since we don't generate ThinkingPart on TestModel.
                assert False, "This should be unreachable — we don't generate ThinkingPart on TestModel."
            case FilePart():  # pragma: no cover
                # NOTE: There's no way to reach this part of the code, since we don't generate FilePart on TestModel.
                assert False, "This should be unreachable — we don't generate FilePart on TestModel."
            case CompactionPart():  # pragma: no cover
                # NOTE: There's no way to reach this part of the code, since we don't generate CompactionPart on TestModel.
                assert False, "This should be unreachable — we don't generate CompactionPart on TestModel."
            case SpeechPart():  # pragma: no cover
                # NOTE: There's no way to reach this part of the code, since `SpeechPart`s are converted in `Model.prepare_messages`.
                assert False, 'This should be unreachable — `SpeechPart`s are converted in `Model.prepare_messages`.'
            case _:
                assert_never(part)

    def _map_text_part(self, index: int, part: TextPart) -> Iterator[ModelResponseStreamEvent]:
        text = part.content
        *words, last_word = text.split(' ')
        words = [f'{word} ' for word in words]
        words.append(last_word)
        if len(words) == 1 and len(text) > 2:
            mid = len(text) // 2
            words = [text[:mid], text[mid:]]
        yield from self._parts_manager.handle_text_delta(vendor_part_id=index, content='')
        # The token estimate isn't additive (`'a, '` and `'b'` count 2 and 1, `'a, b'` counts 2), so each fragment
        # adds the change in the estimate of the text streamed so far, ending on the estimate `TestModel.request`
        # gives. That change depends only on the last non-whitespace character streamed and whether whitespace
        # follows it, so `tail` carries just those and the estimate stays linear in the text's length.
        tail = ''
        for word in words:
            # Simulate the transport error that real providers raise
            # when the HTTP connection is closed mid-stream by cancel().
            if self._cancelled:
                raise _StreamCancelled()
            extended = tail + word
            self._usage += RequestUsage(output_tokens=_estimate_string_tokens(extended) - _estimate_string_tokens(tail))
            stripped = extended.rstrip()
            tail = stripped[-1:] + extended[len(stripped) :][:1]
            yield from self._parts_manager.handle_text_delta(vendor_part_id=index, content=word)

    @property
    def model_name(self) -> str:
        """Get the model name of the response."""
        return self._model_name

    @property
    def provider_name(self) -> str:
        """Get the provider name."""
        return self._provider_name

    @property
    def provider_url(self) -> str | None:
        """Get the provider base URL."""
        return self._provider_url

    async def close_stream(self) -> None:
        # TestModel has no underlying connection to close.
        pass

    def get_stream_cancel_errors(self) -> tuple[type[BaseException], ...]:
        return (_StreamCancelled,)

    @property
    def timestamp(self) -> datetime:
        """Get the timestamp of the response."""
        return self._timestamp


_chars = string.ascii_letters + string.digits + string.punctuation
_SEED_DATE = date(2024, 1, 1).toordinal()


def _seed_date(seed: int) -> str:
    """The date `seed` days after 2024-01-01, wrapping around the range a `date` holds instead of overflowing it."""
    return date.fromordinal((_SEED_DATE + seed - 1) % date.max.toordinal() + 1).isoformat()


_BoundT = TypeVar('_BoundT', int, float)
_RECURSIVE_REF = object()
_MAX_GENERATION_STEPS = 10_000
"""Cap on `anyOf`/`oneOf` retry attempts per generation attempt, so a pathological recursive schema fails promptly instead of searching exponentially. First-choice evaluations and linear generation are not counted, so finite schemas with many unions are not capped. It also caps the `minLength` a dict key is built for, and the replacement keys tried."""


_MAX_KEY_SUBSCHEMAS = 100
"""Cap on the subschemas visited, and the combinations built, to expand a `propertyNames` schema.

It bounds the expansion, and with it the recursion of `_key_allowed`, which runs only on a schema that expanded in full:
a cyclic `$ref` never does. Kept small because every combination is as long as the schema has groups."""
_KeyAlternatives = list[list[dict[str, Any]]]


class _StepBudgetExceeded(Exception):
    """Generation used more steps than the budget allows."""


class _JsonSchemaTestData:
    """Generate data that matches a JSON schema.

    This tries to generate the minimal viable data for the schema.
    """

    _NUMBER_BOUNDS: ClassVar[tuple[tuple[str, Callable[[float, float], bool]], ...]] = (
        ('minimum', lambda value, bound: value >= bound),
        ('maximum', lambda value, bound: value <= bound),
        ('exclusiveMinimum', lambda value, bound: value > bound),
        ('exclusiveMaximum', lambda value, bound: value < bound),
    )
    """Each JSON Schema numeric bound, and whether a value is within it."""
    _TIGHTER_BOUND: ClassVar[dict[str, Callable[[float, float], float]]] = {
        'minimum': max,
        'exclusiveMinimum': max,
        'minLength': max,
        'minItems': max,
        'minProperties': max,
        'maximum': min,
        'exclusiveMaximum': min,
        'maxLength': min,
        'maxItems': min,
        'maxProperties': min,
    }
    """Each JSON Schema bound, and how two `allOf` members' values for it combine into the tighter one."""
    _FORMATS: ClassVar[dict[str, Callable[[int], str]]] = {
        'date': _seed_date,
        'date-time': lambda seed: f'{_seed_date(seed)}T00:00:00Z',
        'time': lambda seed: f'00:00:{seed % 60:02}Z',
        'duration': lambda seed: f'PT{abs(seed)}S',
        'email': lambda seed: f'user{seed}@example.com',
        'uri': lambda seed: f'https://example.com/{seed}',
        'uuid': lambda seed: str(UUID(int=seed % (1 << 128))),
        'ipv4': lambda seed: f'192.0.2.{seed % 256}',
        'ipv6': lambda seed: f'2001:db8::{seed % 65536:x}',
    }
    """A value for each string `format` the generator knows, by seed; any other `format` gets an ordinary string."""
    _UNDECLARED_REQUIRED_KEY_KEYWORDS: ClassVar[frozenset[str]] = frozenset(
        {
            'type',
            'properties',
            'required',
            'additionalProperties',
            'title',
            'description',
            '$defs',
            '$schema',
            '$comment',
            'examples',
            'default',
            'deprecated',
            'readOnly',
            'writeOnly',
        }
    )
    """The keywords an object schema may have for `TestModel` to generate `required` keys `properties` doesn't declare.

    Any other keyword can rule such a key out, or change what a `$ref` points at."""

    def __init__(self, schema: ObjectJsonSchema, seed: int = 0):
        self.schema = schema
        self.defs = schema.get('$defs', {})
        self.seed = seed
        self._active_refs: set[str] = set()
        self._refs_as_written = False
        self._steps = 0
        self._choices = 0

    def generate(self) -> dict[str, Any]:
        """Generate data for the JSON schema."""

        def attempt() -> Any:
            self._steps = 0
            self._choices = 0
            try:
                return self._gen_any(self.schema)
            except _StepBudgetExceeded as exc:
                raise UserError(
                    f'TestModel cannot generate data for this schema within {_MAX_GENERATION_STEPS} steps; '
                    'the schema is likely recursive in a way that makes generation search without progress.'
                ) from exc

        seed = self.seed
        try:
            generated: Any = attempt()
        except UserError:
            raise
        except Exception:
            generated = _RECURSIVE_REF
        if generated is _RECURSIVE_REF:
            # A `$ref` that resolves only with its `%XX` escapes decoded can lead into a cycle, to a `$ref` that
            # points at nothing, or to a definition that cannot generate, none of which the schema read as written
            # reaches. The ways a definition can fail to generate are open-ended, so any failure falls back to that
            # reading, whose result or error is final. The seed moves while generating, so restore it first. A
            # recursive sentinel from the decoded reading falls back the same way an exception does.
            self.seed = seed
            self._refs_as_written = True
            generated = attempt()
        if generated is _RECURSIVE_REF:
            raise UserError(
                'TestModel cannot generate data for this schema: every branch recurses into a schema that is '
                'already being generated, so it has no finite instance TestModel can produce.'
            )
        return generated

    def _spend_step(self) -> None:
        """Count one `anyOf`/`oneOf` retry (a member tried after the seeded first choice) against the budget."""
        self._steps += 1
        if self._steps > _MAX_GENERATION_STEPS:
            raise _StepBudgetExceeded

    def _gen_any(self, schema: dict[str, Any] | bool) -> Any:  # noqa: C901
        """Generate data for any JSON Schema."""
        if isinstance(schema, bool):
            # a boolean schema has no structure to generate from
            return self._char()
        elif 'const' in schema:
            return schema['const']
        elif enum := schema.get('enum'):
            return enum[self.seed % len(enum)]
        elif examples := schema.get('examples'):
            return examples[self.seed % len(examples)]
        elif _utils.is_list(all_of := schema.get('allOf')) and all_of:
            return self._all_of_gen(schema, all_of)
        elif ref := schema.get('$ref'):
            return self._ref_gen(ref)
        elif schema.get('anyOf'):
            return self._any_of_gen(schema)
        elif schema.get('oneOf') and 'type' not in schema:
            # a `oneOf` beside a `type` narrows that type, so the `type` drives generation
            return self._one_of_gen(schema)

        match schema.get('type'):
            case None:
                # if there's no type or ref, we can't generate anything but a string, which still has to fit the length
                # bounds, as `Any = Field(max_length=1)` produces
                # a `minLength` of 0 is left out, as it would generate an empty string
                lengths = {'maxLength': schema.get('maxLength'), 'minLength': schema.get('minLength') or None}
                return self._str_gen(lengths)
            case [_, *_] as types:
                # a JSON Schema type list: the seed picks one member, as an `anyOf` does
                return self._gen_any({**schema, 'type': types[self.seed % len(types)]})
            case 'object':
                return self._object_gen(schema)
            case 'string':
                return self._str_gen(schema)
            case 'integer':
                return self._int_gen(schema)
            case 'number':
                return self._multiple_of(self._number_gen(schema), schema)
            case 'boolean':
                return self._bool_gen()
            case 'array':
                return self._array_gen(schema)
            case 'null':
                return None
            case type_:
                raise NotImplementedError(f'Unknown type: {type_}, please submit a PR to extend JsonSchemaTestData!')

    @contextmanager
    def _choice(self, is_choice: bool) -> Generator[None]:
        """Count a choice between alternatives around the generation of the one picked.

        Inside a choice, `required` doesn't bind every valid instance, so no undeclared required key is generated.
        """
        self._choices += is_choice
        try:
            yield
        finally:
            self._choices -= is_choice

    @staticmethod
    def _is_scalar_only(schema: object) -> bool:
        """Whether no object or array satisfies `schema`, as far as its `const`, `enum` and `type` tell."""
        if not _utils.is_str_dict(schema):
            return schema is False
        if 'const' in schema:
            return not isinstance(schema['const'], dict | list)
        if _utils.is_list(enum := schema.get('enum')) and enum:
            return not any(isinstance(value, dict | list) for value in enum)
        types = schema.get('type')
        names = types if _utils.is_list(types) else [types]
        return bool(names) and all(name in ('null', 'string', 'integer', 'number', 'boolean') for name in names)

    def _has_container_rival(self, members: list[Any], index: int) -> bool:
        """Whether a union member other than the one at `index` could describe an object or array."""
        return not all(self._is_scalar_only(member) for i, member in enumerate(members) if i != index)

    def _resolve_ref(self, ref: str) -> dict[str, Any] | bool:
        """Look up a JSON Schema `$ref` in the schema's `$defs`, or as a local JSON pointer like `#/properties/from`."""
        name = ref.removeprefix('#/$defs/')
        if name not in self.defs:
            target = resolve_json_pointer(self.schema, ref, as_written=self._refs_as_written)
            if target is not None:
                return target
        return self.defs[name]

    def _ref_gen(self, ref: str, required: Sequence[Any] = ()) -> Any:
        """Generate a referenced schema, stopping when it re-enters the active generation path.

        Extra `required` keys (from a surrounding `oneOf`) are merged into the resolved target.
        """
        if ref in self._active_refs:
            return _RECURSIVE_REF
        self._active_refs.add(ref)
        try:
            resolved = self._resolve_ref(ref)
            if required and not isinstance(resolved, bool):
                resolved = {**resolved, 'required': [*resolved.get('required', []), *required]}
            return self._gen_any(resolved)
        finally:
            self._active_refs.remove(ref)

    def _any_of_gen(self, schema: dict[str, Any]) -> Any:
        """Generate the seeded `anyOf` member, trying other members if it is recursive."""
        # pydantic puts the length bounds of a `str | int` field beside the `anyOf`, not in its string member
        lengths = {key: schema[key] for key in ('minLength', 'maxLength') if key in schema}
        any_of = [{**lengths, **m} if _utils.is_str_dict(m) else m for m in schema['anyOf']]
        selected = self.seed % len(any_of)
        for offset in range(len(any_of)):
            if offset > 0:
                self._spend_step()
            index = (selected + offset) % len(any_of)
            with self._choice(self._has_container_rival(any_of, index)):
                generated = self._gen_any(any_of[index])
            if generated is not _RECURSIVE_REF:
                return generated
        return _RECURSIVE_REF

    def _all_of_gen(self, schema: dict[str, Any], all_of: list[object]) -> Any:
        """Generate the merge of `schema` and its `allOf` members."""
        merged, is_choice = self._merge_all_of(schema, all_of)
        with self._choice(is_choice):
            return self._gen_any(merged)

    def _merge_all_of(self, schema: dict[str, Any], all_of: list[object]) -> tuple[dict[str, Any], bool]:
        """`schema` without `allOf`, with each member's keywords added.

        `properties` and `required` are combined, a property two of them declare gets both schemas as an `allOf`, and a
        bound takes the tighter value; any other keyword the schema or an earlier member has keeps its value.
        Also returns whether an `anyOf` member was picked over one that could describe an object or array.
        """
        merged = {key: value for key, value in schema.items() if key != 'allOf'}
        # A member's own `allOf`, `$ref` and the `anyOf` member the seed picks are merged as members too, and each `$ref`
        # once, so a cycle ends. Copied into `merged`, a `$ref` or `anyOf` would drive generation and drop its `type`.
        members, seen = list(all_of), set[str]()
        is_choice = False
        while members:
            if (member := self._all_of_member(members.pop(0), seen)) is None:
                continue
            if _utils.is_list(nested := member.get('allOf')):
                members.extend(nested)
            if (chained := member.get('$ref')) and isinstance(chained, str):
                members.append({'$ref': chained})
            if _utils.is_list(any_of := member.get('anyOf')) and any_of:
                index = self.seed % len(any_of)
                is_choice = is_choice or self._has_container_rival(any_of, index)
                members.append(any_of[index])
            self._merge_keywords(merged, member)
        return merged, is_choice

    @staticmethod
    def _merge_keywords(merged: dict[str, Any], member: dict[str, Any]) -> None:
        """Add an `allOf` member's keywords to `merged`, combining `properties`, `required` and bounds."""
        for key, value in member.items():
            existing = merged.get(key)
            if key == 'properties' and _utils.is_str_dict(value) and (existing is None or _utils.is_str_dict(existing)):
                existing = existing or {}
                both = {name: {'allOf': [existing[name], schema]} for name, schema in value.items() if name in existing}
                merged['properties'] = {**value, **existing, **both}
            elif key == 'required' and isinstance(value, list) and isinstance(existing, list | None):
                merged['required'] = [*(existing or []), *value]
            elif (tighter := _JsonSchemaTestData._TIGHTER_BOUND.get(key)) and (
                (bound := _JsonSchemaTestData._finite_bound(merged, key)) is not None
                and (other := _JsonSchemaTestData._finite_bound(member, key)) is not None
            ):
                merged[key] = tighter(bound, other)
            elif key not in ('allOf', 'anyOf', '$ref'):
                merged.setdefault(key, value)

    def _all_of_member(self, member: object, seen: set[str]) -> dict[str, Any] | None:
        """An `allOf` member with its `$ref` resolved, or `None` for one with nothing to merge.

        That's a boolean, a `$ref` already merged, and one that isn't a string or points at nothing or at a boolean,
        which `allOf` adds no keywords from, as when `allOf` was ignored.
        """
        if not _utils.is_str_dict(member):
            return None
        if not (ref := member.get('$ref')):
            return member
        if not isinstance(ref, str) or ref in seen:
            return None
        seen.add(ref)
        try:
            target: object = self._resolve_ref(ref)
        except (KeyError, TypeError):
            # `TypeError` is a `$defs` that isn't an object.
            return None
        if not _utils.is_str_dict(target):
            return None
        return {**target, **{key: value for key, value in member.items() if key != '$ref'}}

    def _one_of_gen(self, schema: dict[str, Any]) -> Any:
        """Generate data for a JSON Schema `oneOf`, trying other members when the seeded one is recursive."""
        one_of = schema['oneOf']
        # Pydantic leaves a defaulted discriminator tag out of `required`, but validation needs it to pick the
        # member. A nested union passes on the `required` its parent union added.
        required = schema.get('required', [])
        discriminator = schema.get('discriminator')
        tagged = False
        if _utils.is_str_dict(discriminator) and (tag := discriminator.get('propertyName')):
            required = [*required, tag]
            tagged = True
        selected = self.seed % len(one_of)
        for offset in range(len(one_of)):
            if offset > 0:
                self._spend_step()
            index = (selected + offset) % len(one_of)
            member = one_of[index]
            if not _utils.is_str_dict(member):
                # a boolean subschema has no structure to generate from
                return self._char()
            with self._choice(tagged or self._has_container_rival(one_of, index)):
                generated = self._one_of_member_gen(member, required)
            if generated is not _RECURSIVE_REF:
                return generated
        return _RECURSIVE_REF

    def _one_of_member_gen(self, member: dict[str, Any], required: list[Any]) -> Any:
        """Generate one `oneOf` member, with any extra `required` keys merged in.

        A `$ref` member goes through `_ref_gen` with those keys, so a recursive discriminated union stops
        instead of re-entering the same definition forever.
        """
        if not required:
            return self._gen_any(member)
        if ref := member.get('$ref'):
            return self._ref_gen(ref, required)
        return self._gen_any({**member, 'required': [*member.get('required', []), *required]})

    def _object_gen(self, schema: dict[str, Any]) -> Any:
        """Generate data for a JSON Schema object, or the recursive sentinel when a required key is unproductive."""
        property_names = self._usable_property_names(schema.get('propertyNames'))
        required_keys: list[object] = schema.get('required', [])
        required = set(required_keys)

        data: dict[str, Any] = {}
        properties: dict[str, Any] = schema.get('properties') or {}
        for key, value in properties.items():
            if key not in required:
                continue
            generated = self._gen_any(value)
            if generated is _RECURSIVE_REF:
                # Without this key the object cannot validate, so the object itself is unproductive and a
                # surrounding `anyOf`/`oneOf` fallback gets to try another branch.
                return _RECURSIVE_REF
            data[key] = generated

        addition_props = schema.get('additionalProperties')
        has_undeclared = False
        if (
            not self._choices
            and addition_props is not False
            and schema.keys() <= self._UNDECLARED_REQUIRED_KEY_KEYWORDS
        ):
            has_undeclared = self._add_undeclared_required(data, required_keys, properties, addition_props)

        # Values under `patternProperties` may not be the ones `additionalProperties` describes.
        with self._choice(bool(schema.get('patternProperties'))):
            max_properties = self._finite_bound(schema, 'maxProperties')
            # An undeclared required key already is an additional property, so no synthetic one joins it.
            if addition_props and not has_undeclared and (max_properties is None or max_properties > len(data)):
                self._add_initial_additional_property(data, properties, addition_props, property_names)

            if not self._add_min_properties(
                data,
                properties,
                addition_props,
                self._finite_bound(schema, 'minProperties') or 0,
                property_names,
            ):
                # `minProperties` cannot be reached because the only filler left is recursive, so this object is
                # unproductive like one with an unproductive required key.
                return _RECURSIVE_REF
        if property_names is None and 'propertyNames' in schema:
            return self._rename_keys(data, properties, schema['propertyNames'])
        return data

    def _add_undeclared_required(
        self, data: dict[str, Any], required: list[object], properties: dict[str, Any], addition_props: Any
    ) -> bool:
        """Add the required keys `properties` doesn't declare, and return whether there are any.

        A key whose value only recurses is left out.
        """
        found = False
        for key in required:
            if isinstance(key, str) and key not in properties and key not in data:
                found = True
                # A missing `additionalProperties` allows any value, as `{}` does.
                generated = self._gen_any(addition_props or {})
                if generated is not _RECURSIVE_REF:
                    data[key] = generated
        return found

    def _add_initial_additional_property(
        self,
        data: dict[str, Any],
        properties: dict[str, Any],
        addition_props: Any,
        property_names: dict[str, Any] | None,
    ) -> None:
        """Add the one additional property an object starts with, under a legacy or `propertyNames` key."""
        if property_names is None:
            add_prop_key = 'additionalProperty'
            while add_prop_key in data:
                add_prop_key += '_'
            # Under the name of a declared property, that property's schema applies to the value instead.
            with self._choice(add_prop_key in properties):
                generated = self._gen_any(addition_props)
            if generated is not _RECURSIVE_REF:
                data[add_prop_key] = generated
        else:
            self._add_generated_property(data, data.keys() | properties.keys(), addition_props, property_names)

    def _usable_property_names(self, property_names: object) -> dict[str, Any] | None:
        """`propertyNames` to generate keys from, or `None` to start from the legacy key.

        Only schemas generation can honour generate keys: an `enum`, a `const`, or a `format`, directly or
        through one `$ref` (as Pydantic renders an enum key type). `None` means no key is generated up front:
        `_object_gen` then writes the legacy keys and passes them to `_rename_keys`, which replaces or drops
        the ones `propertyNames` rejects.
        """
        if not _utils.is_str_dict(property_names):
            return None
        if (ref := property_names.get('$ref')) and isinstance(ref, str):
            try:
                property_names = self._resolve_ref(ref)
            except (KeyError, TypeError):
                return None
        if not _utils.is_str_dict(property_names):
            return None
        if 'enum' in property_names or 'const' in property_names or 'format' in property_names:
            return property_names
        return None

    def _rename_keys(self, data: dict[str, Any], properties: dict[str, Any], property_names: object) -> dict[str, Any]:
        """`data` with each rejected additional key renamed if it can be.

        It is dropped instead if the schema offers no key at all, as `false` does.
        """
        try:
            alternatives = self._key_alternatives(property_names, itertools.count(1))
        except (KeyError, TypeError, _StepBudgetExceeded):
            # An unresolvable `$ref`, or too large to expand, as a cyclic one is: a partial expansion could reject
            # a valid key.
            return data
        # Overlapping `oneOf` members can rule out every candidate of a huge key space, so only so many are tried.
        tried = itertools.islice(self._alternative_keys(alternatives), _MAX_GENERATION_STEPS + len(data))
        keys = (key for key in tried if self._key_allowed(key, property_names, exclusive=True))
        renamed: dict[str, Any] = {}
        for name, value in data.items():
            if name not in properties and not self._key_allowed(name, property_names, exclusive=False):
                if not alternatives:
                    continue
                # With no candidate left, the rejected one stays, so the object keeps its size.
                unused = (key for key in keys if key not in data and key not in properties and key not in renamed)
                name = next(unused, name)
            renamed[name] = value
        return renamed

    def _key_alternatives(self, schema: object, visits: Iterator[int]) -> _KeyAlternatives:
        """`schema` as alternative lists of schemas, where a key has to satisfy every schema of one list.

        `oneOf` is read as `anyOf`: these give the candidates, and `_key_allowed` decides which keys are allowed.
        """
        if next(visits) > _MAX_KEY_SUBSCHEMAS:
            raise _StepBudgetExceeded
        if not _utils.is_str_dict(schema):
            return [] if schema is False else [[]]
        alternatives = [[schema]]
        for group in self._key_groups(schema):
            branches = [branch for member in group for branch in self._key_alternatives(member, visits)]
            if len(alternatives) * len(branches) > _MAX_KEY_SUBSCHEMAS:
                raise _StepBudgetExceeded
            alternatives = [schemas + branch for schemas in alternatives for branch in branches]
        return alternatives

    def _key_groups(self, schema: dict[str, Any]) -> list[list[object]]:
        """The subschema groups of `schema`; a key has to satisfy one member of each."""
        all_of = schema.get('allOf')
        groups: list[list[object]] = [[member] for member in all_of] if _utils.is_list(all_of) else []
        groups.extend(group for keyword in ('anyOf', 'oneOf') if _utils.is_list(group := schema.get(keyword)))
        if isinstance(ref := schema.get('$ref'), str):
            groups.append([self._resolve_ref(ref)])
        return groups

    def _key_allowed(self, key: str, schema: object, *, exclusive: bool) -> bool:
        """Whether `key` satisfies `schema`, as far as its `const`, `enum`, length bounds, composition and `$ref` go.

        With `exclusive`, a `oneOf` has to be satisfied by exactly one member, else by at least one. Call it only on a
        schema `_key_alternatives` could expand, which bounds the recursion.
        """
        if not _utils.is_str_dict(schema):
            return schema is not False
        min_length, max_length = self._finite_bound(schema, 'minLength'), self._finite_bound(schema, 'maxLength')
        allowed = functools.partial(self._key_allowed, key, exclusive=exclusive)
        matches = sum(map(allowed, one_of)) if _utils.is_list(one_of := schema.get('oneOf')) else 1
        return (
            ('const' not in schema or key == schema['const'])
            and (not _utils.is_list(enum := schema.get('enum')) or key in enum)
            and (min_length is None or len(key) >= min_length)
            and (max_length is None or len(key) <= max_length)
            and (not _utils.is_list(all_of := schema.get('allOf')) or all(map(allowed, all_of)))
            and (not _utils.is_list(any_of := schema.get('anyOf')) or any(map(allowed, any_of)))
            and (matches == 1 if exclusive else matches > 0)
            and (not isinstance(ref := schema.get('$ref'), str) or allowed(self._resolve_ref(ref)))
        )

    def _alternative_keys(self, alternatives: _KeyAlternatives) -> Iterator[str]:
        """Keys satisfying one of the `alternatives`, generated as they are asked for."""
        for schemas in alternatives:
            # A generated string can't be made to match a `pattern`.
            if not any('pattern' in schema for schema in schemas):
                yield from self._keys_for(schemas)

    def _keys_for(self, schemas: list[dict[str, Any]]) -> Iterator[str]:
        """Keys satisfying every one of `schemas`."""
        fixed = [[schema['const']] for schema in schemas if 'const' in schema]
        fixed += [enum for schema in schemas if _utils.is_list(enum := schema.get('enum'))]
        for key in fixed[0] if fixed else self._bounded_keys(schemas):
            if isinstance(key, str) and all(self._key_allowed(key, schema, exclusive=False) for schema in schemas):
                yield key

    def _bounded_keys(self, schemas: list[dict[str, Any]]) -> Iterator[str]:
        """Distinct strings within the length bounds of every one of `schemas`, one seed after another."""
        lower = [bound for s in schemas if (bound := self._finite_bound(s, 'minLength')) is not None]
        upper = [bound for s in schemas if (bound := self._finite_bound(s, 'maxLength')) is not None]
        min_length, max_length = max(lower, default=0), min(upper, default=None)
        # No key is generated for bounds that cross, or for a `minLength` too large to build a key for.
        if min_length > _MAX_GENERATION_STEPS or (max_length is not None and math.ceil(min_length) > max_length):
            return
        # A `minLength` of 1 or less is left out: it would fix the length, leaving fewer distinct keys.
        lengths = {'minLength': min_length if min_length > 1 else None, 'maxLength': max_length}
        generated = set[str]()
        for offset in itertools.count():  # pragma: no branch
            seed = self.seed
            self.seed = seed + offset
            try:
                key = self._str_gen(lengths)
            finally:
                self.seed = seed
            if key in generated:
                return
            generated.add(key)
            yield key

    def _add_generated_property(
        self,
        data: dict[str, Any],
        used_property_names: set[str],
        addition_props: dict[str, Any] | bool | None,
        property_names: dict[str, Any],
    ) -> bool | object:
        """Add an additional property under a key satisfying `propertyNames`.

        `False` when no key is left, the recursive sentinel when the value cannot be generated.
        """
        seed = self.seed
        key: str | None = None
        try:
            for offset in range(len(used_property_names) + 1):
                self.seed = seed + offset
                # A key is not a value at this spot, so its schema's `required` binds nothing here.
                with self._choice(True):
                    candidate = str(self._gen_any({'type': 'string', **property_names}))
                if candidate not in used_property_names:
                    key = candidate
                    break
        finally:
            self.seed = seed
        if key is None:
            return False
        generated = self._gen_any(addition_props or {})
        if generated is _RECURSIVE_REF:
            return _RECURSIVE_REF
        data[key] = generated
        return True

    def _add_min_properties(
        self,
        data: dict[str, Any],
        properties: dict[str, Any],
        addition_props: dict[str, Any] | bool | None,
        min_properties: float,
        property_names: dict[str, Any] | None,
    ) -> bool:
        """Add optional properties, then additional ones where the schema allows them, until `minProperties` holds.

        An optional property holding a `$ref` is left out: through a recursive definition, adding it can recurse forever.
        Returns `False` only when a recursive filler blocks reaching `minProperties`; stopping because
        `additionalProperties` is `False` leaves the object short.
        """
        optional = iter(
            [key for key, value in properties.items() if key not in data and not _utils.contains_ref(value)]
        )
        # Numbered names keep the time and the names' length linear in `minProperties`.
        numbers = itertools.count(1)
        while len(data) < min_properties:
            added = self._add_one_min_property(data, properties, addition_props, optional, numbers, property_names)
            if added is _RECURSIVE_REF:
                return False
            if not added:
                return True
        return True

    def _add_one_min_property(
        self,
        data: dict[str, Any],
        properties: dict[str, Any],
        addition_props: dict[str, Any] | bool | None,
        optional: Iterator[str],
        numbers: Iterator[int],
        property_names: dict[str, Any] | None,
    ) -> bool | object:
        """Add one property toward `minProperties`.

        `True` when one was added, `False` when filling should stop without reaching it (no additional
        properties allowed, or no `propertyNames` key left), the recursive sentinel when blocked by recursion.
        """
        if (key := next(optional, None)) is not None:
            data[key] = self._gen_any(properties[key])
            return True
        if addition_props is False:
            return False
        if property_names is None:
            return self._add_additional_property(data, properties, addition_props, numbers)
        return self._add_generated_property(data, data.keys() | properties.keys(), addition_props, property_names)

    def _add_additional_property(
        self,
        data: dict[str, Any],
        properties: dict[str, Any],
        addition_props: dict[str, Any] | bool | None,
        numbers: Iterator[int],
    ) -> bool | object:
        """Add one additional property: `True` when added, the sentinel when the value is recursive.

        Callers check `additionalProperties is False` before calling, so this only runs when additions are allowed.
        """
        while (key := f'additionalProperty_{next(numbers)}') in data or key in properties:
            pass
        generated = self._gen_any(addition_props or {})
        if generated is _RECURSIVE_REF:
            return _RECURSIVE_REF
        data[key] = generated
        return True

    def _str_gen(self, schema: dict[str, Any]) -> str:
        """Generate a string from a JSON Schema string."""
        # A value of a known format, unless it breaks the length bounds an ordinary string below keeps to.
        if isinstance(fmt := schema.get('format'), str) and fmt in self._FORMATS:
            value = self._FORMATS[fmt](self.seed)
            min_length, max_length = self._finite_bound(schema, 'minLength'), self._finite_bound(schema, 'maxLength')
            if (min_length or 0) <= len(value) <= (len(value) if max_length is None else max_length):
                return value

        min_len = None if (bound := self._finite_bound(schema, 'minLength')) is None else math.ceil(bound)
        value = self._char() if min_len is None else self._char() * min_len
        max_len = self._finite_bound(schema, 'maxLength')
        if max_len is None or len(value) <= max_len or (min_len or 0) > max_len:
            return value

        # From seed `len(_chars)` on, `_char()` is several characters, which can overshoot `maxLength`. Instead, write
        # the seed in base `len(_chars)`, lowest digit first, and shift every other digit by that lowest one: a seed
        # below the base still repeats one character, and no other seed within the length's range gets the same string.
        rest = self.seed
        lowest = rest % len(_chars)
        chars: list[str] = []
        for index in range(int(max_len) if min_len is None else min_len):
            rest, digit = divmod(rest, len(_chars))
            shift = lowest if index else 0
            chars.append(_chars[(digit + shift) % len(_chars)])
        return ''.join(chars)

    def _int_gen(self, schema: dict[str, Any]) -> int:
        """Generate an integer from a JSON Schema integer."""
        # Each bound moves to the nearest integer inside it, so fractional bounds still generate integers.
        minimum = None if (bound := self._finite_bound(schema, 'minimum')) is None else math.ceil(bound)
        maximum = None if (bound := self._finite_bound(schema, 'maximum')) is None else math.floor(bound)
        if (exc_min := self._finite_bound(schema, 'exclusiveMinimum')) is not None:
            minimum = self._tightest_bound(minimum, math.floor(exc_min) + 1, max)
        if (exc_max := self._finite_bound(schema, 'exclusiveMaximum')) is not None:
            maximum = self._tightest_bound(maximum, math.ceil(exc_max) - 1, min)

        if minimum is not None and maximum is not None:
            # A one-sided range keeps its values: moving them can give a unique array with `multipleOf` duplicates.
            minimum, maximum = self._exclude_draft4_bounds(schema, minimum, maximum)
            step = self._finite_bound(schema, 'multipleOf')
            if step is not None and step > 0:
                # Pick among the multiples themselves: rounding each value of the range to a multiple afterwards gives
                # neighbouring seeds the same one, which a unique array can't use. The integer multiples of a step p/q
                # in lowest terms are the multiples of p, and a float is read as its shortest decimal spelling.
                unit = step if isinstance(step, int) else Fraction(str(step)).numerator
                first, last = -(-minimum // unit), maximum // unit
                if first <= last:
                    # Returned without `_multiple_of`, whose float division loses multiples of a step like `0.1`.
                    return (first + self.seed % (last - first + 1)) * unit
        return self._multiple_of(self._seeded_int(minimum, maximum), schema)

    @staticmethod
    def _exclude_draft4_bounds(schema: dict[str, Any], minimum: int, maximum: int) -> tuple[int, int]:
        """A two-sided range without the inclusive bounds that a draft-4 boolean `true` excludes."""
        if schema.get('exclusiveMinimum') is True:
            minimum = math.floor(schema['minimum']) + 1
        if schema.get('exclusiveMaximum') is True:
            maximum = math.ceil(schema['maximum']) - 1
        return minimum, maximum

    def _seeded_int(self, minimum: int | None, maximum: int | None) -> int:
        """The seed's pick from an integer range, before any `multipleOf`."""
        if minimum is not None and maximum is not None:
            if minimum == maximum:
                return minimum
            span = maximum - minimum
            # Both bounds are values the schema allows, so count the maximum too. A span below zero means no integer
            # satisfies the bounds.
            if span > 0:
                span += 1
            return minimum + self.seed % span
        elif minimum is not None:
            return minimum + self.seed
        elif maximum is not None:
            return maximum - self.seed
        return self.seed

    def _number_gen(self, schema: dict[str, Any]) -> float:
        """Generate a float from a JSON Schema number."""
        minimum = self._tightest_bound(schema.get('minimum'), schema.get('exclusiveMinimum'), max)
        maximum = self._tightest_bound(schema.get('maximum'), schema.get('exclusiveMaximum'), min)
        if minimum is not None and maximum is not None:
            if minimum == maximum:
                return float(minimum)
            span = maximum - minimum
            value = minimum + self.seed % span
            if value == schema.get('exclusiveMinimum'):
                value = minimum + span / 2
            return float(value)
        elif minimum is not None:
            offset = 1 if 'exclusiveMinimum' in schema else 0
            return float(minimum + self.seed + offset)
        elif maximum is not None:
            offset = 1 if 'exclusiveMaximum' in schema else 0
            return float(maximum - self.seed - offset)
        else:
            return float(self.seed)

    @staticmethod
    def _multiple_of(value: _BoundT, schema: dict[str, Any]) -> _BoundT:
        """`value`, or the nearest multiple of the schema's `multipleOf` above or below it that stays within bounds."""
        step = _JsonSchemaTestData._finite_bound(schema, 'multipleOf')
        if step is None or step <= 0:
            return value
        try:
            if value % step == 0:
                return value
            if isinstance(value, int) and isinstance(step, int):
                # Integer arithmetic, which an integer too large for a float needs.
                lower = value // step
                candidates = ((lower + 1) * step, lower * step)
            elif math.isfinite(quotient := value / step):
                candidates = (math.ceil(quotient) * step, math.floor(quotient) * step)
                if isinstance(value, int):
                    # The integer multiples of a fractional step p/q in lowest terms are the multiples of p.
                    numerator = Fraction(step).numerator
                    lower = value // numerator
                    candidates += ((lower + 1) * numerator, lower * numerator)
            else:
                # A step so small that the quotient overflows has no multiple to move to.
                return value
        except OverflowError:
            # An integer too large for a float, with a fractional step.
            return value
        # An integer value skips a fractional multiple, which converting it to an integer would truncate.
        within_bounds = (
            converted
            for candidate in candidates
            if (converted := type(value)(candidate)) == candidate
            and all(
                not isinstance(bound := schema.get(key), int | float)
                or isinstance(bound, bool)
                or within(candidate, bound)
                for key, within in _JsonSchemaTestData._NUMBER_BOUNDS
            )
        )
        return next(within_bounds, value)

    @staticmethod
    def _finite_bound(schema: dict[str, Any], key: str) -> float | None:
        """A JSON Schema bound, or `None` when it is missing, not a number or not finite.

        A draft-4 boolean `exclusiveMinimum` or `exclusiveMaximum` only marks its inclusive bound as exclusive,
        so it counts as missing too.
        """
        bound = schema.get(key)
        if isinstance(bound, bool) or not isinstance(bound, int | float):
            return None
        return bound if isinstance(bound, int) or math.isfinite(bound) else None

    @staticmethod
    def _tightest_bound(
        bound: _BoundT | None, exclusive_bound: _BoundT | None, tightest: Callable[[_BoundT, _BoundT], _BoundT]
    ) -> _BoundT | None:
        """The tighter of an inclusive and an exclusive JSON Schema bound, as `tightest` picks it."""
        if exclusive_bound is None:
            return bound
        return exclusive_bound if bound is None else tightest(bound, exclusive_bound)

    def _bool_gen(self) -> bool:
        """Generate a boolean from a JSON Schema boolean."""
        return bool(self.seed % 2)

    def _array_gen(self, schema: dict[str, Any]) -> list[Any] | object:
        """Generate an array, or the recursive sentinel when `minItems` cannot be reached productively."""
        data: list[Any] = []
        unique_items = schema.get('uniqueItems')
        max_items = schema.get('maxItems')
        prefix_items: list[dict[str, Any] | bool] | None = schema.get('prefixItems')
        items_schema: dict[str, Any] | bool | list[dict[str, Any] | bool] = schema.get('items', {})
        if isinstance(items_schema, list):
            # Drafts before 2020-12 spell a tuple as an `items` list; 2020-12 replaced it with `prefixItems`.
            prefix_items, items_schema = prefix_items or items_schema, {}
        min_items = schema.get('minItems', 0)
        if self._generate_prefix_items(data, prefix_items, unique_items, max_items, min_items):
            # A prefix slot is unproductive: the array ends there, unless `minItems` needs the slot.
            return _RECURSIVE_REF if min_items > len(data) else data

        if min_items > len(data):
            if not self._pad_array_to_min_items(data, items_schema, unique_items, min_items):
                return _RECURSIVE_REF
        elif items_schema and (max_items is None or max_items > len(data)):
            # if there is an `items` schema, add an item unless it would break `maxItems` rule
            self._append_array_item(data, items_schema, unique_items)

        return data

    def _generate_prefix_items(
        self,
        data: list[Any],
        prefix_items: list[dict[str, Any] | bool] | None,
        unique_items: bool | None,
        max_items: Any,
        min_items: Any,
    ) -> bool:
        """Append generated `prefixItems` to `data`; `True` when a slot was unproductive and generation stopped."""
        for index, item in enumerate(prefix_items or []):
            # stop at `maxItems`, compared as for `items` below, unless `minItems` asks for more
            if isinstance(max_items, (int, float)) and not max_items > index and not min_items > index:
                break
            if not self._append_array_item(data, item, unique_items):
                return True
        return False

    def _pad_array_to_min_items(
        self, data: list[Any], items_schema: dict[str, Any] | bool, unique_items: bool | None, min_items: int
    ) -> bool:
        """Pad `data` to `minItems`; `False` when an item cannot be generated before reaching it."""
        for _ in range(min_items - len(data)):
            if not self._append_array_item(data, items_schema, unique_items):
                return False
        return True

    def _append_array_item(self, data: list[Any], schema: dict[str, Any] | bool, unique_items: bool | None) -> bool:
        generated = self._array_item(schema, unique_items)
        if generated is _RECURSIVE_REF:
            return False
        data.append(generated)
        return True

    def _array_item(self, schema: dict[str, Any] | bool, unique_items: bool | None) -> Any:
        """Generate an array item, moving the seed on when the items must be unique."""
        item = self._gen_any(schema)
        if unique_items and item is not _RECURSIVE_REF:
            self.seed += 1
        return item

    def _char(self) -> str:
        """Generate a character on the same principle as Excel columns, e.g. a-z, aa-az..."""
        chars = len(_chars)
        s = ''
        rem = self.seed // chars
        while rem > 0:
            s += _chars[(rem - 1) % chars]
            rem //= chars
        s += _chars[self.seed % chars]
        return s

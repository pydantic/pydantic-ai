from __future__ import annotations as _annotations

import itertools
import math
import string
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable, Iterator
from contextlib import asynccontextmanager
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
        """TestModel supports all native tools for testing flexibility.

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
            assert model_request_parameters.output_mode != 'tool', (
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
        if model_request_parameters.native_tools:
            raise UserError('TestModel does not support built-in tools')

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

    def __init__(self, schema: ObjectJsonSchema, seed: int = 0):
        self.schema = schema
        self.defs = schema.get('$defs', {})
        self.seed = seed
        self._refs_as_written = False

    def generate(self) -> dict[str, Any]:
        """Generate data for the JSON schema."""
        seed = self.seed
        try:
            return self._gen_any(self.schema)
        except Exception:
            # A `$ref` that resolves only with its `%XX` escapes decoded can lead into a cycle, to a `$ref` that
            # points at nothing, or to a definition that cannot generate, none of which the schema read as written
            # reaches. The ways a definition can fail to generate are open-ended, so any failure falls back to that
            # reading, whose result or error is final. The seed moves while generating, so restore it first.
            self.seed = seed
            self._refs_as_written = True
        return self._gen_any(self.schema)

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
            return self._gen_any(self._merge_all_of(schema, all_of))
        elif ref := schema.get('$ref'):
            return self._gen_any(self._resolve_ref(ref))
        elif any_of := schema.get('anyOf'):
            return self._gen_any(any_of[self.seed % len(any_of)])
        elif schema.get('oneOf') and 'type' not in schema:
            # a `oneOf` beside a `type` narrows that type, so the `type` drives generation
            return self._one_of_gen(schema)

        match schema.get('type'):
            case None:
                # if there's no type or ref, we can't generate anything
                return self._char()
            case [_, *_] as types:
                # a JSON Schema type list: the seed picks one member, as an `anyOf` does
                return self._gen_any({**schema, 'type': types[self.seed % len(types)]})
            case 'object':
                return self._object_gen(schema)
            case 'string':
                return self._str_gen(schema)
            case 'integer':
                return self._multiple_of(self._int_gen(schema), schema)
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

    def _resolve_ref(self, ref: str) -> dict[str, Any]:
        """Look up a JSON Schema `$ref` in the schema's `$defs`, or as a local JSON pointer like `#/properties/from`."""
        name = ref.removeprefix('#/$defs/')
        if name not in self.defs:
            target = resolve_json_pointer(self.schema, ref, as_written=self._refs_as_written)
            if target is not None:
                return target
        return self.defs[name]

    def _merge_all_of(self, schema: dict[str, Any], all_of: list[object]) -> dict[str, Any]:
        """`schema` without `allOf`, with each member's keywords added.

        `properties` and `required` are combined, a property two of them declare gets both schemas as an `allOf`, and a
        bound takes the tighter value; any other keyword the schema or an earlier member has keeps its value.
        """
        merged = {key: value for key, value in schema.items() if key != 'allOf'}
        # A member's own `allOf`, `$ref` and the `anyOf` member the seed picks are merged as members too, and each `$ref`
        # once, so a cycle ends. Copied into `merged`, a `$ref` or `anyOf` would drive generation and drop its `type`.
        members, seen = list(all_of), set[str]()
        while members:
            if (member := self._all_of_member(members.pop(0), seen)) is None:
                continue
            if _utils.is_list(nested := member.get('allOf')):
                members.extend(nested)
            if (chained := member.get('$ref')) and isinstance(chained, str):
                members.append({'$ref': chained})
            if _utils.is_list(any_of := member.get('anyOf')) and any_of:
                members.append(any_of[self.seed % len(any_of)])
            self._merge_keywords(merged, member)
        return merged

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
        """Generate data for a JSON Schema `oneOf`."""
        one_of = schema['oneOf']
        member = one_of[self.seed % len(one_of)]
        if not _utils.is_str_dict(member):
            # a boolean subschema has no structure to generate from
            return self._char()
        # Pydantic leaves a defaulted discriminator tag out of `required`, but validation needs it to pick the
        # member. A nested union passes on the `required` its parent union added.
        required = schema.get('required', [])
        discriminator = schema.get('discriminator')
        if _utils.is_str_dict(discriminator) and (tag := discriminator.get('propertyName')):
            required = [*required, tag]
        if required:
            if ref := member.get('$ref'):
                member = self._resolve_ref(ref)
            member = {**member, 'required': [*member.get('required', []), *required]}
        return self._gen_any(member)

    def _object_gen(self, schema: dict[str, Any]) -> dict[str, Any]:
        """Generate data for a JSON Schema object."""
        property_names = self._usable_property_names(schema.get('propertyNames'))

        required = set(schema.get('required', []))

        data: dict[str, Any] = {}
        properties: dict[str, Any] = schema.get('properties') or {}
        for key, value in properties.items():
            if key in required:
                data[key] = self._gen_any(value)

        max_properties = self._finite_bound(schema, 'maxProperties')
        if (addition_props := schema.get('additionalProperties')) and (
            max_properties is None or max_properties > len(data)
        ):
            if property_names is None:
                add_prop_key = 'additionalProperty'
                while add_prop_key in data:
                    add_prop_key += '_'
                data[add_prop_key] = self._gen_any(addition_props)
            elif property_names is False:
                pass
            else:
                self._add_generated_property(data, data.keys() | properties.keys(), addition_props, property_names)

        self._add_min_properties(
            data,
            properties,
            addition_props,
            self._finite_bound(schema, 'minProperties') or 0,
            property_names,
        )
        return data

    def _usable_property_names(self, property_names: object) -> dict[str, Any] | Literal[False] | None:
        """`propertyNames` to generate keys from, or `None` to keep the legacy key.

        `False` (no property name validates) comes back as `False`, so no key is generated at all. A schema
        using a keyword generation ignores (`pattern`, `not`, `oneOf`), directly or through a `$ref`, keeps the
        legacy key, as does a schema with a `$ref` that does not resolve, resolves to a non-dict, or cycles, so
        a run that passed with it does not newly crash on a generated key.
        """
        if property_names is False:
            return False
        if not _utils.is_str_dict(property_names) or self._uses_unsupported_keyword(property_names):
            return None
        return property_names

    def _uses_unsupported_keyword(self, schema: object) -> bool:
        """Whether `schema` uses `pattern`, `not` or `oneOf` anywhere, resolving `$ref`s along the way.

        A `$ref` that does not resolve, resolves to a non-dict, or cycles also counts, so its legacy key is kept.
        """
        seen_refs: set[str] = set()
        pending: list[object] = [schema]
        while pending:
            unsupported, children = self._walk_node(pending.pop(), seen_refs)
            if unsupported:
                return True
            pending.extend(children)
        return False

    def _walk_node(self, node: object, seen_refs: set[str]) -> tuple[bool, list[object]]:
        """One walk node's unsupported flag and the child nodes it contributes."""
        if _utils.is_list(node):
            return False, list(node)
        if not _utils.is_str_dict(node):
            return False, []
        if {'pattern', 'not', 'oneOf'} & node.keys():
            return True, []
        children: list[object] = list(node.values())
        ref = node.get('$ref')
        if isinstance(ref, str):
            unsupported, resolved = self._ref_walk_target(ref, seen_refs)
            if unsupported:
                return True, []
            children.append(resolved)
        return False, children

    def _ref_walk_target(self, ref: str, seen_refs: set[str]) -> tuple[bool, dict[str, Any] | None]:
        """Walk one `$ref`: whether it makes the schema unsupported, and its dict target when usable."""
        if ref in seen_refs:
            return True, None
        seen_refs.add(ref)
        resolved = self._resolved_dict_ref(ref)
        return resolved is None, resolved

    def _resolved_dict_ref(self, ref: str) -> dict[str, Any] | None:
        """The dict a `$ref` resolves to, or `None` when it does not resolve to one."""
        try:
            resolved = self._resolve_ref(ref)
        except (KeyError, TypeError):
            return None
        return resolved if _utils.is_str_dict(resolved) else None

    def _key_generation_schema(self, property_names: dict[str, Any]) -> dict[str, Any]:
        """The schema generation reads for a key, with `minLength: 0` dropped wherever it lands.

        `minLength: 0` generates `''` for every seed, so keys never differ; dropping it lets the seed pick a
        character. Combinators resolve the way `_gen_any` resolves them (`allOf` merged, `$ref` chain followed,
        each `anyOf` member prepared), looping because a resolution can expose the next combinator.
        """
        schema: dict[str, Any] = {'type': 'string', **property_names}
        seen_refs: set[str] = set()
        while True:
            if _utils.is_list(all_of := schema.get('allOf')) and all_of:
                schema = self._merge_all_of(schema, all_of)
                continue
            if (ref := schema.get('$ref')) and isinstance(ref, str) and ref not in seen_refs:
                seen_refs.add(ref)
                resolved = self._resolve_ref(ref)
                schema = {**schema, **resolved}
                if '$ref' not in resolved:
                    del schema['$ref']
                continue
            break
        if _utils.is_list(any_of := schema.get('anyOf')) and any_of:
            schema = {**schema, 'anyOf': [self._prepared_any_of_member(member) for member in any_of]}
        if schema.get('minLength') == 0:
            del schema['minLength']
        return schema

    def _prepared_any_of_member(self, member: object) -> object:
        """An `anyOf` member with its own combinators resolved the same way, or the member itself when not a dict."""
        return self._key_generation_schema(member) if _utils.is_str_dict(member) else member

    def _key_attempts(self, key_schema: dict[str, Any], used_count: int) -> int:
        """Seed attempts one key search gets: enough to pass every used name and reach every branch.

        Generation picks by seed within a branch (`anyOf` members, `enum`/`examples` values), so a search
        bounded only by the used names can stop before a branch that yields an unused key is ever tried.
        Consecutive seeds cycle branch and value picks together, so the bound multiplies by the widest cycle.
        """
        factor = 1
        if _utils.is_list(any_of := key_schema.get('anyOf')):
            factor = max(factor, len(any_of))
        for keyword in ('enum', 'examples'):
            if _utils.is_list(values := key_schema.get(keyword)):
                factor = max(factor, len(values))
        return (used_count + 1) * factor

    def _add_generated_property(
        self,
        data: dict[str, Any],
        used_property_names: set[str],
        addition_props: dict[str, Any] | bool | None,
        property_names: dict[str, Any],
    ) -> bool:
        """Add an additional property under a key satisfying `propertyNames`; `False` when no key is left."""
        key_schema = self._key_generation_schema(property_names)
        seed = self.seed
        key: str | None = None
        try:
            for offset in range(self._key_attempts(key_schema, len(used_property_names))):
                self.seed = seed + offset
                candidate = str(self._gen_any(key_schema))
                if candidate not in used_property_names:
                    key = candidate
                    break
        finally:
            self.seed = seed
        if key is None:
            return False
        data[key] = self._gen_any(addition_props or {})
        return True

    def _add_min_properties(
        self,
        data: dict[str, Any],
        properties: dict[str, Any],
        addition_props: dict[str, Any] | bool | None,
        min_properties: float,
        property_names: dict[str, Any] | Literal[False] | None,
    ) -> None:
        """Add optional properties, then additional ones where the schema allows them, until `minProperties` holds.

        An optional property holding a `$ref` is left out: through a recursive definition, adding it can recurse forever.
        """
        optional = iter(
            [key for key, value in properties.items() if key not in data and not _utils.contains_ref(value)]
        )
        # Numbered names keep the time and the names' length linear in `minProperties`.
        numbers = itertools.count(1)
        while len(data) < min_properties:
            if (key := next(optional, None)) is not None:
                data[key] = self._gen_any(properties[key])
            elif addition_props is False:
                return
            elif property_names is False:
                return
            elif property_names is None:
                while (key := f'additionalProperty_{next(numbers)}') in data or key in properties:
                    pass
                data[key] = self._gen_any(addition_props or {})
            elif not self._add_generated_property(
                data, data.keys() | properties.keys(), addition_props, property_names
            ):
                return

    def _str_gen(self, schema: dict[str, Any]) -> str:
        """Generate a string from a JSON Schema string."""
        # A value of a known format, unless it breaks the length bounds an ordinary string below keeps to.
        if isinstance(fmt := schema.get('format'), str) and fmt in self._FORMATS:
            value = self._FORMATS[fmt](self.seed)
            min_length, max_length = self._finite_bound(schema, 'minLength'), self._finite_bound(schema, 'maxLength')
            if (min_length or 0) <= len(value) <= (len(value) if max_length is None else max_length):
                return value

        min_len = schema.get('minLength')
        if min_len is not None:
            return self._char() * min_len

        if schema.get('maxLength') == 0:
            return ''

        return self._char()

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
            if minimum == maximum:
                return minimum
            span = maximum - minimum
            # Only a schema without any exclusive key, even an ignored one, reaches its maximum. Letting exclusive
            # ranges reach it too would change the values existing snapshots pin for them.
            if 'exclusiveMinimum' not in schema and 'exclusiveMaximum' not in schema and span > 0:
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

    def _array_gen(self, schema: dict[str, Any]) -> list[Any]:
        """Generate an array from a JSON Schema array."""
        data: list[Any] = []
        unique_items = schema.get('uniqueItems')
        max_items = schema.get('maxItems')
        prefix_items: list[dict[str, Any] | bool] | None = schema.get('prefixItems')
        items_schema: dict[str, Any] | bool | list[dict[str, Any] | bool] = schema.get('items', {})
        if isinstance(items_schema, list):
            # Drafts before 2020-12 spell a tuple as an `items` list; 2020-12 replaced it with `prefixItems`.
            prefix_items, items_schema = prefix_items or items_schema, {}
        min_items = schema.get('minItems', 0)
        for index, item in enumerate(prefix_items or []):
            # stop at `maxItems`, compared as for `items` below, unless `minItems` asks for more
            if isinstance(max_items, (int, float)) and not max_items > index and not min_items > index:
                break
            data.append(self._array_item(item, unique_items))

        if min_items > len(data):
            for _ in range(min_items - len(data)):
                data.append(self._array_item(items_schema, unique_items))
        elif items_schema:
            # if there is an `items` schema, add an item unless it would break `maxItems` rule
            if max_items is None or max_items > len(data):
                data.append(self._array_item(items_schema, unique_items))

        return data

    def _array_item(self, schema: dict[str, Any] | bool, unique_items: bool | None) -> Any:
        """Generate an array item, moving the seed on when the items must be unique."""
        item = self._gen_any(schema)
        if unique_items:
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

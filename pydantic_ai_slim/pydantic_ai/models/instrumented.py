from __future__ import annotations

import functools
import itertools
import time
import warnings
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NotRequired, assert_never

from genai_prices.types import PriceCalculation
from opentelemetry.metrics import MeterProvider, get_meter_provider
from opentelemetry.trace import Span, Tracer, TracerProvider, get_tracer_provider
from opentelemetry.util.types import AttributeValue
from pydantic_core import to_json
from typing_extensions import TypedDict

from pydantic_ai._instrumentation import (
    DEFAULT_INSTRUMENTATION_VERSION,
    TIME_TO_FIRST_CHUNK_HISTOGRAM_BOUNDARIES,
    TOKEN_HISTOGRAM_BOUNDARIES,
    CachedMessageJson,
    MessageJsonCache,
    get_instruction_parts,
    mcp_telemetry_history_ids,
    message_json_fragment,
    model_request_telemetry_url_ids,
    open_model_request_span,
    response_cost,
    safe_to_json,
)

from .. import _otel_messages
from .._capability_parts import effective_authority
from .._run_context import RunContext
from .._warnings import PydanticAIDeprecationWarning
from ..messages import (
    BaseToolReturnPart,
    CapabilityInstructionSource,
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CapabilityPartSource,
    CapabilitySource,
    ImportedSource,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    ModelSettingsDeltaPart,
    ModelSource,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryFeedbackPart,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
    SystemPromptPart,
    ToolAvailabilityDeltaPart,
    ToolResultSource,
    ToolsetInstructionSource,
    WorkspaceSource,
    _is_request_scoped,  # pyright: ignore[reportPrivateUsage]
    _retry_feedback_speaks_for_the_harness,  # pyright: ignore[reportPrivateUsage]
)
from ..settings import ModelSettings
from ..usage import UsageBase
from . import (
    KnownModelName,
    Model,
    ModelRequestContext,
    ModelRequestParameters,
    StreamedResponse,
    _current_request_start,  # pyright: ignore[reportPrivateUsage]
)
from .wrapper import WrapperModel

__all__ = 'instrument_model', 'InstrumentationSettings', 'InstrumentedModel'


def instrument_model(model: Model, instrument: InstrumentationSettings | bool) -> Model:
    """Wrap `model` in an `InstrumentedModel` so OTel/Logfire spans are emitted around requests."""
    if instrument and not isinstance(model, InstrumentedModel):
        if instrument is True:
            instrument = InstrumentationSettings()

        model = InstrumentedModel(model, instrument)

    return model


class _InstructionSourceIdentity(TypedDict):
    kind: str
    id: NotRequired[str]


class _InstructionIdentity(TypedDict):
    source: _InstructionSourceIdentity | None
    name: str | None
    dynamic: bool


def _instruction_identity(part: InstructionPart) -> _InstructionIdentity:
    """Who contributed an instruction part, as `pydantic_ai.instructions` records it."""
    instruction_id = part.id
    source: _InstructionSourceIdentity | None = None
    if instruction_id is not None:
        source = {'kind': instruction_id.source.kind}
        if isinstance(instruction_id.source, ToolsetInstructionSource | CapabilityInstructionSource):
            source['id'] = instruction_id.source.id
    return {
        'source': source,
        'name': instruction_id.name if instruction_id is not None else None,
        'dynamic': part.dynamic,
    }


def _capability_part_identity(
    part: CapabilityPart, *, include_content: bool, withheld_ids: frozenset[str]
) -> _otel_messages.CapabilityPartIdentity:
    """Who a capability part came from and the authority it reaches the model with, as `pydantic_ai.part` records it.

    Ids and enums only, so it's recorded without content. The source's own authority says why a part was lowered,
    whether by a capability's ceiling or a workspace file's authority. What can quote content is recorded only with
    it: a workspace path, or a model source's author label, which capability code sets and can name a person or a
    peer agent. A capability id in `withheld_ids` is redacted: an MCP server's id derived from its URL, or one a trace
    records only with content. So, without content, is an id the framework assigned to an unnamed capability, which a
    part from an earlier run in the history can carry.
    """
    return {
        'part_kind': 'capability',
        'kind': part.kind,
        'capability_id': None
        if part.capability_id is None
        else _redacted(part.capability_id, withheld_ids, include_content=include_content),
        'source': _capability_part_source_identity(
            part.source, include_content=include_content, withheld_ids=withheld_ids
        ),
        'authority': effective_authority(part),
    }


def _capability_part_source_identity(
    source: CapabilityPartSource, *, include_content: bool, withheld_ids: frozenset[str]
) -> dict[str, str]:
    identity: dict[str, str] = {'source_kind': source.source_kind, 'authority': source.authority}
    match source:
        case CapabilitySource():
            identity['capability_id'] = _redacted(source.capability_id, withheld_ids, include_content=include_content)
        case ToolResultSource():
            identity['tool_name'] = source.tool_name
            if source.tool_call_id is not None:
                identity['tool_call_id'] = source.tool_call_id
        case ImportedSource():
            identity['harness'] = source.harness
        case WorkspaceSource() if include_content:
            identity['path'] = source.path
        case ModelSource() if include_content:
            identity['author'] = source.author
        case _:
            pass
    return identity


def _redacted(capability_id: str, withheld_ids: frozenset[str], *, include_content: bool) -> str:
    """`capability_id`, or `[REDACTED]` when it's one of the ids a trace withholds.

    The framework's ids for unnamed capabilities are shaped `<class_name:random>`, so they're told apart by shape.
    """
    withheld = capability_id in withheld_ids or (not include_content and capability_id.startswith('<'))
    return '[REDACTED]' if withheld else capability_id


@dataclass(init=False)
class InstrumentationSettings:
    """Options for instrumenting models and agents with OpenTelemetry.

    Used in:

    - [`Instrumentation`][pydantic_ai.capabilities.Instrumentation] capability
    - [`Agent.instrument`][pydantic_ai.agent.Agent.instrument] / [`Agent.instrument_all()`][pydantic_ai.agent.Agent.instrument_all]
    - [`InstrumentedModel`][pydantic_ai.models.instrumented.InstrumentedModel]

    See the [Debugging and Monitoring guide](https://pydantic.dev/docs/ai/integrations/logfire/) for more info.
    """

    tracer: Tracer = field(repr=False)
    include_binary_content: bool = True
    include_content: bool = True
    include_model_request_parameters: bool = True
    include_message_history: bool = True
    version: Literal[2, 3, 4, 5, 6] = DEFAULT_INSTRUMENTATION_VERSION
    use_aggregated_usage_attribute_names: bool = True
    span_metadata_keys: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        tracer_provider: TracerProvider | None = None,
        meter_provider: MeterProvider | None = None,
        include_binary_content: bool = True,
        include_content: bool = True,
        include_model_request_parameters: bool = True,
        include_message_history: bool = True,
        version: Literal[2, 3, 4, 5, 6] = DEFAULT_INSTRUMENTATION_VERSION,
        use_aggregated_usage_attribute_names: bool = True,
        span_metadata_keys: Sequence[str] = (),
    ):
        """Create instrumentation options.

        Args:
            tracer_provider: The OpenTelemetry tracer provider to use.
                If not provided, the global tracer provider is used.
                Calling `logfire.configure()` sets the global tracer provider, so most users don't need this.
            meter_provider: The OpenTelemetry meter provider to use.
                If not provided, the global meter provider is used.
                Calling `logfire.configure()` sets the global meter provider, so most users don't need this.
            include_binary_content: Whether to include binary file data in the instrumentation events:
                user prompts and model responses, tool returns, the agent's output and the arguments
                its output function receives, and run and tool deferral metadata. The media type is
                recorded either way. Binary content is found inside dictionaries, lists and
                `ToolReturn`s, but not inside your own types: a `BinaryContent` held as a field of a
                model or dataclass you define is still recorded in full. The agent's
                `DeferredToolRequests` output is recorded without its `validated_args`.
            include_content: Whether to include prompts, completions, and tool call arguments and responses
                in the instrumentation events.
            include_model_request_parameters: Whether to emit the `model_request_parameters` span attribute on
                model request spans. This serializes the full `ModelRequestParameters` (output configuration
                and every tool definition, including fields that are not sent to the model such as tool
                `metadata` and, when not requested, `return_schema`). Defaults to `True`. Set to `False` to
                omit it entirely, which is useful when large tool output schemas make the attribute big enough
                to strain span export. The OpenTelemetry `gen_ai.tool.definitions` attribute (tool name,
                description, and parameters) is always emitted regardless of this setting.
            include_message_history: Whether each model request span's `gen_ai.input.messages` holds the whole
                message history. Defaults to `True`. Set to `False` to record only the current request (the
                messages sent since the previous response), so long conversations don't repeat their history on
                every span. The agent run span's `pydantic_ai.all_messages` still holds the stored history, but if
                history processors rewrite earlier messages, the history as sent is no longer recorded.
            version: Version of the data format. This is unrelated to the Pydantic AI package version.
                Defaults to version 5. Versions 2, 3, and 4 are deprecated compatibility formats
                and emit a `PydanticAIDeprecationWarning` when used.
                Version 2 uses the newer OpenTelemetry GenAI spec and stores messages in the following attributes:
                    - `gen_ai.system_instructions` for instructions passed to the agent, one text part per instruction.
                    - `gen_ai.input.messages` and `gen_ai.output.messages` on model request spans.
                    - `pydantic_ai.all_messages` on agent run spans.
                Version 3 is the same as version 2, but names spans `invoke_agent {agent_name}` and
                    `execute_tool {tool_name}` (output functions included), and tool attributes
                    `gen_ai.tool.call.arguments` and `gen_ai.tool.call.result`.
                Version 4 is the same as version 3, with GenAI semantic conventions for multimodal content:
                    URL-based media uses type='uri' with uri and mime_type fields (and modality for image/audio/video).
                    Inline binary content uses type='blob' with mime_type and content fields (and modality for image/audio/video).
                    https://opentelemetry.io/docs/specs/semconv/gen-ai/non-normative/examples-llm-calls/#multimodal-inputs-example
                Version 5 is the same as version 4, but CallDeferred and ApprovalRequired exceptions
                    no longer record an exception event or set the span status to ERROR — the span is left
                    as UNSET, since deferrals are control flow, not errors.
                Version 6 is the same as version 5, but tool results are emitted in a message with
                    `role='tool'` rather than `role='user'`, which is the role the GenAI semantic
                    conventions pair with the `tool_call_response` parts they carry, and retry feedback
                    that answers no tool call moves from `role='user'` to `role='system'`, the voice it
                    reaches the model in. Opt in to it when your telemetry consumer keys on the message
                    role; it is not the default.
            use_aggregated_usage_attribute_names: Whether to use `gen_ai.aggregated_usage.*` attribute names
                for token usage on agent run spans instead of the standard `gen_ai.usage.*` names.
                Defaults to True to prevent double-counting in observability backends that aggregate span
                attributes across parent and child spans.
                Note: `gen_ai.aggregated_usage.*` is a custom namespace, not part of the OpenTelemetry
                Semantic Conventions. It may be updated if OTel introduces an official convention.
            span_metadata_keys: Keys of the agent run's metadata to record on the run span and each of its model
                request and tool execution spans, as `pydantic_ai.run.metadata.<key>` attributes set when the
                span starts. Other spans of the run, such as `model request attempt` spans, don't get them. This
                lets you filter or group model and tool calls by, for example, a tenant ID without joining on the
                run span. Only top-level metadata keys are read, and a key the run's metadata doesn't have, or has
                as `None`, is left out. Strings, numbers and booleans are recorded as-is, other values as JSON.
                Defaults to no keys. You choose which keys are safe to record on these spans: they are recorded
                regardless of `include_content`.
                A single string raises a `TypeError`, as it would otherwise be read as one key per character.
                Only spans of an agent run have run metadata, so this has no effect on an
                `InstrumentedModel` used outside one.
        """
        from pydantic_ai import __version__

        tracer_provider = tracer_provider or get_tracer_provider()
        meter_provider = meter_provider or get_meter_provider()
        scope_name = 'pydantic-ai'
        self.tracer = tracer_provider.get_tracer(scope_name, __version__)
        self.meter = meter_provider.get_meter(scope_name, __version__)
        self.include_binary_content = include_binary_content
        self.include_content = include_content
        self.include_model_request_parameters = include_model_request_parameters
        self.include_message_history = include_message_history

        if version not in (2, 3, 4, 5, 6):
            raise ValueError('Instrumentation version must be one of 2, 3, 4, 5, or 6.')
        # TODO(v3): remove instrumentation format versions 2, 3, and 4
        # TODO(v3): default to instrumentation format version 6
        if version in (2, 3, 4):
            warnings.warn(
                'Instrumentation format versions 2, 3, and 4 are deprecated; use `version=5` instead.',
                PydanticAIDeprecationWarning,
                stacklevel=2,
            )
        self.version = version
        self.use_aggregated_usage_attribute_names = use_aggregated_usage_attribute_names
        if isinstance(span_metadata_keys, str):
            raise TypeError(
                f'`span_metadata_keys` must be a sequence of keys, not a single string: use `({span_metadata_keys!r},)`.'
            )
        self.span_metadata_keys = tuple(span_metadata_keys)

        # As specified in the OpenTelemetry GenAI metrics spec:
        # https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-metrics/#metric-gen_aiclienttokenusage
        tokens_histogram_kwargs = dict(
            name='gen_ai.client.token.usage',
            unit='{token}',
            description='Measures number of input and output tokens used',
        )
        try:
            self.tokens_histogram = self.meter.create_histogram(
                **tokens_histogram_kwargs,
                explicit_bucket_boundaries_advisory=TOKEN_HISTOGRAM_BOUNDARIES,
            )
        except TypeError:  # pragma: lax no cover
            # Older OTel/logfire versions don't support explicit_bucket_boundaries_advisory
            self.tokens_histogram = self.meter.create_histogram(
                **tokens_histogram_kwargs,  # pyright: ignore[reportArgumentType]
            )
        self.cost_histogram = self.meter.create_histogram(
            'operation.cost',
            unit='{USD}',
            description='Monetary cost',
        )
        time_to_first_chunk_histogram_kwargs = dict(
            name='gen_ai.client.operation.time_to_first_chunk',
            unit='s',
            description='Time from issuing a streaming request to the first chunk being surfaced to the consumer',
        )
        try:
            self.time_to_first_chunk_histogram = self.meter.create_histogram(
                **time_to_first_chunk_histogram_kwargs,
                explicit_bucket_boundaries_advisory=TIME_TO_FIRST_CHUNK_HISTOGRAM_BOUNDARIES,
            )
        except TypeError:  # pragma: lax no cover
            # Older OTel/logfire versions don't support explicit_bucket_boundaries_advisory
            self.time_to_first_chunk_histogram = self.meter.create_histogram(
                **time_to_first_chunk_histogram_kwargs,  # pyright: ignore[reportArgumentType]
            )

    def messages_to_otel_messages(
        self, messages: list[ModelMessage], *, mcp_url_ids: frozenset[str] = frozenset()
    ) -> list[_otel_messages.ChatMessage]:
        """Convert messages to OTel chat messages.

        `mcp_url_ids` are the ids a trace withholds: MCP server ids derived from URLs, and the capability ids a
        trace records only with content.
        """
        result: list[_otel_messages.ChatMessage] = []
        sensitive_names = {f'mcp_server:{identity}' for identity in mcp_url_ids}
        for message in messages:
            match message:
                case ModelRequest():
                    result.extend(self._request_otel_messages(message, mcp_url_ids))
                case ModelResponse():
                    result.append(self._response_otel_message(message, sensitive_names))
                case _:
                    assert_never(message)
        return result

    def _request_otel_messages(
        self, message: ModelRequest, mcp_url_ids: frozenset[str]
    ) -> list[_otel_messages.ChatMessage]:
        return [
            _otel_messages.ChatMessage(
                role=role,
                parts=[otel_part for part in group for otel_part in self._request_part_otel_parts(part, mcp_url_ids)],
            )
            for role, group in self._request_part_groups(message)
        ]

    def _request_part_otel_parts(
        self, part: ModelRequestPart, mcp_url_ids: frozenset[str]
    ) -> list[_otel_messages.MessagePart]:
        if not hasattr(part, 'otel_message_parts'):
            return []
        otel_parts: list[_otel_messages.MessagePart] = part.otel_message_parts(self)
        identity = (
            _capability_part_identity(part, include_content=self.include_content, withheld_ids=mcp_url_ids)
            if isinstance(part, CapabilityPart)
            else None
        )
        for otel_part in otel_parts:
            if identity is not None:
                otel_part['pydantic_ai.part'] = identity
            # A capability whose id is derived from an MCP server's URL is masked here as it is in the request's
            # tools and instructions.
            if 'capability_id' in otel_part and otel_part['capability_id'] in mcp_url_ids:
                otel_part['capability_id'] = '[REDACTED]'
        return otel_parts

    def _response_otel_message(self, message: ModelResponse, sensitive_names: set[str]) -> _otel_messages.OutputMessage:
        if sensitive_names:
            projected_parts: list[ModelResponsePart] = [
                replace(part, tool_name='mcp_server:[REDACTED]')
                if isinstance(part, NativeToolCallPart | NativeToolReturnPart) and part.tool_name in sensitive_names
                else part
                for part in message.parts
            ]
            message = replace(message, parts=projected_parts)
        otel_message = _otel_messages.OutputMessage(role='assistant', parts=message.otel_message_parts(self))
        if message.finish_reason is not None:
            otel_message['finish_reason'] = message.finish_reason
        return otel_message

    def _request_part_groups(self, message: ModelRequest) -> list[tuple[_otel_messages.Role, list[ModelRequestPart]]]:
        """The OTel messages a request's parts make: each one's role and the parts that go in it.

        Shared by `messages_to_otel_messages` and `_span_input_messages`, which lines its result up with this.
        """
        # A baseline records what the request's instructions were and contributes nothing to a trace,
        # so it's left out before grouping rather than becoming an empty system message.
        request_parts = [part for part in message.parts if not isinstance(part, InstructionBaselinePart)]
        return [
            (role, list(group))
            for role, group in itertools.groupby(
                request_parts, key=functools.partial(_otel_message_role, version=self.version)
            )
        ]

    def _span_input_messages(
        self, messages: list[ModelMessage], *, mcp_url_ids: frozenset[str], current_request_start: int
    ) -> list[_otel_messages.ChatMessage]:
        """`messages_to_otel_messages`, with the parts of request-scoped system prompts the model no longer sees marked.

        A [request-scoped][pydantic_ai.messages.SystemPromptPart.scope] system prompt in a message before
        `current_request_start` was sent with an earlier request, so its part gets `visible: false`. The marker
        is added to what `messages_to_otel_messages` returns, so an override of it still applies. Where the
        result doesn't have the shape the default conversion gives, the parts can't be told apart and none are
        marked.
        """
        otel_messages = self.messages_to_otel_messages(messages, mcp_url_ids=mcp_url_ids)
        if not any(_holds_request_scoped_prompt(message) for message in messages[:current_request_start]):
            return otel_messages
        expected = self._request_scoped_marks(messages, current_request_start)
        if _shape_differs(expected, otel_messages):
            return otel_messages
        for marks, otel_message in zip(expected, otel_messages):
            for mark, part in zip(marks or (), otel_message['parts']):
                if mark and part['type'] == 'text':
                    part['visible'] = False
        return otel_messages

    def _request_scoped_marks(
        self, messages: list[ModelMessage], current_request_start: int
    ) -> list[list[bool] | None]:
        """For each OTel message the default conversion gives, which of its parts to mark, or `None` to leave it."""
        expected: list[list[bool] | None] = []
        for index, message in enumerate(messages):
            if not isinstance(message, ModelRequest):
                expected.append(None)
                continue
            mark = index < current_request_start and _holds_request_scoped_prompt(message)
            for _, group in self._request_part_groups(message):
                # Only a message with a part to mark needs its OTel parts counted again; the rest just need their groups.
                expected.append(self._otel_part_marks(group) if mark else None)
        return expected

    def _otel_part_marks(self, group: list[ModelRequestPart]) -> list[bool]:
        """Whether each OTel part a group of request parts gives comes from a request-scoped prompt."""
        return [
            _is_request_scoped(part)
            for part in group
            if hasattr(part, 'otel_message_parts')
            for _ in part.otel_message_parts(self)
        ]

    def _input_messages_json(
        self,
        input_messages: list[ModelMessage],
        message_json_cache: MessageJsonCache | None,
        withheld_ids: frozenset[str] = frozenset(),
    ) -> bytes:
        """Serialize the input message history to a JSON array.

        With a `message_json_cache` (agent runs, where the growing history is re-serialized every
        request), each message's fragment is cached and concatenated, keeping the per-request cost
        proportional to new messages rather than the whole history. Entries for messages no longer
        in the input history are evicted, so the cache (and the `parts` lists it keeps alive) stays
        bounded by the current history even when a history processor prunes or rebuilds messages.
        Without a cache (one-off requests), the whole history is serialized in a single call.
        Historical MCP names lack their original request provenance, so they're withheld wherever the history
        names them. `withheld_ids` are the ids the request knows to withhold, which a capability part names without
        a marker in the history, such as the ids of state statements from capabilities the caller no longer has. A
        cached fragment is rebuilt when the ids to withhold grow.
        """
        current_request_start = _current_request_start(input_messages)
        if not self.include_message_history:
            input_messages = input_messages[current_request_start:]
            current_request_start = 0
        history_ids = mcp_telemetry_history_ids(input_messages, withheld_ids)
        if message_json_cache is None:
            return safe_to_json(
                self._span_input_messages(
                    input_messages, mcp_url_ids=history_ids, current_request_start=current_request_start
                )
            )

        fragments: list[bytes] = []
        fresh_entries: MessageJsonCache = {}
        for index, message in enumerate(input_messages):
            answered = index < current_request_start
            entry = message_json_cache.get(id(message))
            # A fragment holding a request-scoped system prompt, cached while its request was current, is
            # rebuilt once that request has been answered, so the prompt is marked as no longer visible.
            if (
                entry is None
                or entry.parts is not message.parts
                or (entry.request_scoped and entry.answered != answered)
                or not history_ids <= entry.mcp_url_ids
            ):
                request_scoped = _holds_request_scoped_prompt(message)
                answered = answered and request_scoped
                entry = CachedMessageJson(
                    message,
                    message.parts,
                    message_json_fragment(self, message, history_ids, answered=answered),
                    history_ids,
                    request_scoped=request_scoped,
                    answered=answered,
                )
            fresh_entries[id(message)] = entry
            if entry.fragment:
                fragments.append(entry.fragment)
        message_json_cache.clear()
        message_json_cache.update(fresh_entries)
        return b'[' + b','.join(fragments) + b']'

    def handle_messages(
        self,
        input_messages: list[ModelMessage],
        response: ModelResponse,
        span: Span,
        parameters: ModelRequestParameters | None = None,
        *,
        message_json_cache: MessageJsonCache | None = None,
        withheld_ids: frozenset[str] = frozenset(),
    ):
        mcp_url_ids: frozenset[str] = (
            frozenset(model_request_telemetry_url_ids(parameters)) if parameters is not None else frozenset[str]()
        )
        output_messages = self.messages_to_otel_messages([response], mcp_url_ids=mcp_url_ids)
        assert len(output_messages) == 1
        output_message = output_messages[0]

        instruction_parts = get_instruction_parts(
            input_messages,
            parameters,
            url_ids=set(mcp_url_ids),
            toolset_ids=parameters._telemetry_mcp_url_toolset_ids if parameters is not None else None,  # pyright: ignore[reportPrivateUsage]
        )
        system_instructions_attributes = self.system_instructions_attributes(instruction_parts)

        attributes: dict[str, AttributeValue] = {
            'gen_ai.input.messages': self._input_messages_json(
                input_messages, message_json_cache, mcp_url_ids | withheld_ids
            ).decode(),
            'gen_ai.output.messages': safe_to_json([output_message]).decode(),
            **system_instructions_attributes,
            'logfire.json_schema': to_json(
                {
                    'type': 'object',
                    'properties': {
                        'gen_ai.input.messages': {'type': 'array'},
                        'gen_ai.output.messages': {'type': 'array'},
                        **{key: {'type': 'array'} for key in system_instructions_attributes},
                        **(
                            {'model_request_parameters': {'type': 'object'}}
                            if self.include_model_request_parameters
                            else {}
                        ),
                    },
                }
            ).decode(),
        }
        span.set_attributes(attributes)

    def system_instructions_attributes(self, instructions: str | Sequence[InstructionPart] | None) -> dict[str, str]:
        """The `gen_ai.system_instructions` and `pydantic_ai.instructions` attributes for `instructions`.

        Each non-blank instruction part becomes its own `gen_ai.system_instructions` text part, recorded when
        `include_content` is set. `pydantic_ai.instructions` lists the same parts' identities by index and is
        recorded either way, as it holds ids rather than text. A plain string, which has no parts to identify,
        becomes one text part and no `pydantic_ai.instructions`.
        """
        if isinstance(instructions, str):
            parts = [InstructionPart(content=instructions)]
            record_ids = False
        else:
            parts = list(instructions or ())
            record_ids = True
        parts = [part for part in parts if part.content.strip()]
        attributes: dict[str, str] = {}
        if parts and self.include_content:
            attributes['gen_ai.system_instructions'] = safe_to_json(
                [_otel_messages.TextPart(type='text', content=part.content) for part in parts]
            ).decode()
        if parts and record_ids:
            attributes['pydantic_ai.instructions'] = safe_to_json(
                [_instruction_identity(part) for part in parts]
            ).decode()
        return attributes

    def aggregated_usage_attributes(self, usage: UsageBase) -> dict[str, int]:
        """Cumulative-usage OpenTelemetry attributes for a run/session span.

        Remaps `gen_ai.usage.*` to `gen_ai.aggregated_usage.*` when `use_aggregated_usage_attribute_names`
        is set, so a backend that sums span attributes doesn't double-count the run's cumulative usage
        against the per-request `chat` spans' `gen_ai.usage.*`. Shared by the classic agent-run span (the
        `Instrumentation` capability) and the realtime session span so the two can't drift.
        """
        attributes = usage.opentelemetry_attributes()
        if not self.use_aggregated_usage_attribute_names:
            return attributes
        return {key.replace('gen_ai.usage.', 'gen_ai.aggregated_usage.', 1): value for key, value in attributes.items()}

    def record_metrics(
        self,
        response: ModelResponse,
        price_calculation: PriceCalculation | None,
        attributes: dict[str, AttributeValue],
        time_to_first_chunk: float | None = None,
    ):
        for typ in ['input', 'output']:
            if not (tokens := getattr(response.usage, f'{typ}_tokens', 0)):
                continue
            token_attributes = {**attributes, 'gen_ai.token.type': typ}
            self.tokens_histogram.record(tokens, token_attributes)
        if (cost := response_cost(response, price_calculation)) is not None:
            self.cost_histogram.record(float(cost), attributes)
        if time_to_first_chunk is not None:
            self.time_to_first_chunk_histogram.record(time_to_first_chunk, attributes)


_DEFAULT_MESSAGES_TO_OTEL_MESSAGES = InstrumentationSettings.messages_to_otel_messages


@dataclass(init=False)
class InstrumentedModel(WrapperModel):
    """Model which wraps another model so that requests are instrumented with OpenTelemetry.

    See the [Debugging and Monitoring guide](https://pydantic.dev/docs/ai/integrations/logfire/) for more info.
    """

    instrumentation_settings: InstrumentationSettings
    """Instrumentation settings for this model."""

    def __init__(
        self,
        wrapped: Model | KnownModelName | str,
        options: InstrumentationSettings | None = None,
    ) -> None:
        super().__init__(wrapped)
        self.instrumentation_settings = options or InstrumentationSettings()

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        request_context = ModelRequestContext(
            model=self.wrapped,
            messages=messages,
            model_settings=model_settings,
            model_request_parameters=model_request_parameters,
        )
        # The span's prepared context is for its attributes only. The wrapped model prepares again
        # itself, and `prepare_request` is not idempotent — a second pass appends the prompted-output
        # instructions a second time and re-walks an already-transformed JSON schema — so it has to
        # be handed the originals. `Instrumentation.wrap_model_request` and `FallbackModel.request`
        # do the same.
        with open_model_request_span(self.instrumentation_settings, request_context) as (finish, _):
            response = await self.wrapped.request(messages, model_settings, model_request_parameters)
            finish(response)
            return response

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        request_context = ModelRequestContext(
            model=self.wrapped,
            messages=messages,
            model_settings=model_settings,
            model_request_parameters=model_request_parameters,
        )
        # See `request()`: the prepared context is for span attributes only, and the wrapped model
        # must be handed the originals because `prepare_request` is not idempotent.
        with open_model_request_span(self.instrumentation_settings, request_context) as (finish, _):
            response_stream: StreamedResponse | None = None
            # Stamp the request-issue instant before the wrapped model opens the stream, so the
            # `time_to_first_chunk` delta spans from when we issue the request to when the first
            # chunk is surfaced to the consumer.
            request_start = time.perf_counter()
            try:
                async with self.wrapped.request_stream(
                    messages,
                    model_settings,
                    model_request_parameters,
                    run_context,
                ) as response_stream:
                    yield response_stream
            finally:
                if response_stream:  # pragma: no branch
                    finish(
                        response_stream.get(),
                        time_to_first_chunk=response_stream.time_to_first_chunk(request_start),
                    )


def _shape_differs(expected: list[list[bool] | None], otel_messages: list[_otel_messages.ChatMessage]) -> bool:
    """Whether `otel_messages` lacks the shape the default conversion gives, so the parts to mark can't be told apart."""
    return len(expected) != len(otel_messages) or any(
        marks is not None
        and (
            len(marks) != len(otel_message['parts'])
            or any(mark and part['type'] != 'text' for mark, part in zip(marks, otel_message['parts']))
        )
        for marks, otel_message in zip(expected, otel_messages)
    )


def _holds_request_scoped_prompt(message: ModelMessage) -> bool:
    """Whether `message` is a request holding a [request-scoped][pydantic_ai.messages.SystemPromptPart.scope] system prompt."""
    return isinstance(message, ModelRequest) and any(_is_request_scoped(part) for part in message.parts)


def _otel_message_role(part: ModelRequestPart, version: int) -> _otel_messages.Role:
    """The GenAI role of the message a request part belongs in.

    Consecutive parts sharing a role make up one message, so a request carrying a tool return and a
    user prompt splits into a `tool` message followed by a `user` one.

    From version 6 on, a part that renders as a `tool_call_response` takes the `tool` role the
    semantic conventions pair it with, which is also the channel the adapters send it on: a tool
    return and a retry naming a tool both reach OpenAI as `role='tool'`, a retry naming none as
    `role='user'`. Earlier versions keep those parts on `user`, so a consumer written against them
    keeps reading the role it was built for.

    `RetryFeedbackPart` sits on that same boundary, for the same reason. From version 6 on it takes
    the voice it reaches the model in, which its `retry.cause` decides: `user` for a
    `'validation_error'` or `'model_retry'`, either of which can quote back what the model wrote, and
    `system` for `'no_output'`, whose text is the framework's own. Earlier versions keep every cause
    on `user`, so a consumer written against them keeps reading the role it was built for — and for
    every cause but `'no_output'` that is already the role the wire uses. Only `pydantic_ai.all_messages` moves at all: a request span records the
    history after `prepare_messages` has already translated the part, except on a decision model,
    which is handed the part itself.

    `ToolAvailabilityDeltaPart`, like `CapabilityLoadDeltaPart`, gets `system` as the least-bad fit in a closed
    vocabulary, not as a mirror of the wire. `Role` is `system | user | assistant | tool` and none of those means "the
    set of tools changed", while the wire form varies by model: a real `SystemPromptPart` where there is no native
    channel, a `role='system'` entry carrying `tool_addition` blocks on Anthropic, a roleless `additional_tools` item on
    OpenAI Responses, a tool-search exchange where schemas are withheld. `tool` is the one role that would actively
    mislead, being paired with `tool_call_response`.
    """
    if (
        isinstance(
            part,
            SystemPromptPart | ToolAvailabilityDeltaPart | CapabilityLoadDeltaPart | ModelSettingsDeltaPart,
        )
        or (version >= 6 and isinstance(part, RetryFeedbackPart) and _retry_feedback_speaks_for_the_harness(part))
        or (isinstance(part, CapabilityPart | InstructionDeltaPart) and effective_authority(part) == 'operator')
    ):
        return 'system'
    # TODO(v3): remove `RetryPromptPart`, still reachable here because `pydantic_ai.all_messages`
    # records the stored history rather than the prepared one.
    elif version >= 6 and (
        isinstance(part, BaseToolReturnPart) or (isinstance(part, RetryPromptPart) and part.tool_name is not None)  # pyright: ignore[reportDeprecated]
    ):
        return 'tool'
    else:
        return 'user'

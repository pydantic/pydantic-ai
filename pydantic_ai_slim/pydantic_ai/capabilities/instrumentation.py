"""Instrumentation capability for OpenTelemetry/Logfire tracing of agent runs."""

from __future__ import annotations

import warnings
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from types import MethodType
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from opentelemetry.baggage import set_baggage as _otel_set_baggage
from opentelemetry.context import Context, attach as _otel_attach, detach as _otel_detach
from opentelemetry.trace import StatusCode, get_current_span
from pydantic import JsonValue
from pydantic_core import ValidationError, from_json, to_json

from pydantic_ai import _usage_attribution
from pydantic_ai._cache_health import CacheHealthDetector, CollapseReason, ConversationCacheMarkStore
from pydantic_ai._durable_replay import start_as_current_span
from pydantic_ai._instrumentation import (
    AGENT_NAME_BAGGAGE_KEY,
    CONVERSATION_ID_BAGGAGE_KEY,
    DEFAULT_INSTRUMENTATION_VERSION,
    RUN_ID_BAGGAGE_KEY,
    InstrumentationNames,
    MessageJsonCache,
    get_agent_run_baggage_attributes,
    get_instruction_parts,
    get_instructions,
    has_stale_message_json,
    mcp_telemetry_history_ids,
    mcp_telemetry_url_ids,
    mcp_telemetry_url_toolset_ids,
    model_request_telemetry_url_ids,
    model_response_span_capture,
    open_model_request_span,
    record_approval_decision,
    record_exception as _record_exception,
    record_uncaught_errors as _record_uncaught_errors,
    redact_binary_content,
    root_conversation_attributes,
    run_metadata_span_attributes,
    safe_to_json,
    serialize_any,
    tool_result_otel_value,
    track_top_level_conversation,
)
from pydantic_ai._output import build_retried_tool_return
from pydantic_ai._telemetry import bind_run_span, bind_tool_call_span
from pydantic_ai._utils import UNSET, Unset
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    MessageHistoryMutatedWarning,
    ModelRetry,
    SkipToolExecution,
    ToolFailedError,
    ToolRetryError,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    RetryFeedbackCause,
    RetryInfo,
    ToolCallPart,
    ToolRetryCause,
    ToolReturnPart,
    tool_return_ta,
)
from pydantic_ai.models._continuation import observe_continuation_segments
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage, RunUsage

from .abstract import (
    _VALIDATED_ARGS_HOOKS,  # pyright: ignore[reportPrivateUsage]
    AbstractCapability,
    CapabilityOrdering,
    RawToolArgs,
    ValidatedToolArgs,
    WrapModelRequestHandler,
    WrapOutputProcessHandler,
    WrapRunHandler,
    WrapToolExecuteHandler,
    _overrides_any,  # pyright: ignore[reportPrivateUsage]
)


def _usage_response(request_context: ModelRequestContext) -> ModelResponse | None:
    """Represent the usage committed at the provider boundary without changing semantic output.

    A response a hook rejected to make another attempt is left out: its failed attempt's span reports it.
    """
    responses = request_context._unrejected_usage_responses  # pyright: ignore[reportPrivateUsage]
    if not responses:
        return None
    usage = RequestUsage()
    for response in responses:
        usage.incr(response.usage)  # usage-attribution: a local sum for the `chat` span, not run usage
    return replace(responses[-1], usage=usage)


if TYPE_CHECKING:
    from opentelemetry.trace import Span

    from pydantic_ai._run_context import RunContext
    from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
    from pydantic_ai.models.instrumented import InstrumentationSettings
    from pydantic_ai.output import OutputContext
    from pydantic_ai.run import AgentRunResult
    from pydantic_ai.tools import AgentDepsT


_CACHE_COLLAPSE_EVENT_REASONS: frozenset[CollapseReason] = frozenset({'unexpected'})
"""Only a collapse while the retention window should still have been active emits the span event."""

_conversation_cache_marks = ConversationCacheMarkStore()
"""Process-wide, because the `Instrumentation` capability can't carry the marks across runs: the one
`Agent(instrument=...)` and `Agent.instrument_all()` inject is built afresh for every run."""


def _agent_run_baggage(agent_name: str, ctx: RunContext[Any]) -> Context:
    """Return the OTel context to run an agent in.

    It holds the agent name, run ID and conversation ID as baggage, so the model request and tool
    spans started inside the run can copy them as attributes.
    """
    otel_ctx = _otel_set_baggage(AGENT_NAME_BAGGAGE_KEY, agent_name)
    otel_ctx = _otel_set_baggage(RUN_ID_BAGGAGE_KEY, ctx.run_id or '', context=otel_ctx)
    return _otel_set_baggage(CONVERSATION_ID_BAGGAGE_KEY, ctx.conversation_id or '', context=otel_ctx)


def _default_settings() -> InstrumentationSettings:
    """Lazy import to avoid loading the OTel SDK eagerly at module import time."""
    from pydantic_ai.models.instrumented import InstrumentationSettings

    return InstrumentationSettings()


def _run_otel_messages(
    settings: InstrumentationSettings,
    message_history: list[ModelMessage],
    new_messages: list[ModelMessage],
    mcp_url_ids: frozenset[str],
) -> tuple[str, int]:
    """The run's history as OTel messages JSON, and the index of the first entry from `new_messages`, which end it.

    The index counts OTel entries, not `ModelMessage`s: a request makes one entry per role.
    """
    from pydantic_ai.models.instrumented import (
        _DEFAULT_MESSAGES_TO_OTEL_MESSAGES,  # pyright: ignore[reportPrivateUsage]
    )

    convert = settings.messages_to_otel_messages
    if isinstance(convert, MethodType) and convert.__func__ is _DEFAULT_MESSAGES_TO_OTEL_MESSAGES:
        # The built-in conversion converts each message on its own, so the history can be converted in two
        # pieces, converting each message once.
        old = convert(message_history[: len(message_history) - len(new_messages)], mcp_url_ids=mcp_url_ids)
        return safe_to_json([*old, *convert(list(new_messages), mcp_url_ids=mcp_url_ids)]).decode(), len(old)
    otel_messages = convert(list(message_history), mcp_url_ids=mcp_url_ids)
    all_messages = safe_to_json(otel_messages).decode()
    return all_messages, len(otel_messages) - len(convert(list(new_messages), mcp_url_ids=mcp_url_ids))


@dataclass
class Instrumentation(AbstractCapability[Any]):
    """Capability that instruments agent runs with OpenTelemetry/Logfire tracing.

    When added to an agent via `capabilities=[Instrumentation(...)]`, this capability
    creates OpenTelemetry spans for the agent run, model requests, and tool executions.

    Other capabilities can add attributes to these spans using the OpenTelemetry API
    (`opentelemetry.trace.get_current_span().set_attribute(key, value)`).

    Prompt-cache health is recorded on model-request spans using the
    `pydantic_ai.cache.hit_ratio`, `pydantic_ai.cache.established_tokens`,
    `pydantic_ai.cache.collapsed`, `pydantic_ai.cache.missed_tokens`, and
    `pydantic_ai.cache.collapse_reason` attributes. Collapses are classified as
    `unexpected`, `ttl_expired`, `compacted`, `unknown`, or `unreported`; only `unexpected` collapses
    emit a `pydantic_ai.cache.collapse` span event, so the event means the cacheable
    prefix moved while it should still have been warm. A sustained collapse emits the event
    once, until a healthy read-back re-stabilizes the cache. The established prefix is tracked
    per conversation and per provider, endpoint, and model, so the first request of a run that
    continues a conversation is judged against what the previous run cached. A request long enough
    to cache on a model that needs prompt caching configured, but has none configured, sets
    `pydantic_ai.cache.not_enabled` and emits a `pydantic_ai.cache.not_enabled` span event, once per
    conversation. An Anthropic request with cache breakpoints records the ones it asked for and the ones that
    fit the provider's limit as `pydantic_ai.cache.requested_breakpoints` and
    `pydantic_ai.cache.applied_breakpoints`, as paths into the request as sent to Anthropic (after consecutive
    request parts are merged into one message), not into the message history.
    """

    _safe_at_runtime: ClassVar[bool] = True
    """Workflow-side only — no toolsets, native tools, or model wrapping introduced — so safe
    to attach per-run even when a durability capability is bound. Internal flag read by the
    bundled durable-execution integrations.
    """

    settings: InstrumentationSettings = field(default_factory=lambda: _default_settings())
    """OTel/Logfire instrumentation settings. Defaults to `InstrumentationSettings()`,
    which uses the global `TracerProvider` (typically configured by `logfire.configure()`)."""

    # Per-run state (set in `for_run`, mutated by `wrap_model_request`). `for_run`
    # returns a shallow copy via `replace(self)` for per-run isolation. These fields
    # are updated as the run progresses and assume sequential model requests within
    # a run — if the agent loop ever issues concurrent model requests, accesses to
    # these fields would race.
    _agent_name: str = field(default='agent', repr=False, init=False)
    _run_start: int = field(default=0, repr=False, init=False)
    """How many messages the run's history held when it started."""
    _run_usage: RunUsage = field(default_factory=RunUsage, repr=False, init=False)
    """Usage this run recorded while its span was open, credited by `_usage_attribution`.

    A nested run's `accumulate` replaces the active accumulator for the length of its own span, so
    what a delegate records is the delegate's; this holds only what this run recorded itself.
    """
    _last_messages: list[ModelMessage] | None = field(default=None, repr=False, init=False)
    _last_added_messages: list[ModelMessage] = field(default_factory=list[ModelMessage], repr=False, init=False)
    """The messages this run had added when it sent `_last_messages`, including any a capability left out of it."""
    _last_model_request_parameters: ModelRequestParameters | None = field(default=None, repr=False, init=False)
    _last_formatted_instructions: str | None | Unset = field(default=UNSET, repr=False, init=False)
    """Last formatted instructions sent to the model, or `UNSET` before the first request."""
    _variable_instructions: bool = field(default=False, repr=False, init=False)
    """Whether agent-level instructions varied across requests in this run."""

    _: KW_ONLY

    id: str | None = 'instrumentation'
    """One-off: an agent has a single instrumentation configuration, so the id is fixed by default.

    Two of them resolve to one via [`combine`][pydantic_ai.capabilities.AbstractCapability.combine],
    which keeps the last. Pass a distinct `id` to keep both, or `id=None` for derived ids.
    """
    _message_json_cache: MessageJsonCache = field(default_factory=MessageJsonCache, repr=False, init=False)
    """Per-run cache of input messages' serialized OTel JSON fragments (see `MessageJsonCache`).
    `for_run`'s `replace(self)` re-runs the factory, so each run starts with an empty cache
    that's discarded when the run ends."""
    _cache_health: CacheHealthDetector = field(
        default_factory=lambda: CacheHealthDetector(
            _conversation_cache_marks, None, None, alert_on=_CACHE_COLLAPSE_EVENT_REASONS
        ),
        repr=False,
        init=False,
    )
    """Judges this run's responses against its conversation's cache marks, shared with its other runs."""
    # Resolved once from `self.settings.version` in `__post_init__` and preserved across
    # `dataclasses.replace` calls in `for_run` (which only touches init=True fields).
    _instrumentation_names: InstrumentationNames = field(
        default_factory=lambda: InstrumentationNames.for_version(DEFAULT_INSTRUMENTATION_VERSION),
        repr=False,
        init=False,
    )

    def __post_init__(self) -> None:
        self._instrumentation_names = InstrumentationNames.for_version(self.settings.version)

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost')

    @property
    def _can_change_executed_args(self) -> bool:
        # Its own `wrap_tool_execute` only observes the call.
        return type(self).before_tool_execute is not AbstractCapability.before_tool_execute or (
            type(self).wrap_tool_execute is not Instrumentation.wrap_tool_execute
        )

    @property
    def _can_change_validated_args(self) -> bool:
        # Its own `on_tool_validate_error` re-raises.
        return _overrides_any(self, AbstractCapability, _VALIDATED_ARGS_HOOKS[:3]) or (
            type(self).on_tool_validate_error is not Instrumentation.on_tool_validate_error
        )

    def _realtime_uncalled_hooks(self) -> tuple[str, ...]:
        # A realtime session builds its own session and response spans from these settings.
        # Measured against this class, so a subclass that adds its own hooks still warns.
        return self._realtime_uncalled_hooks_overriding(Instrumentation)

    @classmethod
    def from_spec(
        cls,
        *,
        include_binary_content: bool = True,
        include_content: bool = True,
        include_model_request_parameters: bool = True,
        include_message_history: bool = True,
        version: Literal[2, 3, 4, 5, 6] = DEFAULT_INSTRUMENTATION_VERSION,
        use_aggregated_usage_attribute_names: bool = True,
        span_metadata_keys: Sequence[str] = (),
    ) -> Instrumentation:
        """Build an `Instrumentation` capability from a YAML/JSON spec.

        Accepts every serializable
        [`InstrumentationSettings`][pydantic_ai.models.instrumented.InstrumentationSettings]
        option. The OTel `tracer_provider` and `meter_provider` fields can't be expressed in YAML
        and default to the global providers (typically configured via `logfire.configure()`).

        `id` is deliberately not accepted. An agent has one instrumentation configuration -- which
        is what the class-level default `id` says -- so there is nothing for a spec to name, and two
        `Instrumentation` capabilities resolve to one rather than colliding.

        YAML form:

            capabilities:
              - Instrumentation: {}                # default settings
              - Instrumentation:
                  version: 2
                  include_content: false
        """
        from pydantic_ai.models.instrumented import InstrumentationSettings

        return cls(
            settings=InstrumentationSettings(
                include_binary_content=include_binary_content,
                include_content=include_content,
                include_model_request_parameters=include_model_request_parameters,
                include_message_history=include_message_history,
                version=version,
                use_aggregated_usage_attribute_names=use_aggregated_usage_attribute_names,
                span_metadata_keys=span_metadata_keys,
            ),
        )

    async def for_run(self, ctx: RunContext[Any]) -> Instrumentation:
        """Return a fresh copy for per-run state isolation."""
        inst = replace(self)
        inst._agent_name = (ctx.agent.name if ctx.agent else None) or 'agent'
        inst._run_start = len(ctx.messages)
        # Usage this run's span is accountable for, credited by `_usage_attribution` for as long as
        # the span is open in `wrap_run`; see `_run_span_end_attributes`.
        inst._run_usage = RunUsage()
        inst._cache_health = CacheHealthDetector(
            _conversation_cache_marks, ctx.conversation_id, ctx.run_id, alert_on=_CACHE_COLLAPSE_EVENT_REASONS
        )
        return inst

    # ------------------------------------------------------------------
    # wrap_run — agent run span
    # ------------------------------------------------------------------

    async def wrap_run(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        handler: WrapRunHandler,
    ) -> AgentRunResult[Any]:
        # `RealtimeSession` owns its session and per-response spans; a second run span here would
        # duplicate the session's canonical `invoke_agent` span. See the capability-owned span
        # direction documented in `realtime/_session.py`.
        if ctx.realtime:
            return await handler()

        settings = self.settings
        names = self._instrumentation_names
        agent_name = self._agent_name

        span_attributes: dict[str, Any] = {
            'model_name': ctx.model.model_name if ctx.model else 'no-model',
            'agent_name': agent_name,
            'gen_ai.agent.name': agent_name,
            'gen_ai.agent.call.id': ctx.run_id or '',
            'gen_ai.conversation.id': ctx.conversation_id or '',
            'gen_ai.operation.name': 'invoke_agent',
            'logfire.msg': f'{agent_name} run',
        }
        span_attributes.update(root_conversation_attributes(ctx.conversation_id))
        span_attributes.update(run_metadata_span_attributes(settings, ctx.metadata))

        if (workspace_ref := ctx.workspace.ref) is not None:
            span_attributes['pydantic_ai.workspace.provider'] = workspace_ref.provider
            span_attributes['pydantic_ai.workspace.id'] = workspace_ref.id

        if ctx.agent is not None:  # pragma: no branch
            rendered = ctx.agent.render_description(ctx.deps)
            if rendered is not None:
                span_attributes['gen_ai.agent.description'] = rendered

        with (
            # Entered before the span starts, so the span can't take the attribute from baggage.
            track_top_level_conversation(ctx.conversation_id),
            start_as_current_span(
                settings.tracer,
                names.get_agent_run_span_name(agent_name),
                attributes=span_attributes,
                record_exception=False,
                set_status_on_exception=False,
            ) as span,
            _record_uncaught_errors(span, include_content=settings.include_content),
            # Entered with the span and exited with it, so `_run_usage` ends up holding exactly
            # the usage this run recorded — nested runs report their own on their own spans.
            _usage_attribution.accumulate(self._run_usage),
            # The contexts the run builds from here on store the span, so it travels with them.
            bind_run_span(span, run_id=ctx.run_id),
        ):
            token = _otel_attach(_agent_run_baggage(agent_name, ctx))
            result: AgentRunResult[Any] | None = None
            try:
                result = await handler()

                if settings.include_content and span.is_recording():
                    span.set_attribute(
                        'final_result',
                        (
                            result.output
                            if isinstance(result.output, str)
                            else safe_to_json(serialize_any(redact_binary_content(result.output, settings))).decode()
                        ),
                    )

                return result
            finally:
                _otel_detach(token)
                if self._finish_run_span(span, ctx, result):
                    warnings.warn(
                        'In-place mutation of messages already in the history was detected during this run: '
                        "the `gen_ai.input.messages` attribute recorded on the run's model request spans may "
                        'not match the messages actually sent to the model. Mutating history messages in '
                        'place is not supported; build new message or part objects instead, e.g. via a '
                        'history processor.',
                        MessageHistoryMutatedWarning,
                    )

    def _finish_run_span(self, span: Span, ctx: RunContext[Any], result: AgentRunResult[Any] | None) -> bool:
        """Record the end of the run on its span, from `wrap_run`'s `finally`; `result` is `None` when the run errored.

        Returns whether `wrap_run` should warn that the run mutated messages already in its history in place.
        """
        if not span.is_recording():
            return False
        # A lazy sandbox may acquire its ref only after the span starts.
        if (workspace_ref := ctx.workspace.ref) is not None:
            span.set_attribute('pydantic_ai.workspace.provider', workspace_ref.provider)
            span.set_attribute('pydantic_ai.workspace.id', workspace_ref.id)
        # Get current messages and metadata from the result (which holds the up-to-date state).
        # ctx.messages/ctx.metadata may be stale because the run state is mutated during execution.
        if result is not None:
            message_history = result.all_messages()
            new_messages = result.new_messages()
            metadata = result.metadata
        else:
            # On error, use the last messages seen during model requests.
            message_history = self._last_messages or ctx.messages
            new_messages = None
            metadata = ctx.metadata
        span.set_attributes(self._run_span_end_attributes(ctx, message_history, new_messages, metadata))
        # One O(history) pass per run: turn any silent staleness the per-request
        # fragment cache may have recorded into a loud signal. Skipped when the run
        # errored: with warnings configured as errors, warning in the `finally`
        # would displace the propagating run exception.
        return (
            result is not None
            and bool(self._message_json_cache)
            and has_stale_message_json(self.settings, message_history, self._message_json_cache)
        )

    def _run_span_end_attributes(
        self,
        ctx: RunContext[Any],
        message_history: list[ModelMessage],
        new_messages: list[ModelMessage] | None,
        metadata: dict[str, Any] | None,
    ) -> dict[str, str | int | float | bool]:
        """Compute the end-of-run span attributes.

        `new_messages` is the messages a successful run added, which end `message_history`, or `None`
        when the run failed.
        """
        settings = self.settings

        mcp_url_ids = (
            frozenset(model_request_telemetry_url_ids(self._last_model_request_parameters))
            if self._last_model_request_parameters is not None
            else frozenset(
                mcp_telemetry_url_ids(
                    ctx.capabilities.values(), ctx.tool_manager.toolset if ctx.tool_manager is not None else None
                )
            )
        )
        last_parameters = self._last_model_request_parameters
        instruction_parts = get_instruction_parts(
            message_history,
            last_parameters,
            url_ids=set(mcp_url_ids),
            toolset_ids=(
                last_parameters._telemetry_mcp_url_toolset_ids  # pyright: ignore[reportPrivateUsage]
                if last_parameters is not None
                else mcp_telemetry_url_toolset_ids(ctx.tool_manager.toolset)
                if ctx.tool_manager is not None
                else None
            ),
        )
        history_ids = mcp_telemetry_history_ids(message_history, mcp_url_ids)

        if new_messages is None:
            # A failed run records the last request it sent, which ends with the run's own messages. They start at the
            # first message carrying this run's `run_id` or a part the run added, like a request that merged the run's
            # first request into an earlier one, or at the length of the history the run started with if that comes
            # first, as when a history processor rebuilt the run's first message without either. There are never more
            # of them than the run added, and that wins: a processor can put messages ahead of the history, and a
            # request the run resumed without a prompt carries its `run_id` too.
            added = self._last_added_messages
            added_parts = {id(part) for message in added for part in message.parts}
            first = next(
                (
                    index
                    for index, message in enumerate(message_history)
                    if message.run_id == ctx.run_id or any(id(part) in added_parts for part in message.parts)
                ),
                len(message_history),
            )
            new_messages = message_history[max(min(first, self._run_start), len(message_history) - len(added)) :]
        all_messages, new_message_index = _run_otel_messages(settings, message_history, new_messages, history_ids)
        attrs: dict[str, Any] = {
            'pydantic_ai.all_messages': all_messages,
            **settings.system_instructions_attributes(instruction_parts),
        }
        if new_message_index > 0:
            attrs['pydantic_ai.new_message_index'] = new_message_index

        if self._variable_instructions:
            attrs['pydantic_ai.variable_instructions'] = True

        if metadata is not None:
            attrs['metadata'] = safe_to_json(serialize_any(redact_binary_content(metadata, settings))).decode()

        # What this run spent, which is what `gen_ai.aggregated_usage.*` means and what lets the
        # agent-run spans in a trace be summed without counting a nested run twice. Not `ctx.usage`:
        # that is the object the caller passed in, accumulated into in place, so it holds the whole
        # conversation when usage is carried across runs and a delegate's tokens when it is shared.
        # The per-request `chat` spans are unaffected either way.
        usage_attrs = settings.aggregated_usage_attributes(self._run_usage)

        return {
            **usage_attrs,
            **attrs,
            'logfire.json_schema': to_json(
                {
                    'type': 'object',
                    'properties': {
                        **{k: {'type': 'array'} if isinstance(v, str) else {} for k, v in attrs.items()},
                        'final_result': {'type': 'object'},
                    },
                }
            ).decode(),
        }

    # ------------------------------------------------------------------
    # wrap_model_request — model request span
    # ------------------------------------------------------------------

    async def wrap_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        handler: WrapModelRequestHandler,
    ) -> ModelResponse:
        def track_request(context: ModelRequestContext) -> None:
            self._last_messages = context.messages
            added = ctx._appended_messages  # pyright: ignore[reportPrivateUsage]
            self._last_added_messages = (added.messages or [])[added.new_message_index :]
            self._last_model_request_parameters = context.model_request_parameters
            current_instructions = get_instructions(context.messages, context.model_request_parameters)
            if not isinstance(self._last_formatted_instructions, Unset):
                if current_instructions != self._last_formatted_instructions:
                    self._variable_instructions = True
            self._last_formatted_instructions = current_instructions

        with open_model_request_span(
            self.settings,
            request_context,
            message_json_cache=self._message_json_cache,
            defer_request_attributes=True,
            run_metadata=ctx.metadata,
        ) as (finish, _):
            captured_response: ModelResponse | None = None
            captured_time_to_first_chunk: float | None = None

            segments: list[ModelResponse] = []

            def capture_response(response: ModelResponse | None, time_to_first_chunk: float | None) -> None:
                nonlocal captured_response, captured_time_to_first_chunk
                captured_response = response
                captured_time_to_first_chunk = time_to_first_chunk

            with (
                model_response_span_capture(request_context, capture_response),
                observe_continuation_segments(request_context, segments.append),
            ):
                try:
                    response = await handler(request_context)
                except BaseException:
                    if captured_response is None:
                        # Preserve the entry state for the enclosing run span. The chat span records
                        # request content only after the request reaches the model-call boundary.
                        track_request(request_context)
                    else:
                        prepared_request_context = finish(
                            captured_response,
                            time_to_first_chunk=captured_time_to_first_chunk,
                            usage_response=_usage_response(request_context),
                        )
                        track_request(prepared_request_context)
                        # The provider served this request even if a later hook rejected the response
                        # (e.g. `after_model_request` raising `ModelRetry`), so its cache usage counts.
                        self._record_cache_health(request_context, captured_response, segments)
                    raise

                prepared_request_context = finish(
                    response,
                    time_to_first_chunk=captured_time_to_first_chunk,
                    usage_response=_usage_response(request_context),
                )
                # Use the prepared parameters so prompted-output instructions match the model payload.
                track_request(prepared_request_context)
                self._record_cache_health(request_context, response, segments)
                return response

    def _record_cache_health(
        self, request_context: ModelRequestContext, response: ModelResponse, segments: list[ModelResponse]
    ) -> None:
        # A continuation chain (Anthropic `pause_turn`, ...) is merged into one response whose usage sums
        # every segment's, including a suspended response a resumed run continues from, so it is judged
        # by the final segment the provider served, whose prompt carries the whole prefix.
        final_segment = segments[-1] if segments else None
        # Observed even when the span isn't recording, so a sampled-out request still advances the marks.
        health = self._cache_health.observe(request_context, response, final_segment=final_segment)
        if health is None:
            return
        span = get_current_span()
        if not span.is_recording():
            return

        # The cache is in play for this request (or was for an earlier one on the same key), so both
        # are meaningful: a request that establishes a prefix without reading any of it back honestly
        # has a `0.0` hit ratio, and that cold-start cost belongs in the run's cache-efficiency picture.
        span.set_attribute('pydantic_ai.cache.hit_ratio', health.hit_ratio)
        span.set_attribute('pydantic_ai.cache.established_tokens', health.established_tokens)

        if health.not_enabled:
            span.set_attribute('pydantic_ai.cache.not_enabled', True)
            not_enabled_attributes = {
                'input_tokens': response.usage.input_tokens,
                'provider_name': response.provider_name,
                'model_name': response.model_name,
            }
            # OTel attributes cannot be `None`.
            span.add_event(
                'pydantic_ai.cache.not_enabled',
                attributes={key: value for key, value in not_enabled_attributes.items() if value is not None},
            )
            return

        collapse = health.collapse
        if collapse is None:
            return
        span.set_attribute('pydantic_ai.cache.collapsed', True)
        span.set_attribute('pydantic_ai.cache.missed_tokens', collapse.missed_tokens)
        span.set_attribute('pydantic_ai.cache.collapse_reason', collapse.reason)

        if collapse.alert:
            event_attributes: dict[str, str | int] = {
                'established_tokens': collapse.previous.established_tokens,
                'cache_read_tokens': collapse.cache_read_tokens,
                'missed_tokens': collapse.missed_tokens,
            }
            if response.provider_name is not None:
                event_attributes['provider_name'] = response.provider_name
            if response.model_name is not None:  # pragma: no branch
                event_attributes['model_name'] = response.model_name
            span.add_event('pydantic_ai.cache.collapse', attributes=event_attributes)

    # ------------------------------------------------------------------
    # wrap_tool_execute — tool execution span
    # ------------------------------------------------------------------

    async def on_tool_validate_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        error: ValidationError | ModelRetry,
    ) -> ValidatedToolArgs:
        """Emit an error span for a tool call whose argument validation failed.

        Runs only after every other capability has declined to recover the error, so a
        recovered validation failure produces no span. The span keeps the `execute_tool`
        operation name so tracing backends group it with other tool spans, and sets
        `pydantic_ai.tool.failure_stage: 'validation'` to distinguish it from execution
        failures.

        The span also carries the retry the failure becomes, as the `pydantic_ai.tool.retry.*`
        attributes: its cause, and its attempt against the tool's budget unless that budget is
        exhausted, in which case the run ends instead and only the cause is recorded.

        With content capture enabled, the span records the retried tool result built from
        the error. That is the exact result the model receives when the agent loop handles
        the failure; raw-mode callers (e.g. sandboxed dispatch via
        `handle_call(wrap_validation_errors=False)`) surface the raw exception to the
        calling code instead, and the recorded result is just the rendered description
        of the failure.
        """
        names = self._instrumentation_names
        attributes = self._tool_span_attributes(ctx, call, arguments=call.args_as_json_str())
        # The tool never ran: keep the `execute_tool` operation name so backends find the
        # span, but say so in the message and mark the failure stage for querying.
        attributes['logfire.msg'] = f'invalid tool call: {call.tool_name}'
        attributes[names.tool_failure_stage_attr] = 'validation'
        with start_as_current_span(
            self.settings.tracer,
            names.get_tool_span_name(call.tool_name),
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            if ctx.tool_call_approved:
                # The approval was granted even though the arguments it approved don't validate.
                record_approval_decision(span, tool_name=call.tool_name, tool_call_id=call.tool_call_id, approved=True)
            # Like any retry, recorded whether or not content is captured: why and which attempt, never what.
            _record_retry(span, names, error, ctx)
            if self.settings.include_content and span.is_recording():
                retry = build_retried_tool_return(
                    error, tool_name=call.tool_name, tool_call_id=call.tool_call_id, tool_kind=call.tool_kind
                )
                span.set_attribute(names.tool_result_attr, retry.model_response_str(wrap_if_error=False))
            _record_exception(span, error, include_content=self.settings.include_content)
            span.set_status(StatusCode.ERROR)
        raise error

    def _tool_span_attributes(
        self, ctx: RunContext[Any], call: ToolCallPart, *, arguments: str | None
    ) -> dict[str, Any]:
        """Build the span attributes shared by `wrap_tool_execute` and `wrap_output_process`.

        Both spans use `gen_ai.operation.name='execute_tool'` and the same `gen_ai.tool.*`
        attributes — they only differ in how the result is serialized and which exceptions
        are special-cased, which stays in the call-site `try/except`.
        """
        names = self._instrumentation_names
        include_content = self.settings.include_content
        return {
            'gen_ai.operation.name': 'execute_tool',
            'gen_ai.tool.name': call.tool_name,
            'gen_ai.tool.call.id': call.tool_call_id,
            **({names.tool_arguments_attr: arguments} if include_content and arguments is not None else {}),
            **get_agent_run_baggage_attributes(),
            **run_metadata_span_attributes(self.settings, ctx.metadata),
            'logfire.msg': f'running tool: {call.tool_name}',
            'logfire.json_schema': to_json(
                {
                    'type': 'object',
                    'properties': {
                        **(
                            {
                                names.tool_arguments_attr: {'type': 'object'},
                                names.tool_result_attr: {'type': 'object'},
                            }
                            if include_content
                            else {}
                        ),
                        'gen_ai.tool.name': {},
                        'gen_ai.tool.call.id': {},
                    },
                }
            ).decode(),
        }

    async def _run_tool_span(
        self,
        *,
        span_name: str,
        attributes: dict[str, Any],
        action: Callable[[Span], Awaitable[Any]],
        serialize_result: Callable[[Any], str],
        run_context: RunContext[Any],
        handle_tool_control_flow: bool = False,
    ) -> Any:
        """Open a `gen_ai`-flavoured tool/output span around `action`.

        Records the serialized result on success (when `include_content` is enabled and
        the span is recording), records the exception and sets status `ERROR` on failure.

        A `SkipToolExecution` replacement is recorded as the result without marking the span as an
        error. When `handle_tool_control_flow` is True, the helper additionally special-cases
        `CallDeferred`/`ApprovalRequired` (deferrals are control flow, not errors) and records
        `ToolRetryError`'s retry prompt as the tool result before re-raising.
        Either way, a failure that makes the call or output be retried sets the retry attributes
        (see `_set_retry_attributes`).
        Output-function spans leave that flag off — `ToolRetryError` is treated as a
        plain error there because the retry prompt is recorded on the surrounding
        request/agent spans, and `CallDeferred`/`ApprovalRequired` never reach output
        processing.
        """
        settings = self.settings
        names = self._instrumentation_names
        include_content = settings.include_content

        with start_as_current_span(
            settings.tracer,
            span_name,
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                result = await action(span)
            except (CallDeferred, ApprovalRequired) as exc:
                self._record_deferral(span, exc, handle_tool_control_flow=handle_tool_control_flow)
                raise
            except SkipToolExecution as e:
                self._record_tool_result(span, e.result, serialize_result)
                raise
            except ToolRetryError as e:
                _record_retry(span, names, e, run_context)
                if handle_tool_control_flow and include_content and span.is_recording():
                    # Tool retries are surfaced as model-visible errors; record the feedback
                    # the model will see as the tool result before re-raising.
                    retry_part = e.tool_retry
                    span.set_attribute(
                        names.tool_result_attr,
                        retry_part.model_response_str(wrap_if_error=False)
                        if isinstance(retry_part, ToolReturnPart)
                        else retry_part.model_response(),
                    )
                _record_exception(span, e, include_content=include_content)
                span.set_status(StatusCode.ERROR)
                raise
            except ToolFailedError as e:
                if handle_tool_control_flow and include_content and span.is_recording():
                    span.set_attribute(names.tool_result_attr, e.tool_failed.model_response_str(wrap_if_error=False))
                _record_exception(span, e, include_content=include_content)
                span.set_status(StatusCode.ERROR)
                raise
            except BaseException as e:
                _record_retry(span, names, e, run_context)
                _record_exception(span, e, include_content=include_content)
                span.set_status(StatusCode.ERROR)
                raise

            self._record_tool_result(span, result, serialize_result)

        return result

    def _record_deferral(
        self, span: Span, exc: CallDeferred | ApprovalRequired, *, handle_tool_control_flow: bool
    ) -> None:
        """Record a deferral that `_run_tool_span` re-raises: as an error unless `handle_tool_control_flow` is True."""
        settings = self.settings
        names = self._instrumentation_names
        include_content = settings.include_content
        if not handle_tool_control_flow:
            _record_exception(span, exc, include_content=include_content)
            span.set_status(StatusCode.ERROR)
            return
        # Deferrals are control flow, not errors: capture the deferral name (and
        # metadata when available) as span attributes, and only mark the span
        # ERROR for older instrumentation versions that expected that shape.
        span.set_attribute(names.tool_deferral_name_attr, type(exc).__name__)
        if include_content and span.is_recording() and exc.metadata is not None:
            redacted_metadata = redact_binary_content(exc.metadata, settings)
            try:
                metadata_str = to_json(redacted_metadata).decode()
            except (TypeError, ValueError):
                metadata_str = repr(redacted_metadata)
            span.set_attribute(names.tool_deferral_metadata_attr, metadata_str)
        if settings.version < 5:
            _record_exception(span, exc, include_content=include_content)
            span.set_status(StatusCode.ERROR)

    def _record_tool_result(self, span: Span, result: Any, serialize_result: Callable[[Any], str]) -> None:
        """Record a tool or output function's result, or a `SkipToolExecution` replacement, on its span."""
        if self.settings.include_content and span.is_recording():
            span.set_attribute(
                self._instrumentation_names.tool_result_attr,
                result if isinstance(result, str) else serialize_result(result),
            )

    async def wrap_tool_execute(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> Any:
        root_capability = ctx.root_capability
        # What the arguments show of what the model sent depends on who can change them (`_mask_argument`): the
        # model's own when nobody can; the masked arguments at start when only validation hooks can, since they
        # are final once the span opens; and, when an execute hook can, nothing until the call ends, so a span
        # exported while the call runs never holds a value that hook removes.
        can_change_executed = root_capability is None or root_capability._can_change_executed_args
        can_change_validated = root_capability is None or root_capability._can_change_validated_args
        include_content = self.settings.include_content
        # Arguments that serialize like the validated ones are the model's call, when nothing outside this capability
        # changed them before it was handed them and no validation hook could have.
        shortcut = (
            root_capability is not None
            and not can_change_validated
            and not root_capability._can_change_executed_args_outside(self)
        )

        def serialize_args(tool_args: dict[str, Any]) -> str:
            # Value by value: one that JSON cannot encode becomes its text, and is not the model's value.
            return safe_to_json(
                {key: serialize_any(redact_binary_content(value, self.settings)) for key, value in tool_args.items()}
            ).decode()

        model_args = (
            _json_value(serialize_args(call.args_as_dict()))
            if include_content and (can_change_validated or can_change_executed)
            else None
        )
        arguments_at_start: str | None = None
        if not can_change_executed and include_content:
            arguments_at_start = (
                _masked_arguments_json(call, model_args, _json_value(serialize_args(args)))
                if can_change_validated
                else call.args_as_json_str()
            )
        attributes = self._tool_span_attributes(ctx, call, arguments=arguments_at_start)
        if ctx.realtime:
            # Realtime spans all carry this marker (see `docs/realtime/observability.md`) so
            # backends can recognize the session tree; the tool span is shared with classic runs,
            # which stay unmarked.
            attributes['pydantic_ai.realtime'] = True
        if (answered_by := ctx._answered_by) is not None:  # pyright: ignore[reportPrivateUsage]
            # Identity, not content, so it's recorded whatever `include_content` says.
            attributes['pydantic_ai.approval.answered_by'] = answered_by

        async def call_with_bound_span(span: Span) -> Any:
            if ctx.tool_call_approved:
                # The call runs because a deferred approval was granted, so the span
                # `_run_tool_span` opened is where the decision is applied: record it as an
                # event on that span. (A denied call never reaches this hook; its decision
                # is recorded by the tool-execution path when the batch's results are applied.)
                record_approval_decision(span, tool_name=call.tool_name, tool_call_id=call.tool_call_id, approved=True)
            recorder = _ExecutedArgsRecorder(
                serialize_args,
                self._instrumentation_names.tool_arguments_attr,
                call,
                args,
                model_args,
                active=can_change_executed and include_content and span.is_recording(),
                shortcut=shortcut,
            )
            try:
                # The span `_run_tool_span` opened, not the current span: a no-op tracer on some
                # `opentelemetry-api` versions leaves an enclosing run's span current.
                with bind_tool_call_span(
                    span, run_id=ctx.run_id, tool_call_id=ctx.tool_call_id, record_executed_args=recorder.record
                ):
                    return await handler(args)
            finally:
                recorder.finish(span)

        return await self._run_tool_span(
            span_name=self._instrumentation_names.get_tool_span_name(call.tool_name),
            attributes=attributes,
            action=call_with_bound_span,
            serialize_result=lambda value: tool_return_ta.dump_json(
                tool_result_otel_value(value, self.settings)
            ).decode(),
            run_context=ctx,
            handle_tool_control_flow=True,
        )

    # ------------------------------------------------------------------
    # wrap_output_process — output tool execution span (tool-mode only)
    # ------------------------------------------------------------------

    async def wrap_output_process(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        output_context: OutputContext,
        output: Any,
        handler: WrapOutputProcessHandler,
    ) -> Any:
        """Emit a span for output-function execution.

        Output processing for plain validation (no function) is not span-worthy — the
        validated value is the model's response itself, no user code ran. We open a
        span only when an output function will execute, regardless of whether the
        output arrived via a tool call. The span name reflects the function (or tool
        name when the function name is unavailable, e.g. union processors).
        """
        if not output_context.has_function:
            return await handler(output)

        names = self._instrumentation_names
        include_content = self.settings.include_content
        tool_call = output_context.tool_call
        # Tool-mode output: the registered tool name (e.g. `final_result`) is what the
        # model called, so use it as the span target. For non-tool output, fall back to
        # the function name (when known) or a generic placeholder.
        span_target = tool_call.tool_name if tool_call else (output_context.function_name or 'output_function')

        attributes: dict[str, Any] = {
            'gen_ai.operation.name': 'execute_tool',
            'gen_ai.tool.name': span_target,
            **get_agent_run_baggage_attributes(),
            **run_metadata_span_attributes(self.settings, ctx.metadata),
            'logfire.msg': f'running output function: {span_target}',
        }
        if tool_call is not None and tool_call.tool_call_id:
            attributes['gen_ai.tool.call.id'] = tool_call.tool_call_id
        if include_content:
            attributes[names.tool_arguments_attr] = safe_to_json(redact_binary_content(output, self.settings)).decode()

        attributes['logfire.json_schema'] = to_json(
            {
                'type': 'object',
                'properties': {
                    **(
                        {
                            names.tool_arguments_attr: {'type': 'object'},
                            names.tool_result_attr: {'type': 'object'},
                        }
                        if include_content
                        else {}
                    ),
                    'gen_ai.tool.name': {},
                    **({'gen_ai.tool.call.id': {}} if tool_call is not None and tool_call.tool_call_id else {}),
                },
            }
        ).decode()

        return await self._run_tool_span(
            span_name=names.get_output_tool_span_name(span_target),
            attributes=attributes,
            action=lambda _span: handler(output),
            serialize_result=lambda value: safe_to_json(
                serialize_any(tool_result_otel_value(value, self.settings))
            ).decode(),
            run_context=ctx,
        )


_REDACTED = '[REDACTED]'


def _mask_argument(model: JsonValue, executed: JsonValue) -> JsonValue:
    """What a recorded argument shows of the value the model sent, given the value the tool received.

    A key the tool did not receive, a list of another length and a value that is not the same JSON value show
    `'[REDACTED]'`. A key only the tool received is left out. Nothing the tool received is shown that the model
    did not send.
    """
    if isinstance(model, dict) and isinstance(executed, dict):
        return {
            key: _mask_argument(value, executed[key]) if key in executed else _REDACTED for key, value in model.items()
        }
    if isinstance(model, list) and isinstance(executed, list) and len(model) == len(executed):
        return [_mask_argument(m, e) for m, e in zip(model, executed)]
    # The leaf rule: the one place that decides between showing the model's value and `'[REDACTED]'`.
    return model if isinstance(model, bool) == isinstance(executed, bool) and model == executed else _REDACTED


def _json_value(serialized: str) -> JsonValue:
    return from_json(serialized)


def _masked_arguments_json(call: ToolCallPart, model_args: JsonValue, executed: JsonValue) -> str:
    """The `execute_tool` span's arguments: the model's own JSON string unless `executed` differs from it."""
    if isinstance(executed, dict) and isinstance(model_args, dict) and len(executed) == 1:
        # A tool with a single model parameter receives the model's arguments under its name.
        [(key, value)] = executed.items()
        if isinstance(value, dict) and key not in model_args:
            executed = value
    masked = _mask_argument(model_args, executed)
    return call.args_as_json_str() if masked == model_args else safe_to_json(masked).decode()


class _ExecutedArgsRecorder:
    """Records the arguments a tool call ran with on its `execute_tool` span, once the call ends.

    Inactive when the arguments already went on the span at start, or when the span records no content.
    """

    def __init__(
        self,
        serialize: Callable[[dict[str, Any]], str],
        attribute: str,
        call: ToolCallPart,
        args: dict[str, Any],
        model_args: JsonValue,
        *,
        active: bool,
        shortcut: bool,
    ) -> None:
        self._serialize = serialize
        self._attribute = attribute
        self._call = call
        self._model_args = model_args
        self._active = active
        self._args = args
        # With no validation hook, arguments that serialize like the validated ones are the model's call.
        self._validated_json = serialize(args) if active and shortcut else None
        self._handed_over_json: str | None = None

    def record(self, final_args: dict[str, Any], handed_over: bool) -> None:
        self._args = final_args
        if handed_over and self._active:
            # Serialized now: the tool can mutate a list or dict it received.
            self._handed_over_json = self._serialize(final_args)

    def finish(self, span: Span) -> None:
        if not self._active:
            return
        # Without a hand-over a hook raised, and the tool never ran: the last object a hook was handed holds
        # what the hooks left, including an edit made in place before the raise.
        executed_json = self._handed_over_json if self._handed_over_json is not None else self._serialize(self._args)
        if executed_json == self._validated_json:
            arguments = self._call.args_as_json_str()
        else:
            arguments = _masked_arguments_json(self._call, self._model_args, _json_value(executed_json))
        span.set_attribute(self._attribute, arguments)


def _record_retry(span: Span, names: InstrumentationNames, error: BaseException, run_context: RunContext[Any]) -> None:
    """Set the retry attributes when `error` makes the call or output be retried.

    A `ToolRetryError` carries the retry it becomes. A `ValidationError` or `ModelRetry` raised by a
    hook or an output function is turned into one outside the span, as is the attempt on any retry
    the agent loop charges after the span closes, so those come from `run_context`.
    """
    answers_call = run_context.tool_name is not None
    if isinstance(error, ToolRetryError):
        retry = error.tool_retry.retry
        if retry is None:  # pragma: no cover - only a legacy part whose cause its content can't tell
            return
        answers_call = isinstance(error.tool_retry, ToolReturnPart)
        if retry.attempt is None:
            retry = _pending_retry(retry.cause, run_context)
    elif isinstance(error, ValidationError | ModelRetry):
        retry = _pending_retry('validation_error' if isinstance(error, ValidationError) else 'model_retry', run_context)
    else:
        return
    _set_retry_attributes(span, names, retry, answers_call=answers_call)


def _pending_retry(cause: ToolRetryCause | RetryFeedbackCause, run_context: RunContext[Any]) -> RetryInfo:
    """The retry a failure in this span becomes once the agent loop charges it, after the span closes.

    `run_context.retry` and `max_retries` are the counter the retry is charged to: the tool's own for a
    tool or output tool call, the run's output-retry count for any other output. A failure past the
    budget ends the run instead of retrying, so it records the cause alone.
    """
    attempt = run_context.retry + 1
    if attempt > run_context.max_retries:
        return RetryInfo(cause=cause)
    return RetryInfo(cause=cause, attempt=attempt, max_retries=run_context.max_retries)


def _set_retry_attributes(span: Span, names: InstrumentationNames, retry: RetryInfo, *, answers_call: bool) -> None:
    """Record why a tool call or output has to be made again, and which attempt that is.

    A retry that answers a tool call, including an output tool's, takes the `pydantic_ai.tool.retry.*`
    attributes, and one for output that answers no call takes `pydantic_ai.output.retry.*`.
    """
    cause_attr, attempt_attr, max_attr = (
        (names.tool_retry_cause_attr, names.tool_retry_attempt_attr, names.tool_retry_max_retries_attr)
        if answers_call
        else (names.output_retry_cause_attr, names.output_retry_attempt_attr, names.output_retry_max_retries_attr)
    )
    span.set_attribute(cause_attr, retry.cause)
    if retry.attempt is not None:
        span.set_attribute(attempt_attr, retry.attempt)
    if retry.max_retries is not None:
        span.set_attribute(max_attr, retry.max_retries)

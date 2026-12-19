"""Spans on a run's tracer that record content only when the run allows it.

Public as `RunContext.instrumentation`, a `RunInstrumentation`, for capabilities.
"""

from __future__ import annotations as _annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from opentelemetry.context import Context
from opentelemetry.trace import (
    INVALID_SPAN,
    Link,
    NonRecordingSpan,
    NoOpTracer,
    Span,
    SpanContext,
    TraceFlags,
    Tracer,
    TraceState,
    get_current_span,
    set_span_in_context,
)
from opentelemetry.util.types import AttributeValue

from ._durable_replay import start_as_current_span
from ._instrumentation import exception_type_name, record_exception, set_error_status
from .exceptions import (
    ApprovalRequired,
    CallDeferred,
    RetryModelRequest,
    SkipModelRequest,
    SkipToolExecution,
    SkipToolValidation,
    UserError,
)

if TYPE_CHECKING:
    from ._run_context import RunContext
    from .capabilities.abstract import AbstractCapability

__all__ = (
    'RunInstrumentation',
    'SpanReference',
    'bind_run_span',
    'bind_tool_call_span',
    'core_span_records_content',
    'traces_core_spans',
    'current_run_span',
    'open_core_span',
)

# Raised to defer, skip, retry or replace a call, not because it failed.
_CONTROL_FLOW = (
    CallDeferred,
    ApprovalRequired,
    SkipToolValidation,
    SkipToolExecution,
    SkipModelRequest,
    RetryModelRequest,
)
_CONTROL_FLOW_ATTR = 'pydantic_ai.control_flow'
"""Set to the control-flow exception's class name when one ends a span, so a span left unset because it was cut
short can be told from one that ran to the end."""


@dataclass(frozen=True)
class SpanReference:
    """A span's identity as plain data, to parent or link a span to it from anywhere, also after it has ended.

    [`RunInstrumentation.run_span`][pydantic_ai.tools.RunInstrumentation.run_span] and
    [`tool_call_span`][pydantic_ai.tools.RunInstrumentation.tool_call_span] return one, and
    [`open_span`][pydantic_ai.tools.RunInstrumentation.open_span] takes one as `parent`. Unlike a live `Span`, it
    serializes, so it travels with the run context into a durable unit on another worker.
    """

    trace_id: str
    """The trace's id, as 32 lowercase hex characters."""
    span_id: str
    """The span's id, as 16 lowercase hex characters."""
    trace_flags: int = 0
    """The W3C trace flags, such as `1` for a sampled span."""
    trace_state: str = ''
    """The W3C `tracestate` header value, so vendor state survives the hop."""

    @classmethod
    def of(cls, span: Span) -> SpanReference | None:
        """A reference to `span`, or `None` when it isn't recording, so there is nothing to parent or link to."""
        context = span.get_span_context()
        if not span.is_recording() or not context.is_valid:
            return None
        return cls(
            trace_id=format(context.trace_id, '032x'),
            span_id=format(context.span_id, '016x'),
            trace_flags=int(context.trace_flags),
            trace_state=context.trace_state.to_header(),
        )

    def span_context(self) -> SpanContext:
        """The OpenTelemetry `SpanContext` this references, marked remote as it may come from another process."""
        return SpanContext(
            trace_id=int(self.trace_id, 16),
            span_id=int(self.span_id, 16),
            is_remote=True,
            trace_flags=TraceFlags(self.trace_flags),
            trace_state=TraceState.from_header([self.trace_state]) if self.trace_state else TraceState(),
        )

    def link(self, attributes: Mapping[str, AttributeValue] | None = None) -> Link:
        """A link to the referenced span, for the `links` of a span that it caused but doesn't contain."""
        return Link(self.span_context(), attributes)


class _BoundRunSpan(NamedTuple):
    """The run span `Instrumentation` opened for one run."""

    span: SpanReference
    run_id: str | None


_bound_run_span: ContextVar[_BoundRunSpan | None] = ContextVar('pydantic_ai.bound_run_span', default=None)


@contextmanager
def bind_run_span(span: Span, *, run_id: str | None) -> Generator[None]:
    """Make `span` the run span that the run's contexts reference, for the span's lifetime."""
    reference = SpanReference.of(span)
    previous = _bound_run_span.get()
    _bound_run_span.set(None if reference is None else _BoundRunSpan(reference, run_id))
    try:
        yield
    finally:
        # A plain `set`, not `reset(token)`: a durable engine can close a workflow's run in another `Context`.
        _bound_run_span.set(previous)


def current_run_span(run_id: str | None) -> SpanReference | None:
    """The run span bound for `run_id`, to store on a context built while it's open."""
    bound = _bound_run_span.get()
    return bound.span if bound is not None and bound.run_id == run_id else None


class _TracedRun(NamedTuple):
    """The tracer and content flag of a run that is traced.

    Not `InstrumentationSettings`: in a durable unit both come from the rebuilt `ctx`, whose content flag
    the engine narrowed to the worker's setting.
    """

    tracer: Tracer
    include_content: bool


class _BoundToolCall(NamedTuple):
    """The `execute_tool` span `Instrumentation` opened for one tool call of one run."""

    span: Span
    run_id: str | None
    tool_call_id: str | None
    reference: SpanReference | None
    """Taken while the span records, so a task the call starts can still link to it after the span has ended."""


_bound_tool_call: ContextVar[_BoundToolCall | None] = ContextVar('pydantic_ai.bound_tool_call', default=None)


@contextmanager
def bind_tool_call_span(span: Span, *, run_id: str | None, tool_call_id: str | None) -> Generator[None]:
    """Make `span` what `RunInstrumentation.annotate_tool_call` writes to for this run's tool call.

    The binding lasts for the span's lifetime.
    """
    previous = _bound_tool_call.get()
    _bound_tool_call.set(_BoundToolCall(span, run_id, tool_call_id, SpanReference.of(span)))
    try:
        yield
    finally:
        # A plain `set`, not `reset(token)`: a durable engine can close a workflow's run in another `Context`.
        _bound_tool_call.set(previous)


@contextmanager
def _open_span(
    traced_run: _TracedRun | None,
    name: str,
    *,
    attributes: Mapping[str, AttributeValue] | None,
    content: Mapping[str, AttributeValue] | None,
    links: Sequence[Link] = (),
    parent: Context | None = None,
) -> Generator[Span]:
    if traced_run is None:
        yield INVALID_SPAN
        return
    with start_as_current_span(
        traced_run.tracer,
        name,
        attributes=_with_content(traced_run.include_content, attributes, content),
        links=links,
        context=parent,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except _CONTROL_FLOW as control_flow:
            span.set_attribute(_CONTROL_FLOW_ATTR, type(control_flow).__name__)
            raise
        except Exception as error:
            # The type never quotes content, so it is set whether or not the run captures content.
            span.set_attribute('error.type', exception_type_name(error))
            record_exception(span, error, include_content=traced_run.include_content, escaped=False)
            set_error_status(span, error, include_content=traced_run.include_content)
            raise


@contextmanager
def open_core_span(
    ctx: RunContext[Any],
    name: str,
    *,
    content: Mapping[str, AttributeValue] | None = None,
) -> Generator[Span]:
    """Open a span of Pydantic AI's own, such as a workspace call's, on `ctx`'s run.

    Like `RunInstrumentation.open_span`, but not attributed to a capability, as model and tool spans aren't.
    """
    with _open_span(_traced_run_of(ctx), name, attributes=None, content=content) as span:
        yield span


def traces_core_spans(ctx: RunContext[Any]) -> bool:
    """Whether `open_core_span` on `ctx`'s run records a span: when it doesn't, there's nothing to prepare for one."""
    return _traced_run_of(ctx) is not None


def core_span_records_content(ctx: RunContext[Any]) -> bool:
    """Whether a span `open_core_span` opens on `ctx`'s run records its `content`: worth computing it first."""
    traced_run = _traced_run_of(ctx)
    return traced_run is not None and traced_run.include_content


def _tool_call_span_of(ctx: RunContext[Any]) -> Span:
    bound = _bound_tool_call.get()
    if bound is None or not bound.span.is_recording() or bound.run_id != ctx.run_id:
        return INVALID_SPAN
    return bound.span


def _traced_run_of(ctx: RunContext[Any]) -> _TracedRun | None:
    # A context rebuilt inside a durable unit has only the fields its engine carried, and reading any
    # other raises. `trace_include_content` is defaulted to `False` there, so only the tracer can be
    # missing: work in a unit that didn't carry it goes untraced rather than failing.
    if 'tracer' not in ctx.__dataclass_fields__:
        return None
    # `ctx` is the only source: in a durable unit the engine already narrowed its flag to the worker's setting.
    return None if isinstance(ctx.tracer, NoOpTracer) else _TracedRun(ctx.tracer, ctx.trace_include_content)


def _with_content(
    include_content: bool,
    attributes: Mapping[str, AttributeValue] | None,
    content: Mapping[str, AttributeValue] | None,
) -> Mapping[str, AttributeValue] | None:
    return {**(attributes or {}), **content} if content and include_content else attributes


_CAPABILITY_ID_ATTR = 'pydantic_ai.capability.id'
_CAPABILITY_NAMESPACE_ATTR = 'pydantic_ai.capability.namespace'
_STANDARD_PREFIXES = ('gen_ai.', 'error.', 'exception.', 'http.', 'url.', 'server.', 'file.', 'process.')
"""OpenTelemetry namespaces any capability may use for the attributes they define."""
_OTEL_REGISTRY_ROOTS = frozenset(
    (
        'android',
        'app',
        'artifact',
        'aspnetcore',
        'aws',
        'az',
        'azure',
        'browser',
        'cassandra',
        'cicd',
        'client',
        'cloud',
        'cloudevents',
        'cloudfoundry',
        'code',
        'container',
        'cpu',
        'cpython',
        'db',
        'deployment',
        'destination',
        'device',
        'disk',
        'dns',
        'dotnet',
        'elasticsearch',
        'enduser',
        'error',
        'event',
        'exception',
        'faas',
        'feature_flag',
        'file',
        'gcp',
        'gen_ai',
        'geo',
        'go',
        'graphql',
        'heroku',
        'host',
        'http',
        'hw',
        'ios',
        'jvm',
        'k8s',
        'kestrel',
        'linux',
        'log',
        'mainframe',
        'mcp',
        'message',
        'messaging',
        'network',
        'nodejs',
        'oci',
        'openai',
        'opentracing',
        'os',
        'otel',
        'peer',
        'pool',
        'process',
        'profile',
        'rpc',
        'security_rule',
        'server',
        'service',
        'session',
        'signalr',
        'source',
        'system',
        'telemetry',
        'test',
        'thread',
        'tls',
        'url',
        'user',
        'user_agent',
        'v8js',
        'vcs',
        'webengine',
        'zos',
    )
)
"""Top-level namespaces of the OpenTelemetry semantic-conventions attribute registry.

Wider than `_STANDARD_PREFIXES` on purpose: a capability can't claim one as its namespace even while its keys aren't
allowed, so allowing another standard prefix later doesn't break a capability that had already taken it.
"""
RESERVED_NAMESPACE_ROOTS = frozenset(('pydantic_ai', *_OTEL_REGISTRY_ROOTS))
"""First segments a `telemetry_namespace` can't start with: Pydantic AI's own and OpenTelemetry's."""
_FIRST_PARTY_PACKAGES = ('pydantic_ai', 'pydantic_ai_harness')


def _is_first_party(capability_type: type) -> bool:
    module = capability_type.__module__
    return any(module == package or module.startswith(f'{package}.') for package in _FIRST_PARTY_PACKAGES)


def _namespace_owner(capability_type: type[AbstractCapability[Any]]) -> type:
    """The class that declares `telemetry_namespace`.

    A subclass that doesn't redeclare it inherits it along with the hooks that record under it.
    """
    return next((klass for klass in capability_type.__mro__ if 'telemetry_namespace' in vars(klass)), capability_type)


def _allowed_prefixes(capability_type: type[AbstractCapability[Any]]) -> tuple[str, ...]:
    namespace = capability_type.telemetry_namespace
    if namespace is None:
        return _STANDARD_PREFIXES
    # Decided by the class that declares the namespace, so an application's subclass of a first-party capability keeps
    # the `pydantic_ai.` prefix its inherited hooks record under.
    own = f'pydantic_ai.{namespace}.' if _is_first_party(_namespace_owner(capability_type)) else f'{namespace}.'
    return (own, *_STANDARD_PREFIXES)


def _recording_capability(capability: AbstractCapability[Any]) -> AbstractCapability[Any]:
    """The capability whose telemetry namespace applies, looking through wrappers.

    A wrapper such as `PrefixTools` or a resolved `DynamicCapability` hands its own context to the capability it
    wraps, so a hook of the wrapped capability records with the wrapper as the context's capability. Follow
    `wrapped` to the first capability that declares a namespace, or to the innermost one if none does.
    """
    from .capabilities.wrapper import WrapperCapability

    while capability.telemetry_namespace is None and isinstance(capability, WrapperCapability):
        capability = capability.wrapped
    return capability


def _check_keys(
    capability: AbstractCapability[Any],
    attributes: Mapping[str, AttributeValue] | None,
    content: Mapping[str, AttributeValue] | None,
) -> None:
    """Raise `UserError` if a key of `attributes` or `content` is outside the capability's namespace."""
    capability_type = type(capability)
    allowed = _allowed_prefixes(capability_type)
    bad = sorted(key for key in (*(attributes or {}), *(content or {})) if not key.startswith(allowed))
    if bad:
        listed = ', '.join(f'`{key}`' for key in bad)
        allowed_listed = ', '.join(f'`{prefix}*`' for prefix in allowed)
        hint = (
            ''
            if capability_type.telemetry_namespace is not None
            else f' Set `telemetry_namespace` on `{capability_type.__name__}` to use attributes of its own.'
        )
        raise UserError(
            f'`{capability_type.__name__}` can only record attributes named {allowed_listed}, not {listed}.{hint}'
        )


class RunInstrumentation:
    """What a capability adds to the run's trace, through [`RunContext.instrumentation`][pydantic_ai.tools.RunContext.instrumentation].

    These are for capabilities: from a capability hook or a tool a capability contributes. Avoid a capability's
    `for_run`: it runs before the run's tracing settings are final, so a span from there can use a tracer or content
    setting the run then drops. Every span and decision carries `pydantic_ai.capability.id`, the run's id for the
    capability using the context, so a trace says which capability did what. Application code, which isn't a capability,
    uses `logfire.span` or its own tracer instead, and gets a `UserError` here. Without a capability to name, the spans
    are recorded without the id: in a capability's `for_run` when it has no explicit `id`, as its run id comes later,
    and inside a durable unit that carries no capability, such as a tool running in a Temporal activity.

    Attribute names are recorded as passed, not prefixed, so put your own in the capability's own namespace: declare
    [`telemetry_namespace`][pydantic_ai.capabilities.AbstractCapability.telemetry_namespace] on the class (such as
    `'acme.no_deletes'`) and start every key of `attributes` and `content` with `acme.no_deletes.`, or, for a
    capability in `pydantic_ai` or `pydantic_ai_harness`, with `pydantic_ai.<namespace>.`. Standard OpenTelemetry
    namespaces (`gen_ai.`, `error.`, `exception.`, `http.`, `url.`, `server.`, `file.`, `process.`) are also allowed;
    any other key raises a `UserError`. The namespace is stamped as `pydantic_ai.capability.namespace`, also in
    `for_run` before the capability has its run id.

    Nothing is recorded when the run isn't traced. `attributes` are always recorded; `content`, which can quote what
    the span is about, only when the run captures content, and then replaces an attribute of the same key.
    """

    __slots__ = ('_ctx',)

    def __init__(self, ctx: RunContext[Any], /) -> None:
        self._ctx = ctx

    def _checked_capability_attributes(
        self, attributes: Mapping[str, AttributeValue] | None, content: Mapping[str, AttributeValue] | None
    ) -> dict[str, AttributeValue]:
        """The attributes that name the capability on every span, after checking that the keys recorded are its own."""
        ctx = self._ctx
        from .durable_exec._run_context import DurableRunContext

        if isinstance(ctx, DurableRunContext):
            # The registry of capabilities doesn't cross a durable boundary, so only a capability the engine named
            # on the context (a durable operation's) can be attributed, by its own id.
            capability = ctx._own_capability()  # pyright: ignore[reportPrivateUsage]
            if capability is None:
                return {}
            capability_id = capability.id
        else:
            capability_id = ctx.attributed_capability_id
            # In a capability's `for_run`, the capability is known but one without an explicit `id` gets its run id
            # only after it, so its spans carry its namespace and no id.
            capability = ctx._capability or (ctx.capabilities.get(capability_id) if capability_id else None)  # pyright: ignore[reportPrivateUsage]
            if capability is None:
                raise UserError(
                    '`RunContext.instrumentation` is for capabilities: call it from a capability hook or a tool a '
                    'capability contributes. Application code should use `logfire.span` or its own tracer. To call a '
                    "capability's hook directly, as in a unit test, pass it `ctx.attributed_to(capability)`."
                )
        capability = _recording_capability(capability)
        _check_keys(capability, attributes, content)
        stamped: dict[str, AttributeValue] = {}
        if capability_id is not None:
            stamped[_CAPABILITY_ID_ATTR] = capability_id
        if (namespace := capability.telemetry_namespace) is not None:
            stamped[_CAPABILITY_NAMESPACE_ATTR] = namespace
        return stamped

    @contextmanager
    def open_span(
        self,
        name: str,
        *,
        attributes: Mapping[str, AttributeValue] | None = None,
        content: Mapping[str, AttributeValue] | None = None,
        links: Sequence[Link] = (),
        parent: SpanReference | Literal['current', 'run'] | None = 'current',
        link_tool_call: bool = False,
    ) -> Generator[Span]:
        """Open `name` on the run's tracer, around work that takes time and can fail.

        Yields `INVALID_SPAN` when the run isn't traced. `attributes` and `content` are set at the start, so Logfire's
        console and pending spans show them. An uncaught `Exception` marks the span ERROR, sets `error.type` to the
        exception's type, and is recorded by its type only, unless the run captures content, as its message can quote
        content. A cancellation is not an error, as in OpenTelemetry's own spans, and neither is a deferral, an
        approval request, a skip or a retried model request (`CallDeferred`, `ApprovalRequired`, `SkipToolValidation`,
        `SkipToolExecution`, `SkipModelRequest`, `RetryModelRequest`): they leave the status unset and set
        `pydantic_ai.control_flow` to the exception's class name. A tool's `ModelRetry` or `ToolFailed` is an error, as
        it is on the tool call's `execute_tool` span. `links` relate the span to spans that caused it
        without making them its parent, such as the `execute_tool` span of the call that started background work. In a
        Temporal workflow, from `wrap_run` on, a span that covered only replayed work is not exported again.

        `parent` says where the span goes in the trace. `'current'`, the default, puts it under the current span.
        `'run'` puts it under the run's span even where that span isn't current, such as in a task that outlives the
        step that started it or in a durable unit on another worker; when the run span isn't known, the span goes under
        the current one. A [`SpanReference`][pydantic_ai.tools.SpanReference] puts it under that span, and `None`
        makes it the root of a new trace, for work that outlives the run, which `links` can relate back to; a new
        trace doesn't carry the run's baggage either, such as the agent name and run id that Logfire copies onto spans.
        `link_tool_call=True` adds a link, carrying `gen_ai.tool.call.id`, to the `execute_tool` span of the tool call
        this context belongs to, from [`tool_call_span`][pydantic_ai.tools.RunInstrumentation.tool_call_span]; it adds
        nothing when the context doesn't belong to a tool call.

        Raises:
            UserError: If the context isn't a capability's, or a key of `attributes` or `content` is outside the
                capability's namespace.
        """
        capability_attributes = self._checked_capability_attributes(attributes, content)
        if link_tool_call and (tool_call := self.tool_call_span) is not None:
            tool_call_id = self._ctx.tool_call_id
            links = [*links, tool_call.link(None if tool_call_id is None else {'gen_ai.tool.call.id': tool_call_id})]
        with _open_span(
            _traced_run_of(self._ctx),
            name,
            attributes={**(attributes or {}), **capability_attributes},
            content=content,
            links=links,
            parent=self._parent_context(parent),
        ) as span:
            yield span

    @property
    def run_span(self) -> SpanReference | None:
        """The run's span, to parent or link to from work that runs where it isn't current.

        `None` when the run isn't traced or its span isn't recording. It is stored on the context, so it travels with
        it, also into a durable unit on another worker.
        """
        reference = self._ctx._run_span  # pyright: ignore[reportPrivateUsage]
        return reference if reference is not None else current_run_span(self._ctx.run_id)

    @property
    def tool_call_span(self) -> SpanReference | None:
        """The `execute_tool` span of the tool call this context belongs to, also after the call has ended.

        `None` outside a tool call and when the run isn't traced. A task the call starts keeps it, so it can link to
        the call after the call returns, and it travels with the context into a durable unit on another worker.
        """
        reference = self._ctx._tool_call_span  # pyright: ignore[reportPrivateUsage]
        if reference is not None:
            return reference
        # Not `_tool_call_span_of`: a task the call started inherits the binding, and still links to the call's span
        # after it has ended.
        bound = _bound_tool_call.get()
        if bound is None or bound.run_id != self._ctx.run_id or bound.tool_call_id != self._ctx.tool_call_id:
            # A task a call started can later work with another call's context: it isn't that call's span.
            return None
        return bound.reference

    @property
    def _is_recording_tool_call(self) -> bool:
        """Whether `annotate_tool_call` would record, so a capability can skip work that only feeds the span."""
        return _tool_call_span_of(self._ctx) is not INVALID_SPAN

    def _parent_context(self, parent: SpanReference | Literal['current', 'run'] | None) -> Context | None:
        """The OpenTelemetry context to start a span in for `parent`, or `None` to start it in the current one."""
        if parent == 'run':
            parent = self.run_span
            if parent is None:
                return None
        elif parent == 'current':
            return None
        if parent is None:
            # An empty context has no span, so the span starts a new trace.
            return Context()
        return set_span_in_context(NonRecordingSpan(parent.span_context()))

    def record_decision(
        self,
        name: str,
        *,
        attributes: Mapping[str, AttributeValue] | None = None,
        content: Mapping[str, AttributeValue] | None = None,
        links: Sequence[Link] = (),
    ) -> None:
        """Record that a capability decided something that changed the run's course, such as a guard blocking it.

        It is recorded as a span named `name`, on the run's tracer, that ends as soon as it starts. `links` relate the
        decision to spans it is about without making them its parent. Where no span is current, as in a durable unit on
        another worker, it goes under the run's span, so it stays in the run's trace. In a Temporal workflow, from
        `wrap_run` on, a decision made again during replay is not exported again.

        Raises:
            UserError: If the context isn't a capability's, or a key of `attributes` or `content` is outside the
                capability's namespace.
        """
        capability_attributes = self._checked_capability_attributes(attributes, content)
        if (traced_run := _traced_run_of(self._ctx)) is not None:
            # A decision is a step in the run's course: with no span current, it joins the run's trace through the run
            # span the context carries. Only the stored one: a durable unit's context can't look the run up.
            run_span = self._ctx._run_span  # pyright: ignore[reportPrivateUsage]
            parent = (
                self._parent_context(run_span)
                if run_span is not None and not get_current_span().get_span_context().is_valid
                else None
            )
            with start_as_current_span(
                traced_run.tracer,
                name,
                attributes=_with_content(
                    traced_run.include_content, {**(attributes or {}), **capability_attributes}, content
                ),
                links=links,
                context=parent,
            ):
                pass

    def annotate_tool_call(
        self, attributes: Mapping[str, AttributeValue], *, content: Mapping[str, AttributeValue] | None = None
    ) -> None:
        """Add attributes to the `execute_tool` span of the tool call this context belongs to.

        It does so only while `Instrumentation` has that span open for this call: in `before_tool_execute`,
        `after_tool_execute`, a `wrap_tool_execute` ordered inside `Instrumentation`, the tool's body and a
        toolset's `call_tool`. Everywhere else, such as `for_run`, `before_run`, `wrap_run`, `before_tool_validate`
        or a task that outlives the call, it does nothing, so a capability never writes to a span the call doesn't
        own. `content` is recorded only when the run captures content, and then replaces an attribute of the same
        key. The span itself is never handed out.

        Raises:
            UserError: If the context isn't a capability's, or a key of `attributes` or `content` is outside the
                capability's namespace.
        """
        self._checked_capability_attributes(attributes, content)
        span = _tool_call_span_of(self._ctx)
        if span is not INVALID_SPAN:
            span.set_attributes(dict(_with_content(self._ctx.trace_include_content, attributes, content) or {}))

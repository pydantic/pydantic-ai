"""Spans on a run's tracer that record content only when the run allows it.

Public as `RunContext.instrumentation`, a `RunInstrumentation`, for capabilities.
"""

from __future__ import annotations as _annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, NamedTuple

from opentelemetry.trace import INVALID_SPAN, Link, NoOpTracer, Span, Tracer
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

__all__ = ('RunInstrumentation', 'bind_tool_call_span')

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


_bound_tool_call: ContextVar[_BoundToolCall | None] = ContextVar('pydantic_ai.bound_tool_call', default=None)


@contextmanager
def bind_tool_call_span(span: Span, *, run_id: str | None) -> Generator[None]:
    """Make `span` what `RunInstrumentation.annotate_tool_call` writes to for this run's tool call.

    The binding lasts for the span's lifetime.
    """
    token = _bound_tool_call.set(_BoundToolCall(span, run_id))
    try:
        yield
    finally:
        _bound_tool_call.reset(token)


@contextmanager
def _open_span(
    traced_run: _TracedRun | None,
    name: str,
    *,
    attributes: Mapping[str, AttributeValue] | None,
    content: Mapping[str, AttributeValue] | None,
    links: Sequence[Link] = (),
) -> Generator[Span]:
    if traced_run is None:
        yield INVALID_SPAN
        return
    with start_as_current_span(
        traced_run.tracer,
        name,
        attributes=_with_content(traced_run.include_content, attributes, content),
        links=links,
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
            capability_id = ctx._calling_capability_id()  # pyright: ignore[reportPrivateUsage]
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

        Raises:
            UserError: If the context isn't a capability's, or a key of `attributes` or `content` is outside the
                capability's namespace.
        """
        capability_attributes = self._checked_capability_attributes(attributes, content)
        with _open_span(
            _traced_run_of(self._ctx),
            name,
            attributes={**(attributes or {}), **capability_attributes},
            content=content,
            links=links,
        ) as span:
            yield span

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
        decision to spans it is about without making them its parent. In a Temporal workflow, from `wrap_run` on, a
        decision made again during replay is not exported again.

        Raises:
            UserError: If the context isn't a capability's, or a key of `attributes` or `content` is outside the
                capability's namespace.
        """
        capability_attributes = self._checked_capability_attributes(attributes, content)
        if (traced_run := _traced_run_of(self._ctx)) is not None:
            with start_as_current_span(
                traced_run.tracer,
                name,
                attributes=_with_content(
                    traced_run.include_content, {**(attributes or {}), **capability_attributes}, content
                ),
                links=links,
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

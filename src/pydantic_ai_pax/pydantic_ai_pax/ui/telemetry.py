"""UI interaction telemetry: shared UI helpers say what the user did, and a subscribed Logfire instance exports it.

Nothing is recorded until a sink subscribes. The built-in `observability` plugin subscribes its own instance when
it starts, and unsubscribes before it shuts that instance down. UI records and spans need its `ui_events`
setting; `handled_error`, for failures Pax shows the user and recovers from, does not. Every span and log uses
the `pax` instrumentation scope, like everything else Pax emits itself.

Instrument the shared chokepoints (`run_worker`, `Commands.execute_async`, `FieldMenu`, the plugin loader,
`/keys`, the prompt editor) rather than individual menus, so a new menu is covered without extra code.
Attributes name what was chosen (a command, a menu, a setting, a plugin, a key's name), not what was typed:
secrets and free-text values stay out. The one exception is a submitted prompt's text, added through
`prompt_text` only when the subscriber records message content, as agent spans do.
"""

from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import Literal

import logfire
from opentelemetry.context import Context
from opentelemetry.trace import Link, Span, SpanKind, Tracer, TracerProvider, get_current_span, use_span
from opentelemetry.util.types import Attributes

from pydantic_ai._instrumentation import record_exception, record_uncaught_errors, set_error_status

Attribute = str | int | float | bool
SCOPE = 'pax'
"""The instrumentation scope for everything Pax emits itself: session roots, UI records, and handled errors."""

NAMES = frozenset(
    {'command', 'menu', 'field', 'choice', 'setting', 'plugin', 'label', 'key_name', 'new_key_name', 'event'}
)
"""Attributes that only ever hold names and listed choices, which `keep_names` exempts from scrubbing."""
PROMPT = 'prompt'
"""The submitted prompt, which `keep_names` also keeps: agent spans carry the same text unscrubbed."""
MAX_CONTENT_CHARS = 64_000
"""Typed text beyond this is cut, so a huge paste cannot make the exporter drop the whole record."""


@dataclass(kw_only=True)
class _Sink:
    instance: logfire.Logfire
    root: Callable[[], Span | None]
    include_content: bool
    ui_events: bool


_sinks: list[_Sink] = []
"""Subscribed instances, newest last; handled errors go to the newest, UI telemetry to the newest with `ui_events`."""
_EMITTING: ContextVar[bool] = ContextVar('_EMITTING', default=False)
"""Set while a UI record is handed to its sink, which is when Logfire scrubs it: `keep_names` checks it."""


def subscribe(
    sink: logfire.Logfire,
    *,
    root: Callable[[], Span | None] = lambda: None,
    include_content: bool = False,
    ui_events: bool = True,
) -> Callable[[], None]:
    """Send telemetry to `sink` until the returned function is called; calling it again does nothing.

    The caller supplies an instance in `SCOPE`. Handled errors go to the most recently subscribed instance, and UI
    telemetry to the most recent one with `ui_events`, so each destination gets whole, correctly nested traces; when
    it unsubscribes, the previous one takes over. Without `include_content`, handled errors keep only the exception's
    type and `prompt_text` adds nothing, like `InstrumentationSettings.include_content`. With `ui_events=False`,
    `sink` gets no UI telemetry, but still gets handled errors, and `conversation_selected` still calls `root`.
    """
    subscribed = _Sink(instance=sink, root=root, include_content=include_content, ui_events=ui_events)
    _sinks.append(subscribed)

    def unsubscribe() -> None:
        if subscribed in _sinks:
            _sinks.remove(subscribed)

    return unsubscribe


def conversation_selected() -> None:
    """Call every subscriber's `root` once startup has selected the conversation to resume.

    A session root opened before then has a provisional ID; binding it right away makes the running session
    findable by its saved ID, instead of only once a turn runs or Pax exits.
    """
    for sink in list(_sinks):
        sink.root()


def _newest() -> _Sink | None:
    return next((sink for sink in reversed(_sinks) if sink.ui_events), None)


@contextmanager
def parent_span(root: Span | None) -> Generator[None]:
    """Use the session root unless the current span already belongs to its trace."""
    if root is None or get_current_span().get_span_context().trace_id == root.get_span_context().trace_id:
        yield
    else:
        with use_span(root, record_exception=False, set_status_on_exception=False):
            yield


@contextmanager
def _exempt() -> Generator[None]:
    token = _EMITTING.set(True)
    try:
        yield
    finally:
        _EMITTING.reset(token)


def prompt_text(text: str) -> dict[str, Attribute]:
    """A submitted prompt as the `PROMPT` attribute, cut to `MAX_CONTENT_CHARS`, if the subscriber records content."""
    sink = _newest()
    if sink is None or not sink.include_content:
        return {}
    return {PROMPT: text[:MAX_CONTENT_CHARS]}


def record(msg_template: str, /, **attributes: Attribute) -> None:
    """Log one UI interaction, such as a setting change or a key saved."""
    if (sink := _newest()) is not None:
        with parent_span(sink.root()), _exempt():
            sink.instance.log('info', msg_template, attributes=dict(attributes))


def handled_error(msg_template: str, error: BaseException, /, **attributes: Attribute) -> None:
    """Log a failure Pax showed the user and recovered from, at `error` level; see `log_error`.

    It nests under the current span when that belongs to the session, such as a command's UI span, and under the
    session root otherwise. Unlike UI records it does not need `ui_events`. Only the `NAMES` attributes are exempt
    from scrubbing, as for UI records.
    """
    if _sinks:
        sink = _sinks[-1]
        with parent_span(sink.root()):
            log_error(sink.instance, msg_template, error, content=sink.include_content, attributes=attributes)


def log_error(
    instance: logfire.Logfire,
    msg_template: str,
    error: BaseException,
    *,
    content: bool,
    attributes: Mapping[str, Attribute] | None = None,
) -> None:
    """Log `error` at `error` level with ERROR status and an `exception` event holding its message and traceback.

    Both can quote a prompt or a pasted secret, so without `content` the event keeps only the exception's type,
    as core `Instrumentation` does on agent spans with `include_content=False`. That record is an error-level
    span with no duration, since a Logfire log cannot carry an event without the exception's message.
    Its `NAMES` attributes, such as the failing plugin's, are exempt from scrubbing, as for UI records.
    """
    with _exempt():
        if content:
            instance.log('error', msg_template, attributes=dict(attributes or {}), exc_info=error)
            return
        with _open(instance, msg_template, dict(attributes or {}), level='error'):
            current = get_current_span()
            record_exception(current, error, include_content=False, escaped=False)
            set_error_status(current, error, include_content=False)


class UISpan:
    """The open span, if anything is subscribed; `set` adds what is only known at the end, such as a cancel."""

    def __init__(self, span: logfire.LogfireSpan | None) -> None:
        """Wrap the span; `None` when nothing is subscribed."""
        self._span = span

    def set(self, key: str, value: Attribute) -> None:
        """Set `key` on the span."""
        if self._span is not None:
            self._span.set_attribute(key, value)


@contextmanager
def span(msg_template: str, /, **attributes: Attribute) -> Generator[UISpan]:
    """Time a UI interaction that contains others, such as a command that opens a menu.

    Spans nest: a menu opened by a command, and the setting it changes, land under that command's span.
    An exception propagates, but the span records only its type as `error`: messages can quote what was typed,
    such as a token a plugin's settings rejected.
    """
    sink = _newest()
    if sink is None:
        yield UISpan(None)
        return
    with parent_span(sink.root()):
        with _exempt():
            opened = _open(sink.instance, msg_template, attributes).__enter__()
        ui = UISpan(opened)
        try:
            yield ui
        except BaseException as exc:
            ui.set('error', type(exc).__name__)
            raise
        finally:
            with _exempt():
                opened.__exit__(None, None, None)


def _open(
    sink: logfire.Logfire,
    msg_template: str,
    attributes: dict[str, Attribute],
    *,
    level: Literal['error'] | None = None,
) -> logfire.LogfireSpan:
    # Every underscored option is spelled out, so no attribute can be mistaken for one.
    return sink.span(
        msg_template,
        _tags=(),
        _span_name=None,
        _level=level,
        _links=(),
        _span_kind=SpanKind.INTERNAL,
        **attributes,
    )


def operation_name(operation: object) -> str:
    """A stable, readable id for the callable behind a menu, such as `ui.menus.model_picker:model_command`.

    Menus are opened through lambdas and partials, so the id is where that callable was written:
    `<locals>` and `<lambda>` are dropped, and so is the `pydantic_ai_pax.` prefix.
    """
    while isinstance(operation, partial):
        operation = operation.func
    module: object = getattr(operation, '__module__', None)
    qualname: object = getattr(operation, '__qualname__', None)
    if not isinstance(qualname, str):
        qualname = type(operation).__qualname__
    path = '.'.join(part for part in qualname.split('.') if part not in ('<locals>', '<lambda>'))
    prefix = module.removeprefix('pydantic_ai_pax.') if isinstance(module, str) else ''
    return f'{prefix}:{path}' if prefix else path


class _ContentFreeTracer(Tracer):
    """A tracer whose context-managed spans record a failure as its type alone, with no message or traceback."""

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer

    def start_span(
        self,
        name: str,
        context: Context | None = None,
        kind: SpanKind = SpanKind.INTERNAL,
        attributes: Attributes = None,
        links: Sequence[Link] | None = None,
        start_time: int | None = None,
        record_exception: bool = True,
        set_status_on_exception: bool = True,
    ) -> Span:
        return self._tracer.start_span(
            name, context, kind, attributes, links, start_time, record_exception, set_status_on_exception
        )

    @contextmanager
    def start_as_current_span(  # pyright: ignore[reportIncompatibleMethodOverride] -- the base's context manager type is private to OTel.
        self,
        name: str,
        context: Context | None = None,
        kind: SpanKind = SpanKind.INTERNAL,
        attributes: Attributes = None,
        links: Sequence[Link] | None = None,
        start_time: int | None = None,
        record_exception: bool = True,
        set_status_on_exception: bool = True,
        end_on_exit: bool = True,
    ) -> Generator[Span]:
        with self._tracer.start_as_current_span(
            name,
            context,
            kind,
            attributes,
            links,
            start_time,
            record_exception=False,
            set_status_on_exception=False,
            end_on_exit=end_on_exit,
        ) as span:
            with record_uncaught_errors(span, include_content=False):
                yield span


class ContentFreeTracerProvider(TracerProvider):
    """The `tracer_provider` for an instrumentor whose spans can carry a failure's message, such as HTTP clients.

    A transport can echo a request header value in the message, and the traceback repeats it. The instrumentor
    opens each span with `start_as_current_span`, which records the exception and describes the ERROR status
    with its message, so only a tracer that takes over both jobs keeps the text out.
    """

    def __init__(self, provider: TracerProvider) -> None:
        self._provider = provider

    def get_tracer(
        self,
        instrumenting_module_name: str,
        instrumenting_library_version: str | None = None,
        schema_url: str | None = None,
        attributes: Attributes = None,
    ) -> Tracer:
        return _ContentFreeTracer(
            self._provider.get_tracer(instrumenting_module_name, instrumenting_library_version, schema_url, attributes)
        )


def keep_names(match: logfire.ScrubMatch) -> object:
    """A Logfire scrubbing callback that keeps UI telemetry's names, which can look like secrets but are not.

    A setting such as `sessions.naming`, a key's name such as `OPENAI_API_KEY`, or a field such as `auth` trips
    Logfire's default patterns. Only the top-level `NAMES` attributes of UI records, and the message placeholders
    filled from them, are kept, along with `PROMPT`, whose words would otherwise trip the same patterns ("the
    session bug"). Everything else, including every agent span, is scrubbed as usual.
    """
    if (
        _EMITTING.get()
        and len(match.path) == 2
        and match.path[0] in ('attributes', 'message')
        and (match.path[1] in NAMES or match.path[1] == PROMPT)
    ):
        return match.value
    return None


# TODO(v3): remove the `UiSpan` alias and this `__getattr__`.
def __getattr__(name: str) -> object:
    if name == 'UiSpan':
        import warnings

        from pydantic_ai.exceptions import PydanticAIDeprecationWarning

        warnings.warn(
            '`UiSpan` has been renamed to `UISpan`. '
            'Update your imports; this deprecated alias will be removed in a future release.',
            PydanticAIDeprecationWarning,
            stacklevel=2,
        )
        return UISpan
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

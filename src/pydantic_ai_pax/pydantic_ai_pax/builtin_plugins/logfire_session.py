"""A plugin-owned session root, shared by UI events and agent instrumentation."""

import asyncio
import os
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4
from weakref import ref

import logfire
from anyio import move_on_after, run_process, to_thread
from opentelemetry.context import Context
from opentelemetry.trace import NonRecordingSpan, Span, SpanContext, get_current_span, set_span_in_context

from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, Instrumentation, WrapRunHandler
from pydantic_ai_pax.plugins import SessionEndReason
from pydantic_ai_pax.runtime.git_command import without_api_keys
from pydantic_ai_pax.runtime.processes import git_executable
from pydantic_ai_pax.ui.telemetry import SCOPE, parent_span

_TRACINGS: list[ref['SessionTracing']] = []
"""Every started session tracing, weakly: each enabled copy of the `observability` plugin has one."""
ROOT_LIFETIME = 12 * 60 * 60
"""Seconds a session root stays open: Logfire rejects a span that started more than a day before it is exported."""


def _live_tracings() -> list['SessionTracing']:
    live = [tracing for weak in _TRACINGS if (tracing := weak()) is not None]
    _TRACINGS[:] = [ref(tracing) for tracing in live]
    return live


@dataclass(kw_only=True)
class SessionTracing(AbstractCapability[None]):
    """Keep agent runs under the session without replacing a nested run's parent."""

    instance: logfire.Logfire
    session_id: Callable[[], str | None]
    email: Callable[[], str | None] = lambda: None
    """The current session's user email, when known, which identifies the user on roots only."""
    id: str | None = 'pax_session_tracing'
    attributes: Mapping[str, str] = field(default_factory=dict[str, str])
    """Session-wide attributes, such as the managed settings file's: on the session root and each run's span.

    Not baggage, which an instrumented HTTP client sends in a `baggage` header on every request.
    """
    _loop: asyncio.AbstractEventLoop | None = field(default=None, init=False)
    """The loop the session started on, while it is active."""
    _rotation: asyncio.TimerHandle | None = field(default=None, init=False)
    _roots: dict[str, Span] = field(default_factory=dict[str, Span], init=False)
    _left: dict[str, SpanContext] = field(default_factory=dict[str, SpanContext], init=False)
    """The ended roots of conversations the shell left, so resuming one continues its trace until `ROOT_LIFETIME`."""
    _turns: dict[str, SpanContext] = field(default_factory=dict[str, SpanContext], init=False)
    """Each conversation's latest run span, by `agent_session_id`."""
    _fallback_id: str = field(default_factory=lambda: str(uuid4()), init=False)
    # Bounded: a nested run's error that its parent handled never reaches a turn's end to be looked up.
    _run_errors: deque[Exception] = field(default_factory=lambda: deque[Exception](maxlen=16), init=False)

    def start(self) -> None:
        """Open the current conversation's root."""
        if self not in _live_tracings():
            _TRACINGS.append(ref(self))
        self._loop = asyncio.get_running_loop()
        self.root()

    def root(self) -> Span | None:
        """Reuse the conversation's root; a conversation resumed in this shell gets one under its left root.

        A root ended by `ROOT_LIFETIME` is still returned inside its own trace, so a run that was under way keeps
        its nesting; anything else gets a new root for the same conversation.
        """
        loop = self._loop
        if loop is None:
            return None
        session_id = self._bind_identity()
        email = self.email()
        current = self._roots.get(session_id)
        if current is None or (
            not current.is_recording()
            and get_current_span().get_span_context().trace_id != current.get_span_context().trace_id
        ):
            left = self._left.get(session_id)
            root = (
                self.instance.config.get_tracer_provider()
                .get_tracer(SCOPE)
                .start_span(
                    'Pax session',
                    context=Context() if left is None else set_span_in_context(NonRecordingSpan(left), Context()),
                    attributes={
                        'agent_session_id': session_id,
                        'logfire.msg': 'Pax session',
                        'logfire.tags': _tags(email),
                        **self.attributes,
                        **_user(email),
                    },
                )
            )
            self._roots[session_id] = root
            # Also before `--resume` picks the conversation, or for a host with no saved conversations: the email
            # is known now, and binding the root to its conversation, when startup selects it, announces it again.
            self._announce(root, session_id, email)
            # Roots also open on worker threads, such as for a UI record, so the timer is set from the loop.
            loop.call_soon_threadsafe(self._schedule_rotation)
        return self._roots[session_id]

    def switch(self, held: set[str]) -> None:
        """End the roots of conversations neither current nor `held` by a live session, to continue them on resume."""
        held = {*held, self._bind_identity(), self._fallback_id}
        for left, span in tuple(self._roots.items()):
            if left not in held:
                del self._roots[left]
                if span.is_recording():
                    self._left.setdefault(left, span.get_span_context())
                    span.end()

    def identify(self, held: set[str], email: str) -> None:
        """Tag the open roots of `held` conversations that opened before their user's `email` was known."""
        for session_id in held:
            root = self._roots.get(session_id)
            if root is not None and root.is_recording():
                root.set_attributes({'logfire.tags': _tags(email), **_user(email)})
                self._announce(root, session_id, email)

    def forget(self, conversation_id: str) -> None:
        """Drop a deleted or reused conversation's left root and latest run, so a new one with its ID starts afresh."""
        self._left.pop(conversation_id, None)
        self._turns.pop(conversation_id, None)

    def turn(self) -> tuple[SpanContext, SpanContext | None] | None:
        """The current conversation's root and, once one ran under it, its latest run; `None` before a root opens.

        Only reads: a root ended by `ROOT_LIFETIME` is still the trace of a run under way.
        """
        session_id = self.session_id() or self._fallback_id
        root = self._roots.get(session_id) if self._loop is not None else None
        if root is None:
            return None
        trace = root.get_span_context()
        run = self._turns.get(session_id)
        return trace, run if run is not None and run.trace_id == trace.trace_id else None

    def _schedule_rotation(self) -> None:
        if self._loop is not None and self._rotation is None:
            self._rotation = self._loop.call_later(ROOT_LIFETIME, self._rotate)

    def _rotate(self) -> None:
        """End every open root while Logfire still accepts it, even in a session left idle until exit."""
        self._rotation = None
        self._left.clear()
        # A snapshot: a worker thread can open a root meanwhile.
        for span in tuple(self._roots.values()):
            if span.is_recording():
                span.end()
        for session_id in self._turns.keys() - self._roots.keys():
            del self._turns[session_id]

    def _announce(self, root: Span, session_id: str, email: str | None) -> None:
        """Log the root's identity now: a span is exported only when it ends, which may be only at exit."""
        with parent_span(root):
            # `tags=`, not a `logfire.tags` attribute, which `log` would serialize to a JSON string.
            self.instance.log(
                'info',
                'Pax session opened',
                attributes={'agent_session_id': session_id, **_user(email)},
                tags=_tags(email),
            )

    def _bind_identity(self) -> str:
        session_id = self.session_id() or self._fallback_id
        if (
            session_id != self._fallback_id
            and (pending := self._roots.pop(self._fallback_id, None)) is not None
            and pending.is_recording()
        ):
            # Startup UI records can precede --resume selection; keep their parent and bind it once known.
            pending.set_attribute('agent_session_id', session_id)
            self._roots[session_id] = pending
            self._announce(pending, session_id, self.email())
        return session_id

    def end(self, reason: SessionEndReason) -> None:
        self._bind_identity()
        self._loop = None
        if self._rotation is not None:
            self._rotation.cancel()
            self._rotation = None
        _TRACINGS[:] = [weak for weak in _TRACINGS if weak() is not self]
        for span in self._roots.values():
            if span.is_recording():
                span.set_attribute('reason', reason)
                span.end()
        self._roots.clear()
        self._left.clear()
        self._turns.clear()

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost', wraps=(Instrumentation,))

    @classmethod
    def combine(cls, capabilities: Sequence[AbstractCapability[None]]) -> AbstractCapability[None]:
        """Match instrumentation's last-instance precedence, preserving that instance's live roots."""
        return capabilities[-1]

    def raised_in_run(self, error: BaseException) -> bool:
        """Whether `error` left an agent run, so the `Instrumentation` this wraps recorded it on the run's span.

        A match is forgotten, so the same exception raised again outside a run is not mistaken for this one.
        """
        for index, raised in enumerate(self._run_errors):
            if raised is error:
                del self._run_errors[index]
                return True
        return False

    async def before_run(self, ctx: RunContext[None]) -> None:
        """Remember the conversation's run, whose span `Instrumentation` opened, as its latest turn."""
        run_span = get_current_span()
        run_span.set_attributes(self.attributes)
        run = run_span.get_span_context()
        session_id = self.session_id()
        if run.is_valid and session_id is not None and ctx.conversation_id == session_id:
            self._turns[session_id] = run

    async def wrap_run(self, ctx: RunContext[None], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        with parent_span(self.root()):
            try:
                return await handler()
            except Exception as exc:
                # Every enabled copy of the plugin looks the error up at turn end, but `combine` keeps only the last
                # copy's `wrap_run`, so this one tells them all.
                for tracing in _live_tracings():
                    tracing._run_errors.append(exc)
                raise


def _tags(email: str | None) -> list[str]:
    return [email] if email else []


def _user(email: str | None) -> dict[str, str]:
    return {'user.email': email} if email else {}


async def git_email(*, cwd: Path) -> str | None:
    """Read the Git author email configured for `cwd`, without making telemetry depend on Git."""
    with move_on_after(2):
        try:
            git = await to_thread.run_sync(git_executable, abandon_on_cancel=True)
            result = await run_process(
                [git, 'config', '--get', 'user.email'], cwd=cwd, env=without_api_keys(os.environ), check=False
            )
        except OSError:
            return None
        if result.returncode == 0:
            return result.stdout.decode(errors='replace').strip() or None
    return None

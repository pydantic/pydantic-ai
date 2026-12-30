"""Fan messages out to the connected browsers, and answer `ask_user` questions from whichever side answers first.

Each browser watches some live sessions, by conversation ID: it gets their messages and the global
ones. One that never says which watches the default session, as every browser did before Pax ran several.
"""

import asyncio
from collections.abc import Awaitable, Callable, Generator, Iterable, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from uuid import uuid4

import anyio

from pydantic_ai.messages import ToolCallPart
from pydantic_ai_harness.ask_user import Answerer, AskUserAnswer, AskUserRequest, AskUserResponse, check_response
from pydantic_ai_harness.permissions import PermissionDecision, PermissionRequest
from pydantic_ai_harness.plan_mode import PlanApprovalDecision, PlanApprovalRequest
from pydantic_ai_harness.sub_agents import DelegationTasks
from pydantic_ai_pax.builtin_plugins.web.protocol import (
    ApprovalInfo,
    Diff,
    QuestionAsked,
    QuestionClosed,
    Questions,
    ServerMessage,
    SessionMessage,
    Snapshot,
    dump,
    dump_session,
    questions_info,
)
from pydantic_ai_pax.runtime.permissions import (
    PLAN_APPROVAL_WAIT,
    TOOL_APPROVAL_WAIT,
    approval_action,
    approval_question,
    approval_reason,
    call_approval_question,
    decision,
    proposed_diff,
    wait_for_approval,
)
from pydantic_ai_pax.runtime.plan_mode import plan_approval_decision, plan_approval_question
from pydantic_ai_pax.ui.rendering.tool_output import escape_unprintable

QUEUE_LIMIT = 10_000
"""Messages a browser may fall behind by before it is told to reconnect, so a stalled tab cannot hold a whole session."""
RESYNC = ''
"""Queued in place of what a browser missed: it reconnects and starts from a fresh snapshot."""


@dataclass(eq=False, kw_only=True)
class Client:
    """One connected browser: its queue of JSON messages and the sessions it watches."""

    queue: asyncio.Queue[str] = field(default_factory=asyncio.Queue[str])
    watching: set[str] | None = None
    """Conversation IDs; `None` until it sends `watch`, meaning the default session."""
    shown: str | None = None
    """The conversation it shows, the first it watches, which archiving and deleting refuse."""
    unwatch: dict[str, Callable[[], None]] = field(default_factory=dict[str, Callable[[], None]])
    """What stops counting it as a watcher of each live session it watches, by `LiveSession.id`."""

    def watches(self, session: str, *, default: str | None) -> bool:
        return session == default if self.watching is None else session in self.watching


class Hub:
    """The connected browsers, all on the shell's event loop; publishing never waits for one."""

    def __init__(self, *, default: Callable[[], str | None] = lambda: None) -> None:
        """`default` names the conversation of the session a browser that sent no `watch` follows."""
        self._clients: set[Client] = set()
        self.default = default

    @property
    def clients(self) -> int:
        """How many browsers are connected."""
        return len(self._clients)

    def connected(self) -> list[Client]:
        return list(self._clients)

    def watchers(self, session: str) -> list[Client]:
        """The browsers watching the session holding conversation `session`."""
        default = self.default()
        return [client for client in self._clients if client.watches(session, default=default)]

    def publish(self, message: ServerMessage) -> None:
        """Queue a global message for every browser."""
        if self._clients:
            self.send(self.connected(), dump(message))

    def publish_session(self, message: SessionMessage | Snapshot, *, session: str) -> None:
        """Queue a message about the session holding conversation `session` for the browsers watching it."""
        if clients := self.watchers(session):
            self.send(
                clients, dump(message) if isinstance(message, Snapshot) else dump_session(message, session=session)
            )

    def rename(self, old: str, new: str) -> None:
        """A session switched from conversation `old` to `new`: the browsers watching it watch `new` now."""
        for client in self._clients:
            if client.watching is not None and old in client.watching:
                client.watching.discard(old)
                client.watching.add(new)
            if client.shown == old:
                client.shown = new

    def send(self, clients: Iterable[Client], text: str) -> None:
        """Queue `text` for `clients`; one too far behind is dropped and told to reconnect."""
        for client in clients:
            queue = client.queue
            if queue.qsize() < QUEUE_LIMIT - 1:
                queue.put_nowait(text)
                continue
            while not queue.empty():
                queue.get_nowait()
            queue.put_nowait(RESYNC)
            self._clients.discard(client)

    @contextmanager
    def subscribe(self) -> Generator[Client]:
        """Receive what is published while the block runs."""
        client = Client()
        self._clients.add(client)
        try:
            yield client
        finally:
            self._clients.discard(client)


@dataclass(kw_only=True)
class _Open:
    questions: Questions
    request: AskUserRequest
    answered: asyncio.Future[AskUserResponse]
    session: str | None


class BrowserAnswerer:
    """An `Answerer` that shows each question in the browser and races the terminal picker, when there is one.

    Whichever side answers first wins and the other closes, so a question asked while the user sits at
    either the terminal or the browser can be answered there. Each question belongs to the session
    `session` names as it is asked, so only that session's watchers see it.
    """

    def __init__(
        self,
        *,
        publish: Callable[[QuestionAsked | QuestionClosed, str | None], None],
        terminal: Answerer | None,
        session: Callable[[], str | None] = lambda: None,
        terminal_approval: Callable[[PermissionRequest], Awaitable[AskUserResponse]] | None = None,
        terminal_plan_approval: Callable[[PlanApprovalRequest], Awaitable[AskUserResponse]] | None = None,
    ) -> None:
        """`publish` takes each message with the conversation ID of the session asking, from `session`.

        `terminal_approval` and `terminal_plan_approval` race the browser in the terminal, as `terminal` does.
        """
        self._publish = publish
        self._terminal = terminal
        self._terminal_approval = terminal_approval
        self._terminal_plan_approval = terminal_plan_approval
        self._session = session
        self._open: dict[str, _Open] = {}

    @property
    def questions(self) -> list[Questions]:
        """The questions waiting for an answer, oldest first."""
        return [entry.questions for entry in self._open.values()]

    def asked(self, session: str) -> list[Questions]:
        """The questions the session holding conversation `session` waits on, oldest first."""
        return [entry.questions for entry in self._open.values() if entry.session == session]

    def answer(self, request_id: str, response: AskUserResponse) -> None:
        """Answer an open question; `LookupError` when it was answered or withdrawn already."""
        entry = self._open.get(request_id)
        if entry is None or entry.answered.done():
            raise LookupError('That question is no longer open.')
        entry.answered.set_result(response)

    def reply(
        self,
        request_id: str,
        answers: Sequence[AskUserAnswer] | None,
        *,
        session: str | None = None,
        answering_agent: str | None = None,
    ) -> None:
        """Answer an open question, or decline it with `None`; `ValueError` when the answers do not fit it.

        With `session`, only a question of that session's: another is `LookupError`, as if it were closed.
        With `answering_agent`, the asking model reads the answer as that agent's, not the user's, and an
        approval, which only the user can give, is refused with `ValueError`.
        """
        request = self.request(request_id, session=session)
        if answering_agent is not None and self._open[request_id].questions.needs_user_approval:
            raise ValueError('Only the user can answer an approval.')
        response = (
            AskUserResponse(cancelled=True, answering_agent=answering_agent)
            if answers is None
            else AskUserResponse(answers=tuple(answers), answering_agent=answering_agent)
        )
        check_response(request, response)
        self.answer(request_id, response)

    def request(self, request_id: str, *, session: str | None = None) -> AskUserRequest:
        """The request of the open question with this ID, of `session` when given; `LookupError` when it is not open."""
        entry = self._open.get(request_id)
        if entry is None or (session is not None and entry.session != session):
            raise LookupError('That question is no longer open.')
        return entry.request

    async def __call__(self, request: AskUserRequest, /) -> AskUserResponse:
        return await self._ask(request, terminal=None if self._terminal is None else partial(self._terminal, request))

    async def approve(self, request: PermissionRequest) -> PermissionDecision:
        """Ask whether a call `/permissions` holds may run, as an approval card here and a question in the terminal."""
        # Escaped in this copy only: the held call runs with its arguments as they are.
        subject = escape_unprintable(request.subject)
        diff = proposed_diff(request)
        approval = ApprovalInfo(
            tool=escape_unprintable(request.call.tool_name),
            action=approval_action(request),
            subject=subject,
            reason=escape_unprintable(approval_reason(request)),
            diff=None if diff is None else Diff(path=subject, diff=escape_unprintable(diff)),
        )
        terminal = None if self._terminal_approval is None else partial(self._terminal_approval, request)
        response = await self._ask(
            approval_question(request), approval=approval, approval_wait=TOOL_APPROVAL_WAIT, terminal=terminal
        )
        return decision(response)

    async def approve_plan(self, request: PlanApprovalRequest) -> PlanApprovalDecision:
        """Ask whether a proposed plan is approved, in the browser and racing the terminal when present."""
        terminal = None if self._terminal_plan_approval is None else partial(self._terminal_plan_approval, request)
        response = await self._ask(plan_approval_question(request), approval_wait=PLAN_APPROVAL_WAIT, terminal=terminal)
        return plan_approval_decision(response)

    async def approve_call(self, call: ToolCallPart) -> PermissionDecision:
        """Ask whether a held call `/permissions` does not hold may run, such as a `requires_approval=True` tool's."""
        request = call_approval_question(call)
        terminal = None if self._terminal is None else partial(self._terminal, request)
        return decision(await self._ask(request, approval_wait=TOOL_APPROVAL_WAIT, terminal=terminal))

    async def _ask(
        self,
        request: AskUserRequest,
        *,
        terminal: Callable[[], Awaitable[AskUserResponse]] | None,
        approval: ApprovalInfo | None = None,
        approval_wait: str | None = None,
    ) -> AskUserResponse:
        child = DelegationTasks.child_id()
        # Each question gets its own ID, so two asked at once are always both shown and answered on their own.
        questions = questions_info(
            replace(request, id=uuid4().hex),
            asker=None if child is None else f'Task [{child[:8]}]',
            approval=approval,
            needs_user_approval=approval_wait is not None,
        )
        session = self._session()
        entry = _Open(
            questions=questions, request=request, answered=asyncio.get_running_loop().create_future(), session=session
        )
        self._open[questions.id] = entry
        try:
            with wait_for_approval(approval_wait) if approval_wait is not None else nullcontext():
                self._publish(QuestionAsked(questions=questions), session)
                if terminal is None:
                    return await entry.answered
                return await self._race(entry.answered, terminal)
        finally:
            del self._open[questions.id]
            self._publish(QuestionClosed(id=questions.id), session)

    async def _race(
        self, browser: asyncio.Future[AskUserResponse], terminal: Callable[[], Awaitable[AskUserResponse]]
    ) -> AskUserResponse:
        answers: list[AskUserResponse] = []
        async with anyio.create_task_group() as race:

            async def first(answer: Callable[[], Awaitable[AskUserResponse]]) -> None:
                answers.append(await answer())
                race.cancel_scope.cancel()

            async def from_browser() -> AskUserResponse:
                return await browser

            race.start_soon(first, from_browser)
            race.start_soon(first, terminal)
        return answers[0]

"""The orchestrator's tools: make a workspace, start a session in it with a prompt, watch it, follow up, and report back.

They work over the `worktrees` plugin's registry, whose settings are the kinds of workspace the model may
make. Each workspace's session is a live session of this Pax in its checkout, followed through
`local_client.LocalClient` as a page follows it, so the sidebar lists it under its repository like any
other. Only the orchestrator's own agent gets these tools (`web.orchestrator`), never a session's.

The orchestrator's prompts reach a session's model as messages from the peer `orchestrator`, through
`LiveSession.send_message`, and its answers as the orchestrator's: never as the user's own words, consent,
or approval.
"""

import asyncio
import functools
from collections import defaultdict
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, ParamSpec

import anyio
from pydantic import BaseModel, TypeAdapter, ValidationError

from pydantic_ai import RunContext
from pydantic_ai.in_flight import InFlightWork
from pydantic_ai.messages import ModelRequest, ModelRequestPart, ToolReturnPart
from pydantic_ai_harness.ask_user import AskUserAnswer
from pydantic_ai_harness.peers import MAX_MESSAGE_BYTES
from pydantic_ai_pax.builtin_plugins.web.client import SessionView, WaitOutcome
from pydantic_ai_pax.builtin_plugins.web.local_client import LocalClient, live_session
from pydantic_ai_pax.builtin_plugins.web.locks import KeyedLocks
from pydantic_ai_pax.builtin_plugins.web.protocol import Item, QuestionInfo, Questions, SessionsChanged, TurnEnded
from pydantic_ai_pax.builtin_plugins.web.workspaces import required_workspaces, workspace_session
from pydantic_ai_pax.builtin_plugins.workspaces import Workspaces, describe
from pydantic_ai_pax.builtin_plugins.workspaces.manager import works_in
from pydantic_ai_pax.commands import expand_bare_command, is_command_input

if TYPE_CHECKING:
    from pydantic_ai_pax.builtin_plugins.web.service import WebService

ASK_USER_TOOL = 'ask_user_question'
CONNECT_TIMEOUT = 15.0
MAX_WAIT = 3600.0
ITEM_CHARS = 600
ANSWER_CHARS = 4000
SETTLE_GRACE = 0.5
TURN_KIND = 'pax_session_turn'
"""The `ctx.in_flight` kind of a workspace session's work an orchestrator run started, settled once the session is idle."""
APPROVAL_WAITS = 'A tool call or a plan waits for the user to approve it.'
SENDER = 'orchestrator'
"""The peer a session's model reads the orchestrator's prompts from."""
ANSWERING_AGENT = 'the orchestrator'
"""Who a session's model reads the orchestrator's answers to its questions from."""
ACCEPT_MESSAGES = 'sessions.accept_messages'
ACCEPT_MESSAGES_OFF = (
    '`sessions.accept_messages` is off. The user can turn it on with `/set sessions.accept_messages true`.'
)
"""Why a session refuses the orchestrator's prompts while the user-only setting is off."""


class SessionAnswer(BaseModel):
    """The answer to one question a session asks: labels of the options picked, or `custom` text instead."""

    header: str
    selected: list[str] = []
    custom: str | None = None


@dataclass(kw_only=True)
class _Link:
    """A workspace's session, followed in a task."""

    view: SessionView
    task: asyncio.Task[None]
    live_id: str
    users: int = 0
    """The tool calls using it now."""


def _cut(text: str, chars: int) -> str:
    text = text.strip()
    return text if len(text) <= chars else f'{text[:chars]}… ({len(text) - chars:,} more characters)'


def summarize(item: Item) -> str:
    """One item as a short line: what it is, then its text, cut to `ITEM_CHARS`."""
    if item.kind == 'tool':
        return f'- tool `{item.name}` ({item.state}): {_cut(item.args, 200)} -> {_cut(item.text, ITEM_CHARS)}'
    return f'- {item.kind}: {_cut(item.text, ITEM_CHARS)}'


def _asked(view: SessionView) -> str:
    """The session's questions, for `session_answer`, then the approvals that wait for the user."""
    lines: list[str] = []
    for request in view.questions.values():
        if not request.needs_user_approval:
            lines.append(f'Question request {request.id}:')
            lines += [_question(question) for question in request.questions]
    if approvals := _approvals(view):
        lines += [APPROVAL_WAITS, approvals]
    return '\n'.join(lines)


def _question(question: QuestionInfo) -> str:
    options = ', '.join(
        option.label + (f' ({option.description})' if option.description else '') for option in question.options
    )
    return (
        f'  - {question.header}: {question.question} Options{" (any of)" if question.multi_select else ""}: {options}'
    )


def _approvals(view: SessionView) -> str:
    """What each approval that waits for the user would allow: the call `/permissions` holds, or the plan."""
    return '\n'.join(_approval(request) for request in view.questions.values() if request.needs_user_approval)


def _approval(request: Questions) -> str:
    if (approval := request.approval) is None:
        return '  - ' + _cut(' '.join(question.question for question in request.questions), ITEM_CHARS)
    return f'  - `{approval.tool}` ({approval.action}): {_cut(approval.subject, ITEM_CHARS)}. {approval.reason}'


def _last_turn(view: SessionView) -> str:
    """How the last turn ended, with its error."""
    if (turn := view.last_turn) is None:
        return 'no turn ran'
    return turn.outcome + (f' ({turn.error})' if turn.error else '')


def _answer_of_last_turn(items: Sequence[Item]) -> str:
    """The last turn's final answer: the latest assistant text after its prompt; empty when it gave none."""
    last = next((item for item in reversed(items) if item.kind in ('user', 'assistant')), None)
    return last.text if last is not None and last.kind == 'assistant' else ''


def _timed_out(workspace: str, *, running: bool, approval: bool) -> str:
    """What `session_wait` says when the time is up: a delegated task can ask once its parent's turn has ended."""
    if approval and not running:
        return f'Workspace {workspace} is idle and waits for the user to approve a tool call or a plan in its session.'
    still_waits = f'\n{APPROVAL_WAITS}' if approval else ''
    return (
        f'Workspace {workspace} is still running. Wait again, `session_read` it, or `session_interrupt` it.'
        f'{still_waits}'
    )


_PICKED: TypeAdapter[dict[str, list[str]]] = TypeAdapter(dict[str, list[str]])


def confirmed(ctx: RunContext[None], workspace_id: str) -> bool:
    """Whether the user's latest pick of `Destroy ID` or `Keep ID` in this run's `ask_user_question` answers was `Destroy ID`.

    A later `Keep ID` takes an earlier `Destroy ID` back, and picking both is no confirmation.
    """
    destroy, keep = f'Destroy {workspace_id}', f'Keep {workspace_id}'
    approved = False
    # Relies on each orchestrator turn being a fresh run: history loaded from the saved chat has other run IDs. If a run
    # is ever resumed from saved state, take the answer from the in-memory result, not the file.
    for message in ctx.messages:
        if not isinstance(message, ModelRequest) or message.run_id != ctx.run_id:
            continue
        for part in message.parts:
            for labels in _picked(part).values():
                if destroy in labels or keep in labels:
                    approved = keep not in labels
    return approved


def _picked(part: ModelRequestPart) -> dict[str, list[str]]:
    """The labels picked for each question, when `part` is an `ask_user_question` answer; none otherwise."""
    if not isinstance(part, ToolReturnPart) or part.tool_name != ASK_USER_TOOL:
        return {}
    try:
        return _PICKED.validate_python(part.content)
    except ValidationError:  # Declined: the user picked nothing.
        return {}


_PROBLEMS = (LookupError, ValueError, RuntimeError, OSError)
"""What the workspace and session layers raise for a problem the model can act on, such as an unknown workspace."""
_BUGS = (KeyError, IndexError, NotImplementedError, RecursionError)
"""Subclasses of those that mean a bug here, which fails the turn instead."""
P = ParamSpec('P')


def reported(tool: Callable[P, Awaitable[str]]) -> Callable[P, Awaitable[str]]:
    """`tool`, with a problem the model can act on returned as an error line instead of failing the run."""

    @functools.wraps(tool)
    async def run(*args: P.args, **kwargs: P.kwargs) -> str:
        try:
            return await tool(*args, **kwargs)
        except _BUGS:
            raise
        except _PROBLEMS as exc:
            return f'Error: {exc}'

    return run


class WorkspaceTools:
    """The tools, and the workspaces' sessions they follow between calls."""

    def __init__(self, service: 'WebService') -> None:
        self.service = service
        self.links: dict[str, _Link] = {}
        self._locks = KeyedLocks[str]()
        """One per workspace, so tool calls the model makes at once follow its session once, not once each."""
        self._turns: dict[str, tuple[str, InFlightWork[None]]] = {}
        """Per workspace, the live session a run tracks and its work, until it settles."""
        self._reported: defaultdict[str, set[str]] = defaultdict(set[str])
        """Per workspace, the open approvals `session_wait` has reported, which it no longer returns for."""
        self._ended: dict[str, tuple[tuple[str, str, int], TurnEnded, list[Item]]] = {}
        """Per workspace no longer followed, how its last turn ended and its items, which a snapshot leaves out, by `_place`."""

    def workspaces(self) -> Workspaces:
        """The registry with the kinds the `worktrees` plugin is configured with; `RuntimeError` while it is off."""
        return required_workspaces(self.service.host.plugins)

    async def view(self, workspace_id: str, *, start: bool = False) -> SessionView:
        """The workspace's session, followed until `disconnect`; with `start`, a new one if it has none."""
        async with self._locks.hold(workspace_id):
            link = self.links.get(workspace_id)
            if link is not None and not link.view.closed and await self._in_checkout(workspace_id, link.live_id):
                return link.view
            await self.disconnect(workspace_id)
            channel = await workspace_session(self.service, workspace_id, start=start)
            view = SessionView(LocalClient(self.service, channel.session.id, answering_agent=ANSWERING_AGENT))
            task = asyncio.create_task(view.follow(), name=f'pax-orchestrator-{workspace_id}')
            self.links[workspace_id] = _Link(view=view, task=task, live_id=channel.session.id)
            with anyio.move_on_after(CONNECT_TIMEOUT):
                await view.ready()
            if view.session is None:
                await self.disconnect(workspace_id)
                raise RuntimeError(f'Could not follow the session of workspace {workspace_id}.')
            ended = self._ended.pop(workspace_id, None)
            if ended is not None and view.last_turn is None and ended[0] == _place(channel.session.id, view):
                view.last_turn, view.ended_turn = ended[1], ended[2]  # Nothing ran since.
            return view

    async def _in_checkout(self, workspace_id: str, live_id: str) -> bool:
        """Whether the live session still works in the checkout, which `/cd` or a `/resume` there may change.

        The session itself, not the view: it moves before its snapshot reaches the view.
        """
        session = live_session(self.service, live_id)
        # Only between the session closing and its view seeing it.
        if session is None:  # pragma: lax no cover
            return False
        return works_in(session.directory, (await self.workspaces().get(workspace_id)).path)

    @asynccontextmanager
    async def _using(self, workspace_id: str, *, start: bool = False) -> AsyncGenerator[SessionView]:
        """The workspace's session for one tool call, after which it is followed only while a tracked turn runs.

        Following counts as watching, which keeps an idle session from closing or being archived.
        """
        view = await self.view(workspace_id, start=start)
        link = self.links[workspace_id]
        link.users += 1
        try:
            yield view
        finally:
            link.users -= 1
            if self._release(workspace_id, link):
                await _stopped(link)

    def _release(self, workspace_id: str, link: _Link) -> bool:
        """Stop following the link once no tool call uses or opens it and no tracked turn runs; whether it stopped."""
        if (
            self.links.get(workspace_id) is not link
            or link.users
            or workspace_id in self._turns
            or workspace_id in self._locks
        ):
            return False
        del self.links[workspace_id]
        link.task.cancel()
        if link.view.last_turn is not None:
            self._ended[workspace_id] = (_place(link.live_id, link.view), link.view.last_turn, link.view.turn_items)
        return True

    async def disconnect(self, workspace_id: str) -> None:
        """Stop following a workspace's session, which stays open until it is idle."""
        if (link := self.links.pop(workspace_id, None)) is not None:
            link.task.cancel()
            await _stopped(link)

    async def close(self) -> None:
        """Stop following every workspace's session, and tracking its turn; forget which approvals were reported."""
        for workspace_id in list(self.links):
            await self.disconnect(workspace_id)
        for _, work in list(self._turns.values()):
            work.cancel()
        self._reported.clear()

    def _track(self, ctx: RunContext[None], workspace_id: str, live_id: str, *, starting: bool) -> None:
        """Track the workspace session's work in the run's `in_flight` as detached work, settled once the session is idle.

        With `starting`, the session is not busy yet with the turn a message woke it for, so it settles only
        once it has been busy since.
        """
        registry = ctx.in_flight
        if (tracked := self._turns.get(workspace_id)) is not None:
            tracked_id, old = tracked
            if tracked_id == live_id and old in registry.live(kind=TURN_KIND):
                return
            old.cancel()  # An earlier run's, or a replaced session's: it stops listening, and the session goes on.

        def untrack() -> None:
            unsubscribe()
            del self._turns[workspace_id]
            if (link := self.links.get(workspace_id)) is not None:
                self._release(workspace_id, link)

        busy = not starting

        def settle() -> None:
            nonlocal busy
            session = live_session(self.service, live_id)
            if session is not None and session.busy:
                busy = True
            elif session is None or busy:
                untrack()
                registry.settle(work)

        work = registry.register(kind=TURN_KIND, name=workspace_id, id=f'{TURN_KIND}:{workspace_id}', cancel=untrack)
        self._turns[workspace_id] = (live_id, work)
        unsubscribe = self.service.live.subscribe(settle)
        settle()

    def tools(self) -> list[Callable[..., Awaitable[str]]]:
        """Every tool, `reported`, for an agent."""
        return [
            reported(self.workspace_list),
            reported(self.workspace_create),
            reported(self.workspace_destroy),
            reported(self.session_start),
            reported(self.session_send),
            reported(self.session_read),
            reported(self.session_wait),
            reported(self.session_interrupt),
            reported(self.session_answer),
        ]

    # The tools. Each returns text for the model; a problem it can act on comes back as an error line.

    async def workspace_list(self) -> str:
        """List the workspaces, with their kind, branch, and folder, and the kinds you can make."""
        workspaces = self.workspaces()
        listing = await workspaces.listing()
        lines = [describe(workspace) for workspace in listing] or ['No workspaces yet.']
        return '\n'.join([*lines, f'Kinds: {", ".join(sorted(workspaces.kinds)) or "none"}.'])

    async def workspace_create(self, kind: str, repo: str = '', ref: str = '') -> str:
        """Make a workspace of `kind`: `repo` (a local path or a URL; empty for the kind's own) checked out at `ref`.

        `ref` is a branch, tag, or commit, such as `main`; empty for the kind's own or the repository's `HEAD`.
        The workspace gets a new branch. Nothing runs in it until `session_start`.
        """
        workspace = await self.workspaces().create(kind=kind, repo=repo, ref=ref, base=self.service.host.directory)
        self.service.hub.publish(SessionsChanged())  # The sidebar lists its checkout.
        return f'Created workspace {workspace.id} at {workspace.path} on branch {workspace.branch}.'

    async def workspace_destroy(self, ctx: RunContext[None], workspace: str) -> str:
        """Remove its checkout, closing the sessions working there first, unless its kind keeps it; then forget it.

        Only after the user picked `Destroy ID` in `ask_user_question`, with ID the workspace's.
        """
        if not confirmed(ctx, workspace):
            return (
                f'Not destroyed. Ask the user first with `ask_user_question`, offering `Destroy {workspace}` '
                f'and `Keep {workspace}`, and call this again only if they pick `Destroy {workspace}`.'
            )
        service = self.service
        # Neither a tool call nor the page opens its session again meanwhile.
        async with self._locks.hold(workspace), service.workspace_locks.hold(workspace):
            await self.disconnect(workspace)
            destroyed = await self.workspaces().destroy(workspace, live=service.live)
        if (tracked := self._turns.get(workspace)) is not None:
            tracked[1].cancel()  # Forgotten: a kept checkout's session goes on, untracked.
        self._reported.pop(workspace, None)
        self._ended.pop(workspace, None)
        service.hub.publish(SessionsChanged())
        kept = 'removed' if destroyed.teardown == 'remove' else 'kept'
        return f'Destroyed workspace {destroyed.id}; its checkout at {destroyed.path} was {kept}, its branch kept.'

    async def session_start(self, ctx: RunContext[None], workspace: str, prompt: str) -> str:
        """Start a session in the workspace, unless it has one, and send it `prompt`; then `session_wait`."""
        _prompt_only(prompt)
        if self.service.host.setting(ACCEPT_MESSAGES) is False:  # User-only, so a new session's too.
            raise RuntimeError(_refused(workspace, ACCEPT_MESSAGES_OFF))
        async with self._using(workspace, start=True) as view:
            self._send(ctx, workspace, view, prompt)
            assert view.session is not None, 'a followed view has its snapshot'
            return (
                f'Workspace {workspace} runs session {view.session.id}, listed in the sidebar under its repository; '
                'the prompt is sent. Wait with `session_wait`.'
            )

    async def session_send(self, ctx: RunContext[None], workspace: str, text: str) -> str:
        """Send another prompt to the workspace's session; a running turn reads it before it ends.

        A turn that is interrupted or fails first leaves it for the session's next turn.
        """
        _prompt_only(text)
        async with self._using(workspace) as view:
            self._send(ctx, workspace, view, text)
        return 'Sent. Wait with `session_wait`.'

    def _send(self, ctx: RunContext[None], workspace: str, view: SessionView, text: str) -> None:
        """Deliver `text` as the orchestrator's message, which the session's model never reads as its user's."""
        live_id = self.links[workspace].live_id
        session = self.service.live.get(live_id)
        try:
            delivered = session.send_message(text, sender=SENDER)
        except RuntimeError as exc:
            off = session.setting(ACCEPT_MESSAGES) is False
            raise RuntimeError(_refused(workspace, ACCEPT_MESSAGES_OFF if off else str(exc))) from exc
        view.sent_message(delivered)
        self._track(ctx, workspace, live_id, starting=delivered == 'started')

    async def session_read(self, workspace: str, last: int = 5) -> str:
        """The workspace's session in short: whether a turn runs, what it asks, and its `last` items."""
        async with self._using(workspace) as view:
            items = view.items
            title = view.session.title if view.session is not None else None
            lines = [f'Workspace {workspace}: {"a turn is running" if view.running else "idle"}; session {title!r}.']
            if view.last_turn is not None:
                lines.append(f'Last turn: {_last_turn(view)}.')
            if asked := _asked(view):
                lines.append(asked)
            shown = items[-last:] if last > 0 else []
            lines.append(f'Last {len(shown)} of {len(items)} items:')
            lines += [summarize(item) for item in shown]
            return '\n'.join(lines)

    async def session_wait(self, ctx: RunContext[None], workspace: str, timeout: float = 300) -> str:
        """Wait up to `timeout` seconds until the turn ends or the session asks something; then its final answer.

        It also returns when a tool call or a plan first waits for the user's approval. The reply also names the
        other workspaces this run prompted that are still busy.
        """
        async with self._using(workspace) as view:
            live_id, reported = self.links[workspace].live_id, self._reported[workspace]
            reported.intersection_update(view.questions)
            turns = ctx.in_flight.live(kind=TURN_KIND)
            turn = next((work for work in turns if work.name == workspace), None)
            outcome = await view.wait(timeout=min(max(timeout, 0), MAX_WAIT), ignoring=reported)
            if outcome == 'idle' and turn is not None:
                # The session goes idle just after its page hears the turn end, or stays busy with a command.
                with anyio.move_on_after(SETTLE_GRACE):
                    await turn.wait()
                # Another turn may have started meanwhile.
                outcome = await view.wait(timeout=0, ignoring=reported)
            running = [work.name for work in ctx.in_flight.live(kind=TURN_KIND) if work.name != workspace]
            return await self._waited(workspace, live_id, view, outcome) + (
                f'\nStill running: workspaces {", ".join(running)}.' if running else ''
            )

    async def _waited(self, workspace: str, live_id: str, view: SessionView, outcome: WaitOutcome) -> str:
        approvals = [request.id for request in view.questions.values() if request.needs_user_approval]
        if outcome == 'asking':
            self._reported[workspace].update(approvals)
            if view.questions and all(request.needs_user_approval for request in view.questions.values()):
                return (
                    f'Workspace {workspace} waits for the user to approve a tool call or a plan, which only they can do, in its '
                    'session. Tell them; `session_wait` then keeps waiting until they have answered and the session moves on.\n'
                    f'{_approvals(view)}'
                )
            return f'Workspace {workspace} asks:\n{_asked(view)}\nAnswer with `session_answer`.'
        if outcome == 'timeout':
            return _timed_out(workspace, running=view.running, approval=bool(approvals))
        if outcome == 'closed':
            await self.disconnect(workspace)
            # Following also ends when it falls too far behind, while the session goes on.
            if live_session(self.service, live_id) is None:
                return f'The session of workspace {workspace} closed.'
            return f'Lost track of the session of workspace {workspace}, which is still open. Wait again to follow it.'
        idle = f'Workspace {workspace} is idle; last turn: {_last_turn(view)}.'
        if answer := _answer_of_last_turn(view.turn_items):
            return f'{idle} Its final answer:\n{_cut(answer, ANSWER_CHARS)}'
        return f'{idle} It gave no answer.'

    async def session_interrupt(self, workspace: str) -> str:
        """Stop the workspace's running turn; the next `session_send` starts another."""
        async with self._using(workspace) as view:
            stopped = await view.client.interrupt()
        return 'Interrupted.' if stopped else 'Nothing was running.'

    async def session_answer(self, workspace: str, request: str, answers: list[SessionAnswer] | None = None) -> str:
        """Answer a question request the session asks with `answers`, one per question; none declines them all.

        An approval the session asks for, of a tool call or a plan, is the user's to answer.
        """
        async with self._using(workspace) as view:
            if request not in view.questions:
                return f'Workspace {workspace} has no open question {request!r}.'
            if view.questions[request].needs_user_approval:
                return f'Not answered: request {request!r} asks for an approval, which only the user can give.'
            given = None if answers is None else [_answer(answer) for answer in answers]
            await view.answer(request, given)
        return 'Answered. Wait with `session_wait`.'


def _place(live_id: str, view: SessionView) -> tuple[str, str, int]:
    """The live session, its conversation, and its transcript's length, which a later turn changes.

    Not the last item's ID, which differs in a snapshot.
    """
    assert view.session is not None, 'a followed view has its snapshot'
    return live_id, view.session.id, len(view.items)


async def _stopped(link: _Link) -> None:
    with anyio.CancelScope(shield=True):
        await asyncio.gather(link.task, return_exceptions=True)


def _refused(workspace: str, why: str) -> str:
    return (
        f'The session of workspace {workspace} takes no messages from you: {why} Ask the user to prompt it themselves.'
    )


def _prompt_only(text: str) -> None:
    """Refuse a `/command` or a `!` line, which reaches the session's model as text and never runs, or too long a prompt."""
    if len(text.encode()) > MAX_MESSAGE_BYTES:
        raise ValueError(f'A prompt is at most {MAX_MESSAGE_BYTES} UTF-8 bytes; send a shorter one.')
    command = expand_bare_command(text.strip())
    if command.startswith('!') or is_command_input(command):
        raise ValueError(
            'Send prompts only. A `/command`, such as `/worktrees destroy`, or a `!` shell line would reach the '
            "session's agent as your message, not run; ask the user to run it themselves."
        )


def _answer(answer: SessionAnswer) -> AskUserAnswer:
    if answer.custom is not None:
        return AskUserAnswer(header=answer.header, custom_answer=answer.custom)
    return AskUserAnswer(header=answer.header, selected=tuple(answer.selected))

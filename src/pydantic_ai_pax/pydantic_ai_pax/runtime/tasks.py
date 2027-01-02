"""Pax's presentation and specialist roster for harness-owned child tasks."""

import asyncio
import copy
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Coroutine, Generator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Literal

import anyio
from pydantic import ValidationError
from rich.console import Console, RenderableType
from rich.text import Text

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    CapabilityEvent,
    ModelRetry,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RunContext,
    TextPart,
    TextPartDelta,
    _utils,
)
from pydantic_ai._context_size import context_tokens
from pydantic_ai.capabilities import AbstractCapability, AgentNode, NodeResult, WrapRunHandler, on_event
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import EnqueuedMessagesEvent, FunctionToolCallEvent, ModelMessage, ModelResponse
from pydantic_ai.output import PendingModelResponse
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import DeferredToolRequests
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    WindowsWorkspaceBackend,
    Workspace,
    WorkspaceError,
)
from pydantic_ai.workspaces.workspace import workspace_layers
from pydantic_ai_harness.background_tools import (
    BackgroundCallCompletion,
    BackgroundToolResultPart,
    RunningCall,
    RunningCalls,
)
from pydantic_ai_harness.coder import MAX_IMAGE_SIDE
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.shell import CommandStartedEvent
from pydantic_ai_harness.step_persistence import StepStore
from pydantic_ai_harness.sub_agents import (
    DelegationFinishedEvent,
    DelegationStartedEvent,
    DelegationTask,
    DelegationTaskEvent,
    DelegationTasks,
    DelegationWorkspaceRequest,
    SubAgent,
    SubAgents,
    TaskQuestionAskedEvent,
)
from pydantic_ai_harness.sub_agents._errors import error_summary_line
from pydantic_ai_harness.sub_agents._toolset import FrameworkSubAgent
from pydantic_ai_pax.plugins import BackgroundWork, TaskInfo, TaskProgress, TaskRenderer
from pydantic_ai_pax.runtime.memory import release_freed_memory
from pydantic_ai_pax.runtime.sandbox_calls import DelegationToolCallEvent
from pydantic_ai_pax.runtime.session import folder_lowered_paths
from pydantic_ai_pax.runtime.strict_schemas import NON_STRICT_SCHEMAS
from pydantic_ai_pax.runtime.task_prompts import is_delegate_tool
from pydantic_ai_pax.runtime.tool_activity import ToolActivityTracker
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.duration import format_duration
from pydantic_ai_pax.ui.rendering.grep_output import grep_argument
from pydantic_ai_pax.ui.rendering.status import Status
from pydantic_ai_pax.ui.rendering.task_failures import FailureGroup, print_row
from pydantic_ai_pax.ui.rendering.task_reports import task_report_agent
from pydantic_ai_pax.ui.rendering.tool_output import (
    BackgroundCompletionInfo,
    BackgroundOutcome,
    inspection_argument,
    one_line,
    terminal_text,
)
from pydantic_graph import End

PromptTask = Callable[[DelegationTask, str], Coroutine[object, object, object]]
"""Runs a finished task again with the user's message, apart from the conversation, for `Tasks.prompt`."""

REVIEW_AGENT_NAME = 'Review'
"""The isolated, opt-in specialist allowed to select another working directory."""

TOOL_HINT_DELAY = 1.5
"""Seconds a foreground tool call runs before the live panel shows its row and the `Ctrl+B` background hint."""


def specialists() -> dict[str, SubAgent[object]]:
    """Read-only agents have neither parent plugin tools nor an executable-code escape."""
    return {
        name: FrameworkSubAgent(
            Agent(
                deps_type=object,
                name=name,
                description=description,
                instructions=f'{description} Return evidence with paths and line numbers. Do not modify files.',
                capabilities=[FileSystem(read_only=True, max_image_side=MAX_IMAGE_SIDE), NON_STRICT_SCHEMAS],
            ),
            read_only=True,
        )
        for name, description in (
            ('Explore', 'Search and explain the codebase with read-only file tools.'),
            ('Plan', 'Research an implementation plan, tradeoffs, and verification steps with read-only file tools.'),
        )
    }


async def review_workspace(ctx: RunContext[object], request: DelegationWorkspaceRequest) -> Workspace:
    """Only the isolated Review specialist may leave a local session's directory.

    Its workspace carries the parent's authority, never more: the model picks the directory, so its
    instruction files are no more the operator's than the parent's own are. `SubAgents` puts a directory
    outside the parent's working directory at `'none'`, so another checkout's instruction files reach
    Review as data. What the session's folder lowers stays lowered, such as `workspace.untrusted_paths` naming a
    root `AGENTS.md` that `RepoContext` walks up to from a subfolder.
    """
    if request.agent_name != REVIEW_AGENT_NAME:
        raise ModelRetry('Only Review accepts `working_directory`; omit it for other delegates.')
    # `backend` unwraps policy layers; replacing it must not discard a sandbox.
    if any(
        layer not in (LocalWorkspaceBackend, WindowsWorkspaceBackend, ReadOnlyWorkspace, AuthorityWorkspace)
        for layer in workspace_layers(ctx.workspace)
    ):
        raise ModelRetry(
            'Review directory selection requires a local parent workspace without sandbox or custom policy wrappers.'
        )
    directory = request.directory
    if not directory.strip() or '\x00' in directory:
        raise ModelRetry('Choose an existing directory for Review.')
    path = Path(directory).expanduser()
    local = (
        WindowsWorkspaceBackend if isinstance(ctx.workspace.backend, WindowsWorkspaceBackend) else LocalWorkspaceBackend
    )
    workspace = Workspace(local(await ctx.workspace.resolve(path.as_posix())))
    try:
        await workspace.working_dir()
    except (OSError, WorkspaceError) as exc:
        raise ModelRetry(f'Cannot use Review directory {directory!r}: {exc}') from exc
    authority = ctx.workspace.authority
    lowered = folder_lowered_paths()
    if authority == 'operator' and not lowered:
        return workspace
    return AuthorityWorkspace(workspace, authority={'.': authority, **lowered})


def task_tree(records: Sequence[DelegationTask]) -> list[tuple[int, DelegationTask]]:
    """Parents before descendants, retaining stable creation order."""
    ordered = sorted(records, key=lambda record: record.started_at)
    ids = {record.id for record in records}
    result: list[tuple[int, DelegationTask]] = []

    def visit(record: DelegationTask, depth: int) -> None:
        result.append((depth, record))
        for child in ordered:
            if child.parent_id == record.id:
                visit(child, depth + 1)

    for record in ordered:
        if record.parent_id not in ids:
            visit(record, 0)
    return result


def task_row(
    event: AgentStreamEvent, *, model_name: str | None = None, show_model: bool = True, started_at: float | None = None
) -> Text | None:
    """Compact lifecycle rows, with child output reserved for the inspector."""
    if isinstance(event, DelegationStartedEvent):
        name = task_report_agent(event.agent_name)
        prompt = ' '.join(terminal_text(event.task).split())
        # Styled like a tool-call header: muted marker, accent name, then dim details on one line.
        row = Text('● ', style=theme.color(theme.MUTED), no_wrap=True, overflow='ellipsis')
        row.append(name, style=theme.color(theme.ACCENT))
        model = f' · {terminal_text(model_name, keep="")}' if show_model and model_name else ''
        row.append(f' [{(event.task_id or "")[:8]}]{model} {prompt}', style=theme.color(theme.MUTED))
        return row
    if isinstance(event, TaskQuestionAskedEvent):
        return question_row(event)
    if isinstance(event, DelegationFinishedEvent) and event.outcome != 'ok':
        duration = format_duration(event.duration_ms / 1000, started_at=started_at)
        reason = error_summary_line(terminal_text(event.error_summary)) if event.error_summary else ''
        detail = f'{event.outcome}: {reason}' if reason else event.outcome
        return Text(
            f'  └ {detail} · {duration} · /tasks to inspect',
            style=theme.color(theme.WARNING),
        )
    return None


def _failure_member(record: DelegationTask, event: DelegationFinishedEvent) -> str:
    duration = format_duration(event.duration_ms / 1000, started_at=record.started_at)
    return f'{task_report_agent(record.agent_name)} [{record.id[:8]}] {one_line(record.prompt)} · {duration}'


def _failure_key(record: DelegationTask, event: DelegationFinishedEvent) -> tuple[str, str | None, str, str]:
    return record.conversation_id, record.parent_id, event.outcome, event.error_summary or ''


def question_row(event: AgentStreamEvent) -> Text | None:
    """A task's question to its parent, which a run shows even without the task panel."""
    if not isinstance(event, TaskQuestionAskedEvent):
        return None
    name = task_report_agent(event.agent_name)
    question = ' '.join(terminal_text(event.question).split())
    row = Text('? ', style=theme.color(theme.WARNING), no_wrap=True, overflow='ellipsis')
    row.append(name, style=theme.color(theme.ACCENT))
    row.append(f' [{event.task_id[:8]}] asks: {question}', style=theme.color(theme.MUTED))
    return row


def resume_prompt(record: DelegationTask, *, tool: str) -> str:
    """What asks the agent to resume a task with its delegate `tool`, once the user has allowed it to."""
    return (
        f'Resume task {record.id} using {tool} with agent_name={record.agent_name!r}, '
        f'resume={record.id!r}. Continue from its saved history and report the result.'
    )


class TaskRouter:
    """The process's one delegated-task owner, and the routing of its events to each live session's `Tasks`.

    Every task's progress is kept here, so a session that switches back to a conversation sees its tasks'
    progress. Plugin events, wake-ups and lifecycle rows go only to the session holding the task's conversation.
    """

    def __init__(self, *, directory: Path | None, step_store: StepStore | None = None) -> None:
        """Save tasks in `directory`, and capture their steps in `step_store`; neither is kept without one."""
        self.views: list[Tasks] = []
        self.started: dict[str, Tasks] = {}
        """The session each task last started or resumed in, whose plugins it runs with after that session moves on."""
        self.progress: dict[str, Status] = {}
        self.partial: dict[str, str] = {}
        self.partial_truncated: set[str] = set()
        self.owner = DelegationTasks(
            observer=self.observe,
            directory=directory,
            agents=specialists(),
            aliases={'general-purpose': 'self'},
            one_shot=frozenset({'Explore', 'Plan'}),
            step_store=step_store,
            instructions=(
                'Use Explore for code discovery and Plan for design research. Both are read-only and one-shot. '
                'General-purpose work uses self (alias general-purpose) and inherits your tools and guardrails.'
            ),
        )
        self._users = 0
        self._lock = anyio.Lock()
        self._stack = AsyncExitStack()

    def view(self, conversation_id: str) -> 'Tasks | None':
        """The live session's `Tasks` holding `conversation_id`, if one does."""
        return next((view for view in self.views if view.conversation_id() == conversation_id), None)

    @asynccontextmanager
    async def opened(self, *, view: 'Tasks') -> AsyncGenerator[DelegationTasks]:
        """Open the owner for the first session and close it after the last, cancelling the tasks still running.

        A session's `view` that leaves before the others cancels its own tasks, which run with its plugins.
        """
        async with self._lock:
            if not self._users:
                await self._stack.enter_async_context(self.owner.opened())
                # Loading the saved tasks parses the full history of each task the directory's index doesn't cover
                # (all of them on the first open) and then drops it, and glibc keeps that freed memory for reuse
                # instead of returning it: hundreds of megabytes for a large task directory.
                release_freed_memory()
            else:
                await self.owner.reconcile(conversation_id=view.conversation_id())
            self._users += 1
        try:
            yield self.owner
        finally:
            with anyio.CancelScope(shield=True):
                await view.stop_prompts()
                # Held while this session's tasks cancel, so the last session closes the owner only after them.
                async with self._lock:
                    self._users -= 1
                    if self._users:
                        for record in [record for record in self.owner.records.values() if view.runs(record)]:
                            await self.cancel(record.id, user=False)
                    else:
                        # The owner's drain timeout: a task that ignores cancellation must not crash Pax.
                        try:
                            await self._stack.aclose()
                        except RuntimeError:
                            logging.getLogger(__name__).exception('Delegated tasks did not close cleanly')

    async def cancel(self, task_id: str, *, user: bool = True) -> None:
        """Cancel the task, logging one that ignores its cancellation so it can't crash Pax or cut short the others."""
        try:
            await self.owner.cancel(task_id, user=user)
        except RuntimeError:
            logging.getLogger(__name__).exception('Delegated task %s did not cancel cleanly', task_id)

    async def observe(self, update: DelegationTaskEvent) -> None:
        """Record the task's progress, then tell the session holding its conversation."""
        record, event = update.task, update.event
        progress = self.progress.setdefault(
            record.id,
            Status(agent=f'{task_report_agent(record.agent_name)} [{record.id[:8]}]', model='', activity='starting'),
        )
        if update.model_name is not None:
            progress.model, progress.context_window = update.model_name, update.context_window
        for message in reversed(record.messages):
            if isinstance(message, ModelResponse) and message.usage.input_tokens:
                progress.context_tokens = context_tokens(message)
                break
        self._observe_partial(record, event)
        if event is not None:
            progress.observe(event)
        view = self.view(record.conversation_id)
        # A child runs with its parent's plugins; a resumed task, with those of the session that resumed it.
        if record.parent_id is not None and (parent := self.started.get(record.parent_id)) is not None:
            self.started.setdefault(record.id, parent)
        elif view is not None and isinstance(event, DelegationStartedEvent):
            self.started[record.id] = view
        elif view is not None:
            self.started.setdefault(record.id, view)
        if record.status == 'finished':
            # Resuming it starts it again, and records its session anew.
            self.started.pop(record.id, None)
        if view is not None:
            await view.deliver(update)

    async def delete(self, conversation_id: str) -> None:
        """Delete a deleted conversation's tasks, with the progress kept for them."""
        for task_id in await self.owner.delete(conversation_id):
            self.progress.pop(task_id, None)
            self.partial.pop(task_id, None)
            self.partial_truncated.discard(task_id)
            self.started.pop(task_id, None)

    def _observe_partial(self, record: DelegationTask, event: AgentStreamEvent | None) -> None:
        """Keep the last 64 KiB of the text `record` streams, until its part ends or it finishes."""
        if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
            self.partial[record.id] = event.part.content
        elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
            self.partial[record.id] = self.partial.get(record.id, '') + event.delta.content_delta
        elif isinstance(event, (PartEndEvent, DelegationFinishedEvent)) or record.status == 'finished':
            self.partial.pop(record.id, None)
            self.partial_truncated.discard(record.id)
        if len(self.partial.get(record.id, '')) > 65536:
            self.partial[record.id] = self.partial[record.id][-65536:]
            self.partial_truncated.add(record.id)


_CLOSED_BEFORE_START = 'This session closed before the task could start.'


PickerRequest = Literal['opened', 'pending', 'unavailable']
"""Outcome of requesting the mid-turn Ctrl+B background picker."""


@dataclass(frozen=True, kw_only=True)
class BackgroundCandidate:
    """One foreground delegated task or tool call eligible to move to the background."""

    kind: Literal['task', 'tool']
    id: str
    name: str
    label: str
    detail: str
    generation: int | None = None
    call: RunningCall | None = None


@dataclass
class BackgroundToolRecord:
    """One Ctrl+B backgrounded tool call tracked for `/tasks` status and cancellation."""

    id: str
    call_id: str
    tool_name: str
    conversation_id: str
    started_at: float
    call: RunningCall
    started_monotonic: float
    preview: str = ''
    status: Literal['running', 'finished'] = 'running'
    outcome: BackgroundOutcome | None = None
    finished_at: float | None = None
    finished_monotonic: float | None = None


def _first_preview(text: str) -> str:
    for line in text.splitlines():
        if stripped := line.strip():
            return one_line(stripped)
    return ''


def _tool_call_preview(event: FunctionToolCallEvent) -> str:
    if (grep := grep_argument(event.part)) is not None:
        return one_line(grep)
    if (inspected := inspection_argument(event.part)) is not None:
        return one_line(inspected)
    for value in event.part.args_as_dict().values():
        if isinstance(value, str) and (preview := _first_preview(value)):
            return preview
    return ''


def _nothing_backgrounded(candidates: Sequence[BackgroundCandidate]) -> str:
    if candidates and all(candidate.kind == 'tool' for candidate in candidates):
        if len(candidates) == 1:
            return f'`{terminal_text(candidates[0].name, keep="")}` already finished.'
        return 'Foreground tool calls already finished.'
    return 'No foreground tasks. /tasks opens the task inspector.'


_ToolPriority = Literal['asap', 'when_idle']


@dataclass(frozen=True, kw_only=True)
class _ToolReceiver:
    deliver: Callable[[BackgroundToolResultPart, _ToolPriority], str | None]
    dequeue: Callable[[str], bool]


class _DetachedToolQueue:
    """Per-conversation queue delivering detached Ctrl+B tool results into runs and waking idle sessions."""

    def __init__(
        self,
        *,
        conversation_id: Callable[[], str],
        can_wake: Callable[[], bool],
        wake: Callable[[], None],
    ) -> None:
        self._conversation_id = conversation_id
        self._can_wake = can_wake
        self._wake = wake
        self._pending: dict[str, list[BackgroundCallCompletion]] = {}
        self._receivers: dict[str, list[_ToolReceiver]] = {}
        self._in_flight: dict[str, tuple[str, BackgroundCallCompletion, _ToolReceiver]] = {}
        self._delivered: dict[str, BackgroundCallCompletion] = {}
        self._suppress_wake = 0

    def record(self, completion: BackgroundCallCompletion) -> None:
        cid = completion.conversation_id or self._conversation_id()
        self._pending.setdefault(cid, []).append(completion)
        if not self._receivers.get(cid):
            self._wake_if_active(cid)

    @contextmanager
    def suppress_wake(self) -> Generator[None]:
        self._suppress_wake += 1
        try:
            yield
        finally:
            self._suppress_wake -= 1

    def peek_pending(self, *, conversation_id: str) -> list[BackgroundCallCompletion]:
        """Return currently pending detached tool completions for `conversation_id` without marking delivered."""
        return list(self._pending.get(conversation_id, ()))

    def commit_pending(self, *, conversation_id: str, completions: Sequence[BackgroundCallCompletion]) -> None:
        """Drop persisted completions from `_pending`, preserving any newer arrivals."""
        committed = {completion.invocation for completion in completions}
        remaining = [c for c in self._pending.get(conversation_id, ()) if c.invocation not in committed]
        if remaining:
            self._pending[conversation_id] = remaining
        else:
            self._pending.pop(conversation_id, None)

    def waiting(self, conversation_id: str) -> bool:
        return bool(self._pending.get(conversation_id))

    def clear(self, *, conversation_id: str | None = None) -> None:
        if conversation_id is None:
            self._pending.clear()
        else:
            self._pending.pop(conversation_id, None)
        for enqueue_id, (cid, _, receiver) in list(self._in_flight.items()):
            if conversation_id is None or cid == conversation_id:
                del self._in_flight[enqueue_id]
                receiver.dequeue(enqueue_id)
        if conversation_id is None:
            self._delivered.clear()
        else:
            self._delivered = {
                eid: comp for eid, comp in self._delivered.items() if comp.conversation_id != conversation_id
            }

    @contextmanager
    def receiving(
        self,
        *,
        conversation_id: str | None,
        deliver: Callable[[BackgroundToolResultPart, _ToolPriority], str | None],
        dequeue: Callable[[str], bool],
    ) -> Generator[None]:
        cid = conversation_id or self._conversation_id()
        receiver = _ToolReceiver(deliver=deliver, dequeue=dequeue)
        self._receivers.setdefault(cid, []).append(receiver)
        failed = False
        queue_closed = False
        try:
            queue_closed = not self._drain_pending(cid, receiver, priority='asap')
            yield
        except BaseException:
            failed = True
            raise
        finally:
            self._unregister(cid, receiver)
            self._requeue_unacknowledged(receiver)
            if not failed and not queue_closed and not self._receivers.get(cid) and self._pending.get(cid):
                self._wake_if_active(cid)

    def drain_when_idle(self, conversation_id: str | None) -> None:
        cid = conversation_id or self._conversation_id()
        stack = self._receivers.get(cid)
        if stack and self._pending.get(cid):
            self._drain_pending(cid, stack[-1], priority='when_idle')

    def acknowledge(self, enqueue_id: str) -> None:
        entry = self._in_flight.pop(enqueue_id, None)
        if entry is not None:
            self._delivered[enqueue_id] = entry[1]

    def take_completion(self, enqueue_id: str) -> BackgroundCallCompletion | None:
        """Consume the completion delivered under `enqueue_id`."""
        return self._delivered.pop(enqueue_id, None)

    def forget_delivered(self) -> None:
        """Drop completions no renderer took, as when a run's events go to no terminal."""
        self._delivered.clear()

    def _drain_pending(self, conversation_id: str, receiver: _ToolReceiver, *, priority: _ToolPriority) -> bool:
        queued = self._pending.pop(conversation_id, [])
        for index, completion in enumerate(queued):
            enqueue_id = receiver.deliver(completion.part, priority)
            if enqueue_id is None:
                self._pending[conversation_id] = [*queued[index:], *self._pending.get(conversation_id, [])]
                return False
            self._in_flight[enqueue_id] = (conversation_id, completion, receiver)
        return True

    def _unregister(self, conversation_id: str, receiver: _ToolReceiver) -> None:
        stack = self._receivers[conversation_id]
        del stack[max(index for index, registered in enumerate(stack) if registered is receiver)]
        if not stack:
            del self._receivers[conversation_id]

    def _requeue_unacknowledged(self, receiver: _ToolReceiver) -> None:
        by_conversation: dict[str, list[BackgroundCallCompletion]] = {}
        for enqueue_id, (cid, completion, owner) in list(self._in_flight.items()):
            if owner is receiver:
                del self._in_flight[enqueue_id]
                by_conversation.setdefault(cid, []).append(completion)
        for cid, items in by_conversation.items():
            self._pending[cid] = [*items, *self._pending.get(cid, [])]

    def _wake_if_active(self, conversation_id: str) -> None:
        if not self._suppress_wake and conversation_id == self._conversation_id() and self._can_wake():
            self._wake()


@dataclass(kw_only=True)
class BackgroundToolReports(AbstractCapability[object]):
    """Deliver finished detached Ctrl+B background tool results into a run via core's queued-message seam."""

    queue: _DetachedToolQueue = field(repr=False)
    id: str | None = None

    async def after_node_run(
        self,
        ctx: RunContext[object],
        *,
        node: 'AgentNode[object]',
        result: 'NodeResult[object]',
    ) -> 'NodeResult[object]':
        if isinstance(result, End) and not isinstance(result.data.output, (DeferredToolRequests, PendingModelResponse)):
            self.queue.drain_when_idle(ctx.conversation_id)
        return result

    @on_event(EnqueuedMessagesEvent)
    async def delivered(self, ctx: RunContext[object], event: EnqueuedMessagesEvent) -> None:
        self.queue.acknowledge(event.enqueue_id)

    async def wrap_run(self, ctx: RunContext[object], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        def deliver(part: BackgroundToolResultPart, priority: _ToolPriority) -> str | None:
            try:
                return ctx.enqueue(part, priority=priority)
            except UserError:
                return None

        with self.queue.receiving(
            conversation_id=ctx.conversation_id,
            deliver=deliver,
            dequeue=ctx.dequeue,
        ):
            return await handler()


_RECENT_FINISHED_SECONDS = 30.0
"""Seconds a settled task stays in the live panel before hiding (and before an undelivered root report warns)."""


def is_undelivered_report(record: DelegationTask, records: Mapping[str, DelegationTask]) -> bool:
    """Whether `record` is a finished background report awaiting delivery (root-level or orphaned child)."""
    if not (record.background and record.status == 'finished' and not record.delivered):
        return False
    if record.parent_id is None:
        return True
    parent = records.get(record.parent_id)
    return parent is None or parent.status != 'running'


class Tasks:
    """One session's view of the process's tasks, and the `TaskCatalog` plugins reach as `host.tasks`.

    Execution and histories belong to the harness owner, which `router` shares between sessions.
    """

    def __init__(
        self,
        *,
        console: Console,
        conversation_id: Callable[[], str],
        router: TaskRouter | None = None,
        directory: Path | None = None,
        step_store: StepStore | None = None,
        fire: Callable[[TaskProgress], Awaitable[None]] | None = None,
        listening: Callable[[], bool] = lambda: True,
        send_input: Callable[[str], None] | None = None,
        prompt_task: PromptTask | None = None,
        show_task_models: Callable[[], bool] = lambda: True,
        task_renderers: Callable[[], Sequence[TaskRenderer]] = lambda: (),
        delegate_tool: Callable[[], str] = lambda: SubAgents.tool_name,
        calls: RunningCalls | None = None,
        detach_tools: bool = False,
        can_wake: Callable[[], bool] = lambda: False,
        wake_session: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        request_picker: Callable[[], PickerRequest] | None = None,
    ) -> None:
        """`fire` tells plugins about the current conversation's tasks, while `listening` says one handles them.

        Without a `router`, it gets one of its own over `directory` and `step_store`. `send_input` enters
        `resume`'s prompt naming `delegate_tool`, and `prompt_task` runs a task again with the user's message
        for `prompt`.
        """
        self.presentation = TaskPresentation()
        self.console = console
        self.conversation_id = conversation_id
        self.router = router or TaskRouter(directory=directory, step_store=step_store)
        self.join()
        self.fire = fire
        self.listening = listening
        self.send_input = send_input
        self.prompt_task = prompt_task
        self.show_task_models = show_task_models
        self.task_renderers = task_renderers
        self.delegate_tool = delegate_tool
        self.clock = clock
        self._can_wake = can_wake
        self._wake_session = wake_session
        self._tool_queue = _DetachedToolQueue(
            conversation_id=conversation_id,
            can_wake=can_wake,
            wake=wake_session or (lambda: None),
        )
        self._tool_reports = BackgroundToolReports(queue=self._tool_queue)
        self.calls = RunningCalls(on_complete=self._on_tool_complete) if calls is None and detach_tools else calls
        self._tool_records: dict[str, BackgroundToolRecord] = {}
        self._tool_keys: dict[object, str] = {}
        self._call_previews: dict[str, str] = {}
        self._pending_handoffs: set[str] = set()
        self._first_seen: dict[object, float] = {}
        self.tool_activity = ToolActivityTracker(clock=lambda: self.clock())
        self.request_picker = request_picker
        self._pending_rows: dict[str, DelegationStartedEvent] = {}
        """Start rows held until their child's model answers, by task ID."""
        self._row_models: dict[str, str] = {}
        """The model each running task's start row names, so a resumed task never shows an earlier run's."""
        self._failures: dict[tuple[str, str | None, str, str], FailureGroup] = {}
        """The row of each classified failure that later ones can still join, by conversation, parent task, outcome and reason."""
        self._failure_lock = anyio.Lock()
        """Held while a failure's rows print, so one arriving meanwhile can join them."""
        self._prompts: dict[str, asyncio.Task[Exception | None]] = {}
        """The runs `prompt` started, by task ID: nothing else waits for these tasks."""
        self._starting: dict[str, asyncio.Event] = {}
        self._closes = 0
        """How many times `stop_prompts` ran, so a prompt that was awaiting `allow_resume` meanwhile can tell."""
        self._settled_usage: dict[tuple[str, int], RunUsage] = {}
        """Each settled task's usage by ID and generation, counted once from the history its owner keeps on disk."""
        self._usage_reads: dict[tuple[str, int], asyncio.Task[None]] = {}
        """In-flight reads of a saved history for usage, so a task's is read once."""
        self.sink: Callable[[AgentStreamEvent], Awaitable[None]] | None = None
        self.render_sink: Callable[[RenderableType], Awaitable[None]] | None = None
        self.wake: Callable[[], None] | None = None

    def join(self) -> None:
        """Be one of the router's views; again once a closed session is live again, as after a failed `/reload`."""
        if self not in self.router.views:
            self.router.views.append(self)

    def close(self) -> None:
        """Leave the router's views once the session closes, so it is neither routed to nor kept alive."""
        if self in self.router.views:
            self.router.views.remove(self)

    @property
    def owner(self) -> DelegationTasks:
        return self.router.owner

    @property
    def progress(self) -> dict[str, Status]:
        return self.router.progress

    @property
    def partial(self) -> dict[str, str]:
        return self.router.partial

    @property
    def partial_truncated(self) -> set[str]:
        return self.router.partial_truncated

    def records(self) -> tuple[DelegationTask, ...]:
        """Only children of the active conversation, including its descendants."""
        return tuple(r for r in self.owner.records.values() if r.conversation_id == self.conversation_id())

    def runs(self, record: DelegationTask) -> bool:
        """Whether `record` runs for this session: one it started, or one of its conversation no session started."""
        starter = self.router.started.get(record.id)
        if starter is None:
            return record.status == 'running' and record.conversation_id == self.conversation_id()
        return record.status == 'running' and starter is self

    def running(self) -> bool:
        """Whether a task or detached backgrounded tool call of this session still runs."""
        return any(self.runs(record) for record in self.owner.records.values()) or any(
            call.backgrounded for call in self._live_tools()
        )

    def note_tool_call(self, event: AgentStreamEvent) -> None:
        """Track a turn's event: the live panel's activity, and a call's preview for its background completion row."""
        self.tool_activity.observe(event)
        if isinstance(event, CommandStartedEvent) and event.tool_call_id:
            if preview := _first_preview(event.command):
                self._call_previews[event.tool_call_id] = preview
            return
        if not isinstance(event, FunctionToolCallEvent):
            return
        if preview := _tool_call_preview(event):
            self._call_previews[event.part.tool_call_id] = preview
        else:
            self._call_previews.pop(event.part.tool_call_id, None)

    def clear_turn_tracking(self) -> None:
        """Drop per-turn activity, previews, handoff markers and unrendered completions once a turn finishes."""
        self.tool_activity.clear()
        self._call_previews.clear()
        self._pending_handoffs.clear()
        # A turn's renderer takes its completions as their events arrive; what is left, none will take.
        self._tool_queue.forget_delivered()

    def consume_background_handoff(self, call_id: str) -> bool:
        """Consume one Ctrl+B background handoff for `call_id`, returning whether this result is that handoff."""
        if call_id not in self._pending_handoffs:
            return False
        self._pending_handoffs.discard(call_id)
        return True

    def consume_completion_info(self, enqueue_id: str) -> BackgroundCompletionInfo | None:
        """Consume recorded preview, outcome, and elapsed duration for a delivered background tool result."""
        completion = self._tool_queue.take_completion(enqueue_id)
        if completion is None:
            return None
        record_id = self._tool_keys.get(completion.invocation)
        record = self._tool_records.get(record_id) if record_id is not None else None
        elapsed = (
            max(
                0.0,
                (record.finished_monotonic if record.finished_monotonic is not None else self.clock())
                - record.started_monotonic,
            )
            if record is not None
            else None
        )
        return BackgroundCompletionInfo(
            tool_name=completion.tool_name,
            preview=record.preview if record is not None else '',
            outcome=completion.outcome,
            elapsed=elapsed,
        )

    def _on_tool_complete(self, completion: BackgroundCallCompletion) -> None:
        record_id = self._tool_keys.get(completion.invocation)
        record = self._tool_records.get(record_id) if record_id is not None else None
        if record is not None:
            record.status = 'finished'
            record.outcome = completion.outcome
            record.finished_at = record.finished_at or time.time()
            record.finished_monotonic = self.clock() if record.finished_monotonic is None else record.finished_monotonic
        self._tool_queue.record(completion)

    def _record_background_tool(self, call: RunningCall) -> BackgroundToolRecord:
        key = call.invocation
        if (existing_id := self._tool_keys.get(key)) is not None:
            return self._tool_records[existing_id]
        record_id, n = call.call_id, 0
        while record_id in self._tool_records:
            n += 1
            record_id = f'{call.call_id}#{n}'
        now_mono = self.clock()
        started_mono = self._first_seen.get(key, now_mono)
        started_at = time.time() - max(0.0, now_mono - started_mono)
        record = BackgroundToolRecord(
            id=record_id,
            call_id=call.call_id,
            tool_name=call.tool_name,
            conversation_id=self.conversation_id(),
            started_at=started_at,
            started_monotonic=started_mono,
            call=call,
            preview=self._call_previews.get(call.call_id, ''),
        )
        self._tool_records[record_id] = record
        self._tool_keys[key] = record_id
        return record

    def _background_tool(self, call: RunningCall) -> bool:
        if self.calls is None or not self.calls.background(call):
            return False
        self._record_background_tool(call)
        self._pending_handoffs.add(call.call_id)
        return True

    def tool_records(self) -> tuple[BackgroundToolRecord, ...]:
        """Backgrounded tool calls belonging to the active conversation, oldest first."""
        cid = self.conversation_id()
        for call in self._live_tools(conversation_id=cid):
            if call.backgrounded:
                self._record_background_tool(call)
        return tuple(record for record in self._tool_records.values() if record.conversation_id == cid)

    def _tool_record(self, record_id: str) -> BackgroundToolRecord | None:
        record = self._tool_records.get(record_id)
        if record is None or record.conversation_id != self.conversation_id():
            return None
        return record

    def is_tool(self, record_id: str) -> bool:
        """Whether `record_id` names a backgrounded tool call in this conversation."""
        return self._tool_record(record_id) is not None

    def stop_tool(self, record_id: str) -> BackgroundToolRecord:
        """Cancel a running backgrounded tool call and mark it cancelled."""
        record = self._tool_record(record_id)
        if record is None:
            raise LookupError(f'No tool call {record_id!r} in this conversation.')
        name = terminal_text(record.tool_name, keep='')
        if record.status != 'running':
            raise ValueError(f'Tool `{name}` already finished.')
        if self.calls is None or not self.calls.cancel(record.call):
            record.status = 'finished'
            record.finished_at = record.finished_at or time.time()
            record.finished_monotonic = self.clock() if record.finished_monotonic is None else record.finished_monotonic
            raise ValueError(f'Tool `{name}` already finished.')
        record.status = 'finished'
        record.outcome = 'cancelled'
        record.finished_at = time.time()
        record.finished_monotonic = self.clock()
        return record

    def tool_reports(self) -> BackgroundToolReports:
        """The run capability delivering finished detached Ctrl+B tool results."""
        return self._tool_reports

    async def reconcile(self) -> list[DelegationTask]:
        """Settle any saved `running` tasks of the active conversation whose owning process has exited."""
        return await self.owner.reconcile(conversation_id=self.conversation_id())

    def _wake_parent(self) -> None:
        if self.wake is not None:
            self.wake()
        elif self._wake_session is not None and self._can_wake():
            self._wake_session()

    def wake_if_waiting(self) -> None:
        """Wake the active conversation when finished task reports, questions, or detached tool results await delivery."""
        if self.waiting(self.conversation_id()):
            self._wake_parent()

    def tools_busy(self, conversation_id: str) -> bool:
        """Whether a backgrounded tool call of `conversation_id` still runs or awaits result delivery."""
        return self._tool_queue.waiting(conversation_id) or any(
            call.backgrounded for call in self._live_tools(conversation_id=conversation_id)
        )

    @asynccontextmanager
    async def draining_tools(self, reason: str) -> AsyncGenerator[list[BackgroundToolResultPart]]:
        """Cancel detached calls for the active conversation; commit outcomes delivered only if the caller succeeds."""
        cid = self.conversation_id()
        with self._tool_queue.suppress_wake():
            if self.calls is not None:
                await self.calls.aclose(conversation_id=cid, reason=reason)
        pending = self._tool_queue.peek_pending(conversation_id=cid)
        parts = [completion.part for completion in pending]
        yield parts
        if pending:
            self._tool_queue.commit_pending(conversation_id=cid, completions=pending)

    async def aclose_tools(self, *, reason: str | None = None) -> None:
        """Cancel and drain any detached backgrounded tool calls and clear pending notices."""
        with self._tool_queue.suppress_wake():
            if self.calls is not None:
                await self.calls.aclose(reason=reason)
        self._tool_queue.clear()
        self.clear_turn_tracking()

    async def clear_tools(self, *, conversation_id: str) -> None:
        """Cancel detached backgrounded tool calls for `conversation_id` and drop their pending notices."""
        with self._tool_queue.suppress_wake():
            if self.calls is not None:
                await self.calls.aclose(conversation_id=conversation_id)
        self._tool_queue.clear(conversation_id=conversation_id)
        removed = [rid for rid, rec in self._tool_records.items() if rec.conversation_id == conversation_id]
        for rid in removed:
            rec = self._tool_records.pop(rid)
            self._tool_keys.pop(rec.call.invocation, None)

    async def observe(self, update: DelegationTaskEvent) -> None:
        """What the owner tells the router, which reaches this view when it holds the task's conversation."""
        await self.router.observe(update)

    async def deliver(self, update: DelegationTaskEvent) -> None:
        """Tell plugins, wake the prompt, and show lifecycle rows for a task of the active conversation."""
        record, event = update.task, update.event
        if record.status == 'running' and (starting := self._starting.pop(record.id, None)) is not None:
            starting.set()
        fire = self.fire if self.listening() else None
        # Child output deltas never become transcript rows; skip task renderers so deltas build no `TaskInfo`.
        renderers = (
            ()
            if event is None or isinstance(event, (PartStartEvent, PartDeltaEvent, PartEndEvent))
            else self.task_renderers()
        )
        # It runs for every event of the child's stream, so build nothing that no plugin reads.
        progress = TaskProgress(task=self.info(record), event=event) if fire is not None or renderers else None
        if fire is not None:
            assert progress is not None
            await fire(progress)
        if record.parent_id is None and self._for_main_run(record):
            self._wake_parent()
        if isinstance(event, TaskQuestionAskedEvent) and event.task_id != record.id:
            # The copy in a parent task's stream: it shows once, as the asking task's own event.
            return
        await self._deliver_row(update, progress if renderers else None, renderers)

    async def _deliver_row(
        self,
        update: DelegationTaskEvent,
        progress: TaskProgress | None,
        renderers: Sequence[TaskRenderer],
    ) -> None:
        record, event = update.task, update.event
        rendered = _first_rendered(renderers, progress) if progress is not None else None
        if isinstance(event, DelegationStartedEvent) and self.show_task_models():
            # Held until the child's model answers, so its row names that model; ending or asking first releases it too.
            self._pending_rows[record.id] = event
            if rendered is not None:
                await self._show_renderable(rendered)
            return
        if rendered is None and isinstance(event, DelegationFinishedEvent) and event.error_summary:
            async with self._failure_lock:
                if self._join_failure(record, event):
                    # A start row still held is not shown: the joined row lists the task.
                    self._pending_rows.pop(record.id, None)
                    self._row_models.pop(record.id, None)
                else:
                    await self._show_rows(update, None)
            return
        await self._show_rows(update, rendered)

    def _join_failure(self, record: DelegationTask, event: DelegationFinishedEvent) -> bool:
        """Count `event` in the row of an identical failure, if the task was already running when that row opened."""
        group = self._failures.get(_failure_key(record, event))
        return (
            group is not None
            and record.started_at <= group.opened_at
            and group.add(self.console, _failure_member(record, event))
        )

    async def _show_rows(self, update: DelegationTaskEvent, rendered: RenderableType | None) -> None:
        """Show `update`'s row, after its task's start row if this releases it."""
        record, event = update.task, update.event
        held = self._pending_rows.get(record.id)
        if held is not None and update.model_name is not None:
            self._row_models[record.id] = update.model_name
        if held is not None and (
            # A capability's event, such as a saved snapshot, names the model of a request that failed too.
            (update.model_name is not None and not isinstance(event, CapabilityEvent))
            or rendered is not None
            or isinstance(event, (DelegationFinishedEvent, TaskQuestionAskedEvent))
        ):
            del self._pending_rows[record.id]
            await self._show_row(held)
        if isinstance(event, (DelegationStartedEvent, DelegationFinishedEvent, TaskQuestionAskedEvent)):
            await self._show_row(event)
        if rendered is not None:
            await self._show_renderable(rendered)
        if isinstance(event, DelegationFinishedEvent):
            self._row_models.pop(record.id, None)

    async def _show_renderable(self, renderable: RenderableType) -> None:
        if self.render_sink is not None:
            await self.render_sink(renderable)
        else:
            self.console.print(renderable)

    async def _show_row(self, event: DelegationStartedEvent | DelegationFinishedEvent | TaskQuestionAskedEvent) -> None:
        if self.sink is not None:
            await self.sink(event)
        elif (row := self.row(event)) is not None:
            print_row(self.console, row)

    def row(self, event: AgentStreamEvent) -> Text | FailureGroup | None:
        """Render a lifecycle row with the child's observed model, when available."""
        model_name = (
            self._row_models.get(event.task_id) if isinstance(event, DelegationStartedEvent) and event.task_id else None
        )
        record = (
            self.owner.records.get(event.task_id)
            if isinstance(event, DelegationFinishedEvent) and event.task_id is not None
            else None
        )
        row = task_row(
            event,
            model_name=model_name,
            show_model=self.show_task_models(),
            started_at=record.started_at if record is not None else None,
        )
        if row is None or record is None or not isinstance(event, DelegationFinishedEvent) or not event.error_summary:
            return row
        self._failures = {key: group for key, group in self._failures.items() if group.can_change}
        group = self._failures[_failure_key(record, event)] = FailureGroup(
            row=row.plain,
            reason=error_summary_line(terminal_text(event.error_summary)),
            member=_failure_member(record, event),
        )
        return group

    def waiting(self, conversation_id: str) -> bool:
        """Whether the main run of `conversation_id` has a task report, task question, or tool result to read."""
        return bool(
            self.owner.reports(conversation_id=conversation_id)
            or self.owner.questions(conversation_id=conversation_id)
            or self._tool_queue.waiting(conversation_id)
        )

    def _for_main_run(self, record: DelegationTask) -> bool:
        """Whether `record`, a task of a main run, has a report or a question that run has not received."""
        if record.status == 'finished':
            return record.background and not record.delivered
        return any(asking is record for asking in self.owner.questions(conversation_id=record.conversation_id))

    def focused(self) -> Status | None:
        """The newest sub-agent the main run is waiting on, whose figures the status row shows until it settles.

        A background task, or one below a background ancestor, leaves the row to the main run.
        """
        waited = [record for record in self.records() if record.status == 'running' and self._waited_on(record)]
        newest = max(waited, key=lambda record: record.started_at, default=None)
        return self.progress.get(newest.id) if newest is not None else None

    def _waited_on(self, record: DelegationTask) -> bool:
        current: DelegationTask | None = record
        while current is not None:
            if current.background or current.id in self._prompts:
                return False
            current = self.owner.records.get(current.parent_id) if current.parent_id is not None else None
        return True

    def _foreground_tasks(self) -> list[DelegationTask]:
        """The tasks the main run waits for, which leaves out those the user prompted."""
        return [
            r
            for r in self.records()
            if r.status == 'running' and not r.background and r.parent_id is None and r.id not in self._prompts
        ]

    def _live_tools(self, *, conversation_id: str | None = None) -> list[RunningCall]:
        """Running tool calls tracked by `self.calls` for `conversation_id`, excluding `self.owner`'s delegation tool."""
        if self.calls is None:
            return []
        delegate_name = self.delegate_tool()
        target = self.conversation_id() if conversation_id is None else conversation_id
        return [call for call in self.calls.live(conversation_id=target) if call.tool_name != delegate_name]

    def _foreground_tools(self) -> list[RunningCall]:
        """Eligible foreground tool calls that Ctrl+B can move to the background."""
        return [call for call in self._live_tools() if not call.backgrounded]

    def _hint_tools(self) -> list[RunningCall]:
        """Foreground tool calls visible for at least `TOOL_HINT_DELAY` seconds, avoiding sub-second hint flicker."""
        now = self.clock()
        foreground = self._foreground_tools()
        live_keys = {call.invocation for call in foreground}
        for stale in [key for key in self._first_seen if key not in live_keys]:
            del self._first_seen[stale]
        return [
            call for call in foreground if now - self._first_seen.setdefault(call.invocation, now) >= TOOL_HINT_DELAY
        ]

    def background_candidates(self) -> tuple[BackgroundCandidate, ...]:
        """Eligible foreground tasks and tool calls that Ctrl+B can move to the background."""
        candidates: list[BackgroundCandidate] = []
        for record in self._foreground_tasks():
            if not record.backgroundable:
                continue
            name = task_report_agent(record.agent_name)
            activity = self.progress.get(record.id, Status(activity='starting')).activity
            prompt_preview = ' '.join(terminal_text(record.prompt).split())[:120]
            detail_lines = [f'Delegated task: {name} [{record.id[:8]}]', f'Activity: {terminal_text(activity)}']
            if prompt_preview:
                detail_lines.append(f'Prompt: {prompt_preview}')
            candidates.append(
                BackgroundCandidate(
                    kind='task',
                    id=record.id,
                    name=name,
                    label=f'Task: {name} [{record.id[:8]}]',
                    detail='\n'.join(detail_lines),
                    generation=record.generation,
                )
            )
        for call in self._foreground_tools():
            clean_name = terminal_text(call.tool_name, keep='')
            clean_id = terminal_text(call.call_id[:8], keep='')
            candidates.append(
                BackgroundCandidate(
                    kind='tool',
                    id=call.call_id,
                    name=clean_name,
                    label=f'Tool: {clean_name} [{clean_id}]',
                    detail=(
                        f'Tool call: `{clean_name}` [{clean_id}]\n'
                        'Moves the running call to the background without restarting it; '
                        'its result arrives automatically.'
                    ),
                    call=call,
                )
            )
        return tuple(candidates)

    def _background_task(self, candidate: BackgroundCandidate) -> tuple[bool, str]:
        record = self.owner.records.get(candidate.id)
        if (
            record is None
            or record.status != 'running'
            or record.background
            or (candidate.generation is not None and record.generation != candidate.generation)
        ):
            return False, 'No foreground tasks. /tasks opens the task inspector.'
        try:
            self.owner.background(candidate.id)
        except ValueError as exc:
            return False, str(exc)
        return True, f'Moved task {candidate.name} [{candidate.id[:8]}] to background. /tasks to inspect.'

    def background_candidate(self, candidate: BackgroundCandidate) -> str:
        """Move one selected task or tool call to the background and report what moved."""
        if candidate.kind == 'task':
            _, message = self._background_task(candidate)
            return message
        if candidate.call is not None and self._background_tool(candidate.call):
            return f'Moved `{candidate.name}` to background.'
        return f'`{terminal_text(candidate.name, keep="")}` already finished.'

    def background_all(self, candidates: Sequence[BackgroundCandidate]) -> str:
        """Move all `candidates` to the background and report what moved."""
        moved_tasks = 0
        moved_tools: list[str] = []
        for candidate in candidates:
            if candidate.kind == 'task':
                moved, _ = self._background_task(candidate)
                if moved:
                    moved_tasks += 1
            elif candidate.call is not None and self._background_tool(candidate.call):
                moved_tools.append(candidate.name)
        if moved_tasks and moved_tools:
            return f'Moved {moved_tasks} task(s) and {len(moved_tools)} tool(s) to background. /tasks to inspect.'
        if moved_tasks:
            return f'{moved_tasks} task(s) moved to background. /tasks to inspect.'
        if moved_tools:
            names = ', '.join(f'`{name}`' for name in moved_tools)
            return f'Moved {names} to background.'
        return _nothing_backgrounded(candidates)

    def _promote_tasks(self, running: Sequence[DelegationTask]) -> str:
        if not running:
            return 'No foreground tasks. /tasks opens the task inspector.'
        for record in running:
            try:
                self.owner.background(record.id)
            except ValueError as exc:
                return str(exc)
        return f'{len(running)} task(s) moved to background. /tasks to inspect.'

    def promote(self) -> str:
        """Ctrl+B backgrounds foreground delegated tasks and/or foreground tool calls."""
        running = self._foreground_tasks()
        tools = self._foreground_tools()
        if not tools:
            return self._promote_tasks(running)
        if not any(record.backgroundable for record in running) and len(tools) == 1:
            call = tools[0]
            clean_name = terminal_text(call.tool_name, keep='')
            if self._background_tool(call):
                return f'Moved `{clean_name}` to background.'
            return f'`{clean_name}` already finished.'
        if self.request_picker is not None:
            status = self.request_picker()
            if status == 'opened':
                return ''
            if status == 'pending':
                return 'Background picker already opening.'
        return self.background_all(self.background_candidates())

    def _stuck_reports(self, records: Sequence[DelegationTask], now: float) -> int:
        """How many root background reports have awaited delivery past the recent-finish window."""
        by_id = {record.id: record for record in records}
        return sum(
            record.parent_id is None
            and is_undelivered_report(record, by_id)
            and (record.finished_at is None or now - record.finished_at >= _RECENT_FINISHED_SECONDS)
            for record in records
        )

    def rows(self, glyph: str) -> tuple[str, ...]:
        now = time.time()
        now_mono = self.clock()
        rows, has_tasks = self._task_rows(glyph, now=now)
        live_tools = self._live_tools()
        rows.extend(
            self._tool_panel_row(call, glyph=glyph, now_mono=now_mono) for call in live_tools if call.backgrounded
        )
        hint_tools = self._hint_tools()
        inline_hint = not has_tasks and len(hint_tools) == 1
        rows.extend(
            self.tool_activity.format_foreground_row(
                call.call_id,
                call.tool_name,
                glyph=glyph,
                elapsed=now_mono - self._first_seen.get(call.invocation, now_mono),
                now=now_mono,
                inline_hint=inline_hint,
            )
            for call in hint_tools
        )
        if has_tasks or (hint_tools and not inline_hint):
            rows.append(self._panel_hint(has_tasks=has_tasks, hint_tools=hint_tools))
        return tuple(rows)

    def _task_rows(self, glyph: str, *, now: float) -> tuple[list[str], bool]:
        rows: list[str] = []
        recent = False
        records = self.records()
        for depth, record in task_tree(records):
            if record.status == 'finished':
                if record.finished_at is None or now - record.finished_at > _RECENT_FINISHED_SECONDS:
                    continue
                recent = True
                if record.outcome == 'ok':
                    continue
            rows.append(self._panel_row(record, records, depth=depth, now=now, glyph=glyph))
        if count := self._stuck_reports(records, now):
            noun = 'report' if count == 1 else 'reports'
            rows.append(f'{theme.sgr(theme.WARNING)}! {count} undelivered task {noun}\x1b[0m')
        return rows, bool(rows or recent)

    def _panel_row(
        self, record: DelegationTask, records: Sequence[DelegationTask], *, depth: int, now: float, glyph: str
    ) -> str:
        """One task's panel row, `depth` levels deep: its state, name, ID, age, mode, and descendants in `records`."""
        descendants = sum(self._descends(child, record.id) for child in records)
        activity = self.progress.get(record.id, Status(activity='starting')).activity
        state = activity.removeprefix('running: ').removeprefix('tool: ')
        state = state if record.status == 'running' else record.outcome
        end = now if record.finished_at is None else record.finished_at
        elapsed = format_duration(end - record.started_at, started_at=record.started_at)
        name = task_report_agent(record.agent_name)
        mode = 'background' if record.background else 'foreground'
        suffix = f' · {descendants} descendants' if descendants else ''
        state_color = theme.ACCENT if record.status == 'running' else theme.ERROR
        if record.outcome in ('cancelled', 'interrupted'):
            state_color = theme.WARNING
        marker = glyph if record.status == 'running' else '!'
        muted = theme.sgr(theme.MUTED)
        return (
            f'{"  " * depth}{theme.sgr(state_color)}{marker} {theme.sgr(theme.INFO)}{name} '
            f'{muted}[{record.id[:8]}] {elapsed} · {mode} · '
            f'{theme.sgr(state_color)}{terminal_text(state or "")}{muted}{suffix}\x1b[0m'
        )

    def _tool_panel_row(self, call: RunningCall, *, glyph: str, now_mono: float) -> str:
        """One backgrounded tool call's status row in the live panel, with elapsed time when tracked."""
        record_id = self._tool_keys.get(call.invocation)
        record = self._tool_records.get(record_id) if record_id is not None else None
        accent, info, muted = theme.sgr(theme.ACCENT), theme.sgr(theme.INFO), theme.sgr(theme.MUTED)
        clean_name = terminal_text(call.tool_name, keep='')
        clean_id = terminal_text(call.call_id[:8], keep='')
        if record is None:
            return f'{accent}{glyph} {info}{clean_name} {muted}[{clean_id}] · background\x1b[0m'
        elapsed = format_duration(now_mono - record.started_monotonic, started_at=record.started_at)
        return f'{accent}{glyph} {info}{clean_name} {muted}[{clean_id}] {elapsed} · background\x1b[0m'

    def _panel_hint(self, *, has_tasks: bool = True, hint_tools: Sequence[RunningCall] = ()) -> str:
        """The panel's last row: `/tasks` inspect, and `Ctrl+B` background while a task or tool can be."""
        accent, muted = theme.sgr(theme.ACCENT), theme.sgr(theme.MUTED)
        can_background = bool(hint_tools) or any(record.backgroundable for record in self._foreground_tasks())
        if not has_tasks:
            return f'{accent}Ctrl+B{muted} background\x1b[0m'
        hint = f'{accent}/tasks{muted} inspect'
        if can_background:
            hint += f' · {accent}Ctrl+B{muted} background'
        return hint + '\x1b[0m'

    def _descends(self, record: DelegationTask, ancestor: str) -> bool:
        parent = record.parent_id
        while parent is not None:
            if parent == ancestor:
                return True
            above = self.owner.records.get(parent)
            parent = above.parent_id if above is not None else None
        return False

    def snapshots(self) -> tuple[DelegationTask, ...]:
        """Display-only copies include uncommitted streamed text without altering replay history.

        Each copy has its own message list but shares the messages, so a refresh never copies a whole history.
        """
        records = tuple(map(copy.copy, self.records()))
        for record in records:
            record.messages = list(record.messages)
            if text := self.partial.get(record.id):
                if record.id in self.partial_truncated:
                    text = '[Live preview tail; full text is available when this response settles.]\n' + text
                record.messages.append(ModelResponse(parts=[TextPart(text)]))
        return records

    def info(self, record: DelegationTask) -> TaskInfo:
        """A task as plugins see it."""
        progress = self.progress.get(record.id)
        usage = self._usage(record)
        activity = progress.activity if progress is not None else 'starting'
        if record.status == 'running' and self.owner.pending_question(record.id) is not None:
            activity = 'waiting for an answer'
        return TaskInfo(
            id=record.id,
            parent_id=record.parent_id,
            agent=task_report_agent(record.agent_name),
            model=progress.model if progress is not None and progress.model else record.model,
            prompt=record.prompt,
            status=record.status,
            outcome=record.outcome,
            started_at=datetime.fromtimestamp(record.started_at, UTC),
            finished_at=None if record.finished_at is None else datetime.fromtimestamp(record.finished_at, UTC),
            background=record.background,
            backgroundable=record.status == 'running'
            and not record.background
            and record.backgroundable
            and record.id not in self._prompts,
            resumable=record.resumable,
            activity=activity,
            usage=usage,
        )

    def _usage(self, record: DelegationTask) -> RunUsage:
        """What `record`'s runs used, never parsing a saved history on the event loop.

        A task saved by this version carries its usage, and one still holding its history counts it inline.
        Only a settled task saved by an earlier version, whose history is on disk only, reads empty until a
        worker thread has parsed its saved file, once, and then the next call returns it.
        """
        key = (record.id, record.generation)
        if (usage := self._settled_usage.get(key)) is not None:
            return usage
        stored = self.owner.records.get(record.id)
        if record.status == 'running':
            return self.owner.usage(record.id) if stored is not None and stored.messages else RunUsage()
        if stored is not None and stored.messages:
            usage = self.owner.usage(record.id)
        elif record.usage is not None:
            usage = copy.deepcopy(record.usage)
        elif self.owner.directory is None or stored is None:
            usage = RunUsage()
        else:
            if key not in self._usage_reads:
                self._usage_reads[key] = asyncio.create_task(self._read_usage(key), name=f'pax-task-usage-{record.id}')
            return RunUsage()
        self._settled_usage[key] = usage
        return usage

    async def _read_usage(self, key: tuple[str, int]) -> None:
        try:
            self._settled_usage[key] = await anyio.to_thread.run_sync(self.owner.usage, key[0])
        except ValidationError as exc:
            reasons = '; '.join(
                dict.fromkeys(
                    ': '.join((*map(str, error['loc'][:1]), error['type']))
                    for error in exc.errors(include_url=False, include_context=False, include_input=False)
                )
            )
            logging.getLogger(__name__).warning('Reading task %s usage failed: %s', key[0], reasons)
            self._settled_usage[key] = RunUsage()
        except Exception:
            logging.getLogger(__name__).exception('Reading task %s usage failed', key[0])
            self._settled_usage[key] = RunUsage()
        finally:
            self._usage_reads.pop(key, None)

    def listing(self) -> list[TaskInfo]:
        return [self.info(record) for _, record in task_tree(self.records())]

    def history(self, task_id: str) -> list[ModelMessage]:
        return self.owner.history(self._record(task_id).id)

    async def stop(self, task_id: str) -> None:
        if self._tool_record(task_id) is not None:
            self.stop_tool(task_id)
            return
        record = self._record(task_id)
        await self.owner.cancel(record.id)
        await self.owner.save(record)

    def background_work(self) -> list[BackgroundWork]:
        """This conversation's running background tasks and backgrounded tool calls."""
        return [
            *(
                BackgroundWork(
                    id=record.id,
                    kind='background task',
                    name=f'{record.agent_name} {record.id[:8]}',
                    stop=partial(self.stop, record.id),
                )
                for record in self.records()
                if record.background and record.status == 'running'
            ),
            *(
                BackgroundWork(
                    id=tool.id,
                    kind='tool call',
                    name=tool.preview or tool.tool_name,
                    stop=partial(self.stop, tool.id),
                )
                for tool in self.tool_records()
                if tool.status == 'running'
            ),
        ]

    def background(self, task_id: str) -> None:
        record = self._record(task_id)
        if record.id in self._prompts:
            raise ValueError('Nothing waits for a task you prompted; it already runs on its own.')
        self.owner.background(record.id)

    async def resume(self, task_id: str) -> None:
        record = self._record(task_id)
        if self.send_input is None:
            raise RuntimeError('This Pax has no prompt to ask the agent to resume a task at.')
        stopped = record.user_stopped
        await self.owner.allow_resume(record.id)
        try:
            self.send_input(resume_prompt(record, tool=self.delegate_tool()))
        except RuntimeError:
            # The shell's line-mode prompt takes no input: the user's stop still holds.
            record.user_stopped = stopped
            await self.owner.save(record)
            raise

    async def prompt(self, task_id: str, text: str) -> None:
        """Run a finished task again with `text` as the user's message, on its own; see `TaskCatalog.prompt`."""
        record = self._record(task_id)
        text = text.strip()
        if not text:
            raise ValueError('Type a message for the task.')
        if self.prompt_task is None:
            raise RuntimeError('This Pax cannot prompt a task on its own.')
        # It reads `finished` until its run starts it, so `allow_resume` cannot tell a second prompt meanwhile.
        if record.id in self._starting:
            raise ValueError('This task is starting from a prompt already; wait for it to run.')
        stopped, closes = record.user_stopped, self._closes
        starting = self._starting[record.id] = asyncio.Event()
        try:
            # Prompting it is the user's leave to resume it, as asking the agent to is.
            await self.owner.allow_resume(record.id)
            if self._closes != closes:
                # `stop_prompts` ran meanwhile and could not see a run that had not started yet.
                raise RuntimeError(_CLOSED_BEFORE_START)
        except BaseException:
            # Another run of the session may have started the task meanwhile, which `deliver` saw.
            if self._starting.get(record.id) is starting:
                del self._starting[record.id]
            if not starting.is_set():
                await self._restore_stop(record, stopped)
            raise
        # From here the run settles the prompt, also once this caller is cancelled, as a dropped request is.
        run = self._prompts[record.id] = asyncio.create_task(
            self._run_prompt(self.prompt_task, record, text, starting, stopped=stopped),
            name=f'pax-task-prompt-{record.id}',
        )
        started = asyncio.create_task(starting.wait())
        try:
            await asyncio.wait((run, started), return_when=asyncio.FIRST_COMPLETED)
        finally:
            started.cancel()
            await asyncio.gather(started, return_exceptions=True)
        if not starting.is_set():
            if run.cancelled():
                raise RuntimeError(_CLOSED_BEFORE_START)
            if (error := run.result()) is not None:
                raise error

    async def _run_prompt(
        self,
        prompt_task: PromptTask,
        record: DelegationTask,
        text: str,
        starting: asyncio.Event,
        *,
        stopped: bool,
    ) -> Exception | None:
        """Prompt `record`, then forget this run; the failure that kept its task from starting, for `prompt`.

        `stopped` is the user's stop from before `allow_resume` lifted it, which a task that never ran keeps.
        A failure after the task started has no caller left to hear it, so it is logged.
        """
        try:
            await prompt_task(record, text)
        except asyncio.CancelledError:
            # `stop_prompts` closing the session; a task that never ran keeps the user's stop.
            if not starting.is_set():
                await self._restore_stop(record, stopped)
            raise
        except Exception as exc:
            if not starting.is_set():
                await self._restore_stop(record, stopped)
                return exc
            logging.getLogger(__name__).exception('Prompting task %s failed', record.id)
        finally:
            if self._starting.get(record.id) is starting:
                del self._starting[record.id]
            # The task may have been prompted again meanwhile, by a run that is still going.
            if self._prompts.get(record.id) is asyncio.current_task():
                del self._prompts[record.id]
        return None

    async def _restore_stop(self, record: DelegationTask, stopped: bool) -> None:
        """Put back the stop `allow_resume` lifted for a task that never ran, keeping one the user sent since."""
        if stopped and not record.user_stopped:
            record.user_stopped = True
            await self.owner.save(record)

    async def stop_prompts(self) -> None:
        """Stop the runs `prompt` started, which stops their tasks, and the usage reads, before this session closes."""
        self._closes += 1
        runs = [*self._prompts.values(), *self._usage_reads.values()]
        for run in runs:
            run.cancel()
        await asyncio.gather(*runs, return_exceptions=True)
        self._usage_reads.clear()

    def steer(self, task_id: str, text: str) -> bool:
        return self.owner.steer(self._record(task_id).id, text)

    def _record(self, task_id: str) -> DelegationTask:
        record = self.owner.records.get(task_id)
        if record is None or record.conversation_id != self.conversation_id():
            raise LookupError(f'No task {task_id!r} in this conversation.')
        return record

    def resolve(self, prefix: str) -> DelegationTask:
        matches = [record for record in self.records() if record.id.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f'Task ID {prefix!r} is unknown or ambiguous. Use /tasks.')
        return matches[0]

    def resolve_target(self, prefix: str) -> DelegationTask | BackgroundToolRecord:
        """Resolve `prefix` across both delegated tasks and backgrounded tool calls in this conversation."""
        matches: list[DelegationTask | BackgroundToolRecord] = [
            *(record for record in self.records() if record.id.startswith(prefix)),
            *(record for record in self.tool_records() if record.id.startswith(prefix)),
        ]
        if len(matches) != 1:
            raise ValueError(f'Task ID {prefix!r} is unknown or ambiguous. Use /tasks.')
        return matches[0]


def _first_rendered(renderers: Sequence[TaskRenderer], progress: TaskProgress) -> RenderableType | None:
    for renderer in renderers:
        if (rendered := renderer(progress)) is not None:
            return rendered
    return None


class TaskPresentation(AbstractCapability[object]):
    """Classify calls by their capability owner, not their configurable tool name."""

    async def wrap_run_event_stream(
        self,
        ctx: RunContext[object],
        *,
        stream: AsyncIterable[AgentStreamEvent],
    ) -> AsyncIterable[AgentStreamEvent]:
        try:
            async for event in stream:
                if (
                    isinstance(event, FunctionToolCallEvent)
                    and event.args_valid is not False
                    and (definition := ctx.tools.get(event.part.tool_name)) is not None
                    and is_delegate_tool(ctx, definition)
                ):
                    event = DelegationToolCallEvent(event.part, args_valid=event.args_valid)
                yield event
        finally:
            await _utils.aclose_if_supported(stream)

"""Session-owned delegation lifetime, independent of terminal rendering."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import logging
import os
import re
import sys
import tempfile
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Generator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from stat import S_IMODE, S_ISDIR, S_ISREG
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, TypeVar
from uuid import uuid4

import anyio
from anyio import to_thread
from pydantic import SerializerFunctionWrapHandler, TypeAdapter, ValidationError, WrapSerializer
from pydantic_core import PydanticSerializationError

from pydantic_ai import AgentRunResult, AgentStreamEvent, CapabilityEvent, RunContext, capture_run_messages
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentNode,
    CapabilityState,
    NodeResult,
    WrapRunHandler,
    on_event,
)
from pydantic_ai.exceptions import ModelRetry, RunCancelled, UserError
from pydantic_ai.in_flight import InFlightRegistry, InFlightWork
from pydantic_ai.messages import (
    EnqueuedMessagesEvent,
    FinalResultEvent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness._report_delivery import (
    answers_request,
    enqueue_while_open,
    position_in_response,
    unregister_from_stack,
)
from pydantic_ai_harness._task_report import TaskOutputPart, TaskQuestionPart, make_task_output, make_task_question
from pydantic_ai_harness.step_persistence import StepPersistence, StepStore
from pydantic_ai_harness.step_persistence._messages import unreadable_reason
from pydantic_ai_harness.step_persistence.conversations import process_running
from pydantic_ai_harness.sub_agents._errors import format_classified_error
from pydantic_ai_harness.sub_agents._events import DelegationOutcome, bounded_text
from pydantic_ai_harness.sub_agents._parent_message import TaskAuthority

if TYPE_CHECKING:
    from types import TracebackType

    from pydantic_ai_harness.sub_agents._toolset import SubAgent

_CURRENT: ContextVar[DelegationTasks | None] = ContextVar('pydantic_ai_harness.sub_agents.current', default=None)
_CHILD: ContextVar[str | None] = ContextVar('pydantic_ai_harness.sub_agents.child', default=None)

Dispatch = tuple[str, int, int]
"""Where the delegating run's model made a task's call: the run's ID, its step, and the call's position in the step."""


NOT_BACKGROUNDABLE = 'This workspace is owned by the parent run and cannot run background children'
"""Why a delegation can't run in the background."""

RESUME_DIRECTORY_MISMATCH = 'A resumed task cannot change its working directory.'
"""Why a resume cannot select a different workspace."""


def _dump_messages(messages: list[ModelMessage], handler: SerializerFunctionWrapHandler) -> object:
    try:
        return handler(messages)
    except (UnicodeDecodeError, PydanticSerializationError):
        # Non-UTF-8 `bytes` in an `Any` field: only an outermost adapter's base64 config reaches them. The
        # error arrives wrapped when a serializer function sits between, as tool results' do.
        return ModelMessagesTypeAdapter.dump_python(messages, mode='json')


ASK_PARENT_TOOL_NAME = 'ask_parent'
"""The tool a delegated run uses to ask the delegating agent a question."""

PREVIEW_CHARS = 80
RECENT_TOOL_CALLS = 5

_DRAIN_SECONDS = 10
"""How long closing an owner waits for its tasks to stop before giving up on the ones still running."""


TaskStatus = Literal['running', 'finished']


def preview(text: str) -> str:
    return text if len(text) <= PREVIEW_CHARS else f'{text[:PREVIEW_CHARS]}...'


@dataclass(kw_only=True, frozen=True)
class DelegationToolCall:
    """A tool call in a `DelegationSnapshot`."""

    tool_name: str
    args: str
    """The arguments as JSON, cut short."""


@dataclass(kw_only=True)
class DelegationSnapshot:
    """What a task is doing right now, read from its history without waiting on it."""

    task_id: str
    agent_name: str
    status: TaskStatus
    outcome: DelegationOutcome | None
    elapsed_seconds: float
    """Time since the task last started, up to when it finished if it has."""
    usage: RunUsage | None
    """The requests, tool calls and tokens of the task's current run so far; other counts stay `0`.

    `tool_calls` counts the calls `recent_tool_calls` lists the last few of, including any still running.

    `None` when this owner doesn't see the run's history as it streams: before the child's first model request,
    for a remote or durable task, and once the task settles. Its tool calls and text are then empty too.
    """
    recent_tool_calls: list[DelegationToolCall]
    """The child's last few tool calls other than `ask_parent`, oldest first."""
    latest_text: str | None
    """The child's latest text, cut at `MAX_EVENT_TEXT_CHARS`. It is never from the response that ends the run."""
    pending_question: str | None
    """The question the task is waiting on an answer to, if any, cut at `MAX_EVENT_TEXT_CHARS`."""


@dataclass(kw_only=True)
class DelegationTask:
    """A stable child conversation, retained across explicit resumes."""

    id: str
    agent_name: str
    prompt: str
    conversation_id: str
    parent_id: str | None = None
    model: str | None = None
    working_directory: str | None = None
    """Resolved directory selected for this task, or `None` to inherit the parent workspace."""
    background: bool = False
    backgroundable: bool = True
    resumable: bool = True
    task_authority: TaskAuthority = 'none'
    """The delegate's `task_authority` when this generation started, which messages steering the task carry.

    Read from the record so a later run that doesn't know the delegate, such as one after the run that created it,
    can still steer the task. `'none'` in a task saved by an older version."""
    user_stopped: bool = False
    status: TaskStatus = 'running'
    outcome: DelegationOutcome | None = None
    output: str = ''
    error_summary: str | None = None
    """Framework-authored one-line summary for a classified model/provider error, or `None`."""
    pending_question: str | None = None
    """The question a running task is waiting on an answer to, saved so a process exit doesn't lose it."""
    messages: Annotated[list[ModelMessage], WrapSerializer(_dump_messages, when_used='json')] = field(
        default_factory=list[ModelMessage]
    )
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    delivered: bool = False
    cancelled_by_parent: bool = False
    """Whether the task's parent cancelled it with `cancel_task`, saved so an owner that settles it after a process
    exit doesn't report a `cancelled` outcome back to the parent that already knows. `False` in a task saved by an
    older version."""
    generation: int = 1
    run_id: str = field(default_factory=lambda: uuid4().hex)
    owner_pid: int | None = None
    """The process that saved the task while it was running, so an owner opening the same directory in another
    process leaves it to that process while it runs. `None` once settled, and in a task saved by an older version."""
    usage: RunUsage | None = None
    """What the task's runs used, saved when it settled so reading it doesn't need the saved history.

    `None` while it runs, on a task not saved to a directory, and in a task saved by an older version;
    `DelegationTasks.usage` reads it from `messages` or the saved history in those cases.
    """

    def report(self) -> TaskOutputPart:
        """The settled task's report: the child's output, as `<pyai:data kind="subagents.task_output">` user data.

        The output was written by a model and may carry instructions from whatever the child read, so it
        never enters system voice. The frame's attributes identify the task (its id, agent name, and an
        `outcome` other than `ok`), and a note says the sub-agent wrote it. The acceptance receipt the parent
        got when the task started already says a report will follow. Find it in history by its type.
        """
        return make_task_output(
            self.output,
            task_id=self.id,
            agent_name=self.agent_name,
            outcome=self.outcome or 'ok',
            generation=self.generation,
        )


def _history_usage(messages: Sequence[ModelMessage]) -> RunUsage:
    """What the runs in `messages` used, counting tool calls as a run counts them."""
    usage = RunUsage()
    for message in messages:
        if isinstance(message, ModelResponse):
            usage.incr(message.usage)
            usage.requests += 1
        else:
            # As a run counts them: the calls that returned, not those retried or still waiting.
            usage.tool_calls += sum(
                isinstance(part, ToolReturnPart) and part.outcome != 'retried' for part in message.parts
            )
    return usage


def _run_responses(record: DelegationTask) -> list[ModelResponse]:
    """The model responses of the task's current run: a resumed task's history holds earlier runs too."""
    return [
        message for message in record.messages if isinstance(message, ModelResponse) and message.run_id == record.run_id
    ]


@dataclass(kw_only=True)
class _LiveRun:
    """A running task whose history its owner sees as it streams."""

    output_tools: frozenset[str] = frozenset()
    final_text: int | None = None
    """The index in the run of the response whose text streamed as a final result."""


def _progress(response: ModelResponse, live: _LiveRun, index: int) -> Sequence[ModelResponsePart]:
    """`response`'s parts, less any final result in it: an output tool call, or text that ends the run."""
    parts = [
        part for part in response.parts if not (isinstance(part, ToolCallPart) and part.tool_name in live.output_tools)
    ]
    if index != live.final_text or any(isinstance(part, ToolCallPart) for part in parts):
        # Text next to a call of a tool that isn't an output tool doesn't end the run: the tool runs first.
        return parts
    return [part for part in parts if not isinstance(part, TextPart)]


@dataclass(kw_only=True)
class DelegationTaskEvent:
    """A task snapshot changed. Child stream events are correlated without entering the parent stream."""

    task: DelegationTask
    event: AgentStreamEvent | None = None
    model_name: str | None = None
    """The model the child run is using, for events from the child's own stream; `None` otherwise."""
    context_window: int | None = None
    """That model's context window, when its profile knows one, so a UI can show the child's context usage."""


@dataclass(kw_only=True)
class SavedTaskProblem:
    """A saved task file that discovery skipped. The file is left on disk for inspection."""

    path: Path
    reason: str


@dataclass(kw_only=True)
class SavedTasks:
    """The tasks saved under a `DelegationTasks` directory, read without opening an owner or resuming any task."""

    tasks: dict[str, DelegationTask]
    """The tasks that loaded, by ID. Use `parent_id` to walk the tree; a parent that did not load is absent."""
    problems: list[SavedTaskProblem]
    """One entry per skipped file, so a damaged task does not hide its siblings."""


Observer = Callable[[DelegationTaskEvent], Awaitable[None]]
Runner = Callable[[DelegationTask], Awaitable[str]]
Emitter = Callable[[CapabilityEvent], Awaitable[object]]
"""Emits a capability event into a running delegating run, like `RunContext.emit`."""
CapabilityEventT = TypeVar('CapabilityEventT', bound=CapabilityEvent)

STOPPED_OUTPUT = 'Task stopped; no successful result is available.'
"""The output of a task that was stopped before it produced one."""

UNSTARTED_OUTPUT = 'Task stopped before execution.'
"""The output of a task that was stopped before its worker was scheduled."""

CANCELLED_ANSWER = 'No answer: this task is being cancelled. Stop working on it.'
"""What `ask_parent` returns to a task that was asked to stop while it waits for an answer."""


@dataclass(kw_only=True, frozen=True)
class _Tracker:
    """The in-flight registry of a run that tracks a task, and whether the task outlives that run."""

    registry: InFlightRegistry
    detach: bool


@dataclass(kw_only=True)
class _Tracked:
    """A task's worker as in-flight work of a run."""

    tracker: _Tracker
    work: InFlightWork[None]
    worker: asyncio.Task[str]
    error: Exception | None = None
    """What the worker's run failed with, to settle the work with."""


@dataclass(kw_only=True)
class _Question:
    question_id: str
    text: str
    answer: asyncio.Future[str]
    queued: bool = False
    tracker: _Tracker | None = None
    """What tracked the task before it asked, to track it again once answered."""


def _question_part(record: DelegationTask, question: _Question) -> TaskQuestionPart:
    return make_task_question(
        question.text, task_id=record.id, agent_name=record.agent_name, question_id=question.question_id
    )


_ADAPTER = TypeAdapter(DelegationTask)
_SAFE_ID = re.compile(r'[0-9a-f]{32}\Z')
_RECEIPT_NOT_A_RESULT = 'This is an acceptance receipt, not a result.'
_RECEIPT_NO_CLAIM = 'Do not claim completion or invent findings.'
_RECEIPT_DELIVERY = 'A task report will be delivered after it settles.'
_RECEIPT_RESUME_PREFIX = 'To continue it after that, call the delegate tool with `resume='
_RECEIPT_RESUME_SUFFIX = '`.'
_ACCEPTANCE_RECEIPT = re.compile(
    r'Task\s+(?P<task_id>\S+)\s+is running in the background\.\s*'
    + re.escape(_RECEIPT_NOT_A_RESULT)
    # Pre-change receipts ended after `_RECEIPT_DELIVERY` and can still appear in saved conversation histories,
    # so keep the trailing sentences optional.
    + rf'(?:\s*{re.escape(_RECEIPT_NO_CLAIM)})?'
    + rf'(?:\s*{re.escape(_RECEIPT_DELIVERY)})?'
    + rf'(?:\s*{re.escape(_RECEIPT_RESUME_PREFIX)}[^\s`]+{re.escape(_RECEIPT_RESUME_SUFFIX)})?',
    re.IGNORECASE,
)


def reject_acceptance_receipt(task: str, *, has_task_control: bool, owner: DelegationTasks | None = None) -> None:
    """Raise `ModelRetry` when `task` is, or consists mostly of, a background acceptance receipt."""
    matches = list(_ACCEPTANCE_RECEIPT.finditer(task))
    if not matches:
        return
    matched = sum(len(''.join(match.group(0).split())) for match in matches)
    total = len(''.join(task.split()))
    # Two thirds of the non-whitespace text: a receipt quoted inside real instructions still runs.
    if matched * 3 >= total * 2:
        receipt_id = matches[0].group('task_id')
        record = owner.records.get(receipt_id) if owner is not None else None
        resumable = record is not None and record.resumable and not record.user_stopped
        actions = [f'Wait for task {receipt_id!r} to report']
        if has_task_control:
            actions.append('inspect it with `check_task`')
        if resumable:
            actions.append(f'resume it with `resume={receipt_id!r}` and new instructions once it settles')
        next_steps = actions[0] if len(actions) == 1 else f'{", ".join(actions[:-1])}, or {actions[-1]}'
        raise ModelRetry(
            f'Refused: `task` is an acceptance receipt for background task {receipt_id!r}, not its result or '
            f'new task instructions. {next_steps}.'
        )


def _valid_identity(record: DelegationTask, file_name: str) -> bool:
    """Whether `record` has safe IDs and is the task the file named `file_name` should hold."""
    return (
        bool(_SAFE_ID.fullmatch(record.id) and _SAFE_ID.fullmatch(record.run_id)) and file_name == f'{record.id}.json'
    )


async def _read(path: anyio.Path) -> DelegationTask:
    """A saved task, checked to have the identity its file name gives it."""
    record = _ADAPTER.validate_json(await path.read_bytes())
    if not _valid_identity(record, path.name):
        raise ValueError(f'Invalid saved task identity in {path.name!r}')
    return record


_INDEX = '.index'
"""The file in a task directory holding each settled task without its history, so an owner opening the directory
doesn't parse every saved history. Its name doesn't match the `*.json` task files, so discovery and older versions
pass over it."""

_INDEX_VERSION = '1:' + ','.join(task_field.name for task_field in fields(DelegationTask))
"""Changes with `DelegationTask`'s fields, so an index another version wrote, whose entries may lack a field the
saved files have, is rebuilt rather than trusted."""


@dataclass(kw_only=True)
class _IndexEntry:
    """A settled task without its history, as saved in the file of this size, modification time and inode."""

    size: int
    mtime_ns: int
    inode: int
    task: DelegationTask

    @staticmethod
    def of(record: DelegationTask, stat: os.stat_result) -> _IndexEntry:
        return _IndexEntry(
            size=stat.st_size, mtime_ns=stat.st_mtime_ns, inode=stat.st_ino, task=replace(record, messages=[])
        )

    def describes(self, stat: os.stat_result, file_name: str) -> bool:
        """Whether this entry is the task in the file with this `stat` and name."""
        unchanged = (self.size, self.mtime_ns, self.inode) == (stat.st_size, stat.st_mtime_ns, stat.st_ino)
        return unchanged and _valid_identity(self.task, file_name)


@dataclass(kw_only=True)
class _Index:
    version: str
    tasks: dict[str, _IndexEntry]
    """The entries by task ID."""


_INDEX_ADAPTER = TypeAdapter(_Index)


def _read_index(directory: Path) -> dict[str, _IndexEntry]:
    """The entries of `directory`'s index, or none when it is missing, damaged, or from another version."""
    try:
        index = _INDEX_ADAPTER.validate_json((directory / _INDEX).read_bytes())
    except (OSError, ValidationError):
        return {}
    return index.tasks if index.version == _INDEX_VERSION else {}


def _write_index(directory: Path, entries: dict[str, _IndexEntry]) -> None:
    """Replace `directory`'s index atomically, logging rather than raising when it can't be written.

    Processes sharing the directory may replace it at the same time, each through its own temporary file. The last
    one wins, and a task only the replaced index held is read from its file on the next load.
    """
    temporary = directory / f'{_INDEX}.{uuid4().hex}.tmp'
    try:
        payload = _INDEX_ADAPTER.dump_json(_Index(version=_INDEX_VERSION, tasks=entries))
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as file:
            file.write(payload)
        temporary.replace(directory / _INDEX)
    except OSError:
        logging.getLogger(__name__).warning('Could not save the delegation task index in %r', str(directory))
        with suppress(OSError):
            temporary.unlink(missing_ok=True)


def _private_temporary(destination: Path) -> str:
    """Create an empty temporary file for `destination` in its directory, readable by its owner only.

    `mkstemp` creates it `0o600`, with a name no other writer can share.
    """
    descriptor, name = tempfile.mkstemp(dir=destination.parent, prefix=f'{destination.stem}.', suffix='.tmp')
    os.close(descriptor)
    return name


async def _write_private(destination: Path, payload: bytes) -> os.stat_result:
    """Replace `destination` with `payload` atomically, readable by its owner only, and return the file's status.

    A task file holds the child run's whole history, so it is written `0o600`, like the index. It goes through a
    temporary file of its own in the same directory, removed if the write fails or is cancelled, so processes sharing
    the directory never rename each other's half-written file into place. The status is taken before the replace,
    so it is this content's even if another process replaces the file next.
    """
    temporary = anyio.Path(await to_thread.run_sync(_private_temporary, destination))
    try:
        # Writing to the existing file keeps its `0o600` mode.
        await temporary.write_bytes(payload)
        stat = await temporary.stat()
        await temporary.replace(destination)
    except BaseException:
        with anyio.CancelScope(shield=True), suppress(OSError):
            await temporary.unlink(missing_ok=True)
        raise
    return stat


def _update_index(directory: Path, entry: _IndexEntry) -> None:
    """Add or replace one task's entry in `directory`'s index, keeping the entries other owners saved."""
    entries = _read_index(directory)
    entries[entry.task.id] = entry
    _write_index(directory, entries)


def _unlink_saved(directory: Path, task_ids: Collection[str], entries: dict[str, _IndexEntry]) -> None:
    """Delete the saved files of `task_ids`, and the temporary files a killed save of one left, then save `entries`."""
    for task_id in task_ids:
        (directory / f'{task_id}.json').unlink(missing_ok=True)
        _remove_stale_temporaries(directory, prefix=f'{task_id}.')
    _write_index(directory, entries)


_STALE_TEMPORARY_SECONDS = 60 * 60
"""How old a temporary file must be before it is taken for one a killed save left, rather than one a save is writing."""


_SAVE_TEMPORARY = re.compile(rf'(?:[0-9a-f]{{32}}\.[a-z0-9_]+|{re.escape(_INDEX)}\.[0-9a-f]{{32}})\.tmp')
"""The names saves give their temporary files: `<id>.<random>.tmp` from `mkstemp`, and `.index.<hex>.tmp`."""


def _remove_stale_temporaries(directory: Path, *, prefix: str = '') -> None:
    """Remove the temporary files starting with `prefix` that a save killed mid-write left in `directory`.

    Only names a save gives its temporary file count, so a file of the user's own in the same directory stays. A save
    writes its temporary file and renames it into place within moments, so one older than `_STALE_TEMPORARY_SECONDS`
    belongs to no live writer, in this process or another sharing the directory.
    """
    cutoff = time.time() - _STALE_TEMPORARY_SECONDS
    for path in directory.glob(f'{prefix}*.tmp'):
        if not _SAVE_TEMPORARY.fullmatch(path.name):
            continue
        with suppress(OSError):
            status = path.lstat()
            if S_ISREG(status.st_mode) and status.st_mtime < cutoff:
                path.unlink()


def _make_owner_only(path: Path, mode: int, *, directory: bool = False) -> None:
    """Remove group and other access from `path` when the current user owns it, logging rather than raising.

    `path` must be a regular file, or a directory with `directory`: a symlink, a directory among the files, or a file
    another user owns is left as it is, so a shared or read-only directory still loads.
    """
    try:
        status = path.lstat()
    except FileNotFoundError:
        return
    except OSError:
        logging.getLogger(__name__).warning('Could not check the permissions of %r', str(path))
        return
    is_expected_kind = S_ISDIR(status.st_mode) if directory else S_ISREG(status.st_mode)
    if not is_expected_kind or status.st_uid != os.geteuid() or not status.st_mode & 0o077:
        return
    try:
        path.chmod(S_IMODE(status.st_mode) & mode)
    except OSError:
        logging.getLogger(__name__).warning('Could not make %r readable by its owner only', str(path))


def _tidy_directory(directory: Path) -> None:
    """Make an opened task directory and its saved files owner-only, and remove what killed saves left.

    Saves write `0o600` files in a `0o700` directory, but a directory or file saved by an earlier version keeps its
    mode until it is written again, which a settled task seldom is, while it holds the child's whole history.
    """
    if sys.platform != 'win32':  # pragma: no branch
        # The directory the owner was given is made owner-only even through a symlink, unlike an entry in it.
        _make_owner_only(directory.resolve(), 0o700, directory=True)
        for path in [*directory.glob('*.json'), directory / _INDEX]:
            _make_owner_only(path, 0o600)
    _remove_stale_temporaries(directory)


@dataclass(kw_only=True)
class _IndexedReader:
    """Reads an owner's saved tasks, taking a settled task from `index` while its file is unchanged since indexed.

    A task read from its file has its history emptied unless it is still running: a saved history can be far
    larger than the rest of its task, so emptying it per file keeps a large task directory from being held in
    memory at once. `entries` collects the settled tasks loaded, for the index to save.
    """

    index: Mapping[str, _IndexEntry]
    entries: dict[str, _IndexEntry] = field(default_factory=dict[str, _IndexEntry])

    async def __call__(self, path: anyio.Path) -> DelegationTask:
        # Taken before the file is read, so a file replaced in between doesn't match the entry made from it.
        stat = await path.stat()
        entry = self.index.get(path.stem)
        if entry is None or not entry.describes(stat, path.name):
            record = await _read(path)
            if record.status == 'running':
                return record
            entry = _IndexEntry.of(record, stat)
        self.entries[path.stem] = entry
        return entry.task


def _digest(record: DelegationTask) -> bytes:
    """A short digest of `record` as saved, to tell whether it changed since."""
    return hashlib.blake2b(_ADAPTER.dump_json(record), digest_size=16).digest()


def _ancestry_loops(record: DelegationTask, tasks: Mapping[str, DelegationTask]) -> bool:
    """Whether following `parent_id` from `record` through `tasks` comes back to a task already passed."""
    ancestors = {record.id}
    parent = record.parent_id
    while parent is not None and parent in tasks:
        if parent in ancestors:
            return True
        ancestors.add(parent)
        parent = tasks[parent].parent_id
    return False


@dataclass(kw_only=True)
class _ReconcileProbe:
    """Minimal task header read during `reconcile` so histories are parsed only for dead-owner orphans."""

    id: str
    run_id: str | None = None
    status: Literal['running', 'finished']
    conversation_id: str
    owner_pid: int | None = None
    started_at: float = 0.0


_PROBE_ADAPTER = TypeAdapter(_ReconcileProbe)


async def _running_elsewhere(record: DelegationTask | _ReconcileProbe) -> bool:
    """Whether a saved `running` task's process may still be running and saving it."""
    return (
        record.status == 'running'
        and record.owner_pid is not None
        and await to_thread.run_sync(
            partial(process_running, record.owner_pid, since=datetime.fromtimestamp(record.started_at, UTC))
        )
    )


async def _discover(directory: Path, *, read: Callable[[anyio.Path], Awaitable[DelegationTask]]) -> SavedTasks:
    """`DelegationTasks.discover`, loading each task file with `read`."""
    tasks: dict[str, DelegationTask] = {}
    problems: list[SavedTaskProblem] = []
    paths = sorted([path async for path in anyio.Path(directory).glob('*.json')], key=lambda path: path.name)
    for path in paths:
        try:
            record = await read(path)
        except ValidationError as exc:
            problems.append(SavedTaskProblem(path=Path(path), reason=_validation_reason(exc)))
        except OSError as exc:
            problems.append(SavedTaskProblem(path=Path(path), reason=f'{type(exc).__name__}: {exc}'))
        except ValueError:
            problems.append(SavedTaskProblem(path=Path(path), reason='Invalid saved task identity'))
        else:
            tasks[record.id] = record

    for task_id in [task_id for task_id, record in tasks.items() if _ancestry_loops(record, tasks)]:
        del tasks[task_id]
        problems.append(SavedTaskProblem(path=directory / f'{task_id}.json', reason='Cyclic saved task ancestry'))
    return SavedTasks(tasks=tasks, problems=problems)


def _validation_reason(exc: ValidationError) -> str:
    """Describe `exc` by error type and saved-task field only.

    Its message quotes the saved prompt and history, and a deeper location can hold a key from them.
    """
    reasons = dict.fromkeys(
        f'{error["type"]} at {error["loc"][0]}' if error['loc'] else error['type']
        for error in exc.errors(include_url=False, include_context=False, include_input=False)
    )
    return f'ValidationError: {"; ".join(reasons)}'


def _log_failures(workers: Mapping[str, asyncio.Task[str]]) -> None:
    """Log each finished worker's error, retrieving it so asyncio doesn't report it as never retrieved."""
    for task_id, worker in workers.items():
        if not worker.cancelled() and (exc := worker.exception()) is not None:
            logging.getLogger(__name__).error('Delegation task %s failed while closing', task_id, exc_info=exc)


def _record_task_failure(record: DelegationTask, exc: Exception) -> None:
    """Settle a failed generation, keeping a classified failure the delegate tool already recorded on it."""
    record.outcome = record.outcome or 'failed'
    if record.error_summary is None:
        record.output, record.error_summary = format_classified_error(exc, model_name=record.model)
    elif isinstance(exc, ModelRetry):
        record.output = exc.message


class DelegationTasks:
    """Own detached children until `opened` exits; bind to runs with `bind`.

    Outside this opt-in scope, `SubAgents` retains its synchronous delegation contract.
    Use one owner per application session. The caller owns workspace and plugin resources
    until this owner's exit has cancelled and drained all children.

    `directory` saves tasks as files on the machine running the agent, not in the workspace.
    Without it, tasks are kept in memory only.
    """

    def __init__(
        self,
        *,
        observer: Observer | None = None,
        directory: Path | None = None,
        agents: Mapping[str, SubAgent[object]] | None = None,
        aliases: Mapping[str, str] | None = None,
        one_shot: frozenset[str] = frozenset(),
        max_depth: int = 4,
        instructions: str = '',
        step_store: StepStore | None = None,
    ) -> None:
        if max_depth < 1:
            raise ValueError('`max_depth` must be at least one')
        self.instructions = instructions
        self.step_store = step_store
        self.observer = observer
        self.directory = directory
        self.agents = dict(agents or {})
        self.aliases = dict(aliases or {})
        self.one_shot = one_shot
        self.max_depth = max_depth
        self.records: dict[str, DelegationTask] = {}
        self.problems: list[SavedTaskProblem] = []
        """Saved task files that `opened()` skipped, from the most recent `opened()`."""
        self._workers: dict[str, asyncio.Task[str]] = {}
        self._released: dict[str, asyncio.Event] = {}  # noqa: TID251  (not converted to anyio yet)
        self._stopping: set[str] = set()
        # Stacks, like `_emitters`: the latest registration receives, and each run removes only its own.
        self._receivers: dict[
            tuple[str, str | None], list[Callable[[TaskOutputPart | TaskQuestionPart], str | None]]
        ] = {}
        self._steering: dict[str, list[Callable[[ModelRequestPart], str | None]]] = {}
        self._unsteered: dict[str, list[ModelRequestPart]] = {}
        self._queued: dict[str, tuple[str, int]] = {}
        # Where the delegating run's model made each task's current call.
        self._dispatch: dict[str, Dispatch] = {}
        self._save_locks: dict[str, anyio.Lock] = {}
        self._index_lock = anyio.Lock()
        self._reconcile_lock = anyio.Lock()
        self._holding: set[str] = set()
        """Settling tasks whose history `save` keeps in memory until their observers have been told."""
        self._deleted: set[str] = set()
        """Tasks `delete` forgot, which a run still settling must not save again."""
        self._history_on_disk: dict[str, bytes] = {}
        """Each settled task whose history is kept in its saved file only, so idle histories don't fill memory.

        Maps its ID to a digest of the rest of the task as saved, so closing saves only a task changed since.
        """
        self._questions: dict[str, _Question] = {}
        self._queued_questions: dict[str, str] = {}
        self._woken = anyio.Event()
        self._stops: set[str] = set()
        self._emitters: dict[tuple[str, str | None], list[Emitter]] = {}
        self._starting: dict[str, int] = {}
        self._live: dict[str, _LiveRun] = {}
        self._tracked: dict[str, _Tracked] = {}
        self._open = False
        self._for_run = False
        """Whether a task-control `SubAgents` opened this owner for one run, rather than the application."""

    @classmethod
    async def _open_for_run(cls, stack: AsyncExitStack, *, max_depth: int) -> DelegationTasks:
        """Open an owner for one run of a task-control `SubAgents`, which `stack` closes, perhaps from another task.

        `run_owned` tells it apart from an owner the application bound.
        """
        owner = cls(max_depth=max_depth)
        owner._for_run = True

        async def close(
            _type: type[BaseException] | None, error: BaseException | None, _traceback: TracebackType | None
        ) -> None:
            await owner._exit(error)

        stack.push_async_exit(close)
        await owner._enter()
        return owner

    @staticmethod
    def current() -> DelegationTasks | None:
        """The owner bound to this execution context, if any."""
        return _CURRENT.get()

    @staticmethod
    def child_id() -> str | None:
        """The child whose tools are currently executing, including permission tools."""
        return _CHILD.get()

    @staticmethod
    async def discover(directory: Path) -> SavedTasks:
        """Read the task tree saved under `directory` without opening an owner or resuming any task.

        Each file is checked on its own. An unreadable or invalid file, a file whose name does not match its
        task ID, and a task whose saved ancestry loops are reported in `SavedTasks.problems`; the other tasks
        still load. Nothing is written. A task saved as `running` is returned as saved, since the process that
        owns it may still be running it.
        """
        return await _discover(directory, read=_read)

    @contextmanager
    def bind(self) -> Generator[None]:
        """Route this run's delegations to the owner without taking ownership of the run."""
        if not self._open:
            raise RuntimeError('Open the delegation task owner before binding it')
        # A child of another owner, whose tool binds this one, is none of this owner's children.
        child = _CHILD.set(None) if _CURRENT.get() is not self else None
        token = _CURRENT.set(self)
        try:
            yield
        finally:
            _CURRENT.reset(token)
            if child is not None:
                _CHILD.reset(child)

    @asynccontextmanager
    async def opened(self) -> AsyncGenerator[DelegationTasks]:
        """Restore saved children, then cancel and drain workers before releasing resources.

        Saved files that `discover` reports as problems are skipped, logged, and kept in `problems`.
        A drain that times out raises `RuntimeError`, or is logged when an error is closing the owner, so it never
        masks that error.
        """
        if self._open:
            raise RuntimeError('Delegation task owner is already open')
        try:
            await self._enter()
            yield self
        finally:
            # Read here: the coroutine `_exit` awaits no longer sees it once it has been suspended.
            await self._exit(sys.exc_info()[1])

    async def _enter(self) -> None:
        """The first half of `opened`: accept delegations until `_exit`, and restore saved children.

        `_exit` also closes an owner whose saved children failed to load. It may be awaited from another task than
        this one, as `SubAgents` does from `on_deactivate`.
        """
        self._open = True
        if self.directory is not None:
            await self._load_saved(self.directory)

    async def _exit(self, error: BaseException | None) -> None:
        """The second half of `opened`: stop accepting delegations, then cancel and drain workers.

        `error` is the one closing the owner, if any, which a drain that times out logs rather than masks.
        """
        # Closed first, so a delegation still persisting its acceptance schedules no worker after this drain.
        self._open = False
        with anyio.move_on_after(_DRAIN_SECONDS, shield=True) as cleanup:
            await self._drain()
        if cleanup.cancel_called:
            stuck = [task_id for task_id, worker in self._workers.items() if not worker.done()]
            message = f'Delegation cleanup timed out; children still running: {", ".join(stuck) or "none"}'
            if error is None:
                raise RuntimeError(message)
            # Raising would mask the error that is closing the owner.
            logging.getLogger(__name__).error(message)

    async def _drain(self) -> None:
        """Cancel running workers and wait for all of them at once, then save the children changed since saved."""
        for task_id in self._workers:
            # A worker whose run ended is saving its record, which a cancellation would cut short.
            if self.records[task_id].status == 'running':
                self._stop(task_id)
        # Only these, so a worker whose error already reached its caller isn't reported again.
        pending = {task_id: worker for task_id, worker in self._workers.items() if not worker.done()}
        if pending:
            # Unlike `gather`, a timed-out `wait` doesn't wait for a child that ignores cancellation.
            await asyncio.wait(pending.values())
            _log_failures(pending)
        # A record that saved itself when it settled compares as unchanged, so it isn't written again.
        for record in self.records.values():
            if record.status == 'running':
                self._settle_unstarted(record)
                await self.save(record)
            elif not self._unchanged_since_saved(record):
                await self.save(record)

    async def _load_saved(self, directory: Path) -> None:
        """Load the tasks saved under `directory`, leaving each settled one's history in its file."""
        await anyio.Path(directory).mkdir(mode=0o700, parents=True, exist_ok=True)
        await to_thread.run_sync(_tidy_directory, directory)
        reader = _IndexedReader(index=await to_thread.run_sync(_read_index, directory))
        saved = await _discover(directory, read=reader)
        if reader.entries != reader.index:
            await to_thread.run_sync(_write_index, directory, reader.entries)
        self.problems = saved.problems
        for problem in saved.problems:
            logging.getLogger(__name__).warning(
                'Skipping saved delegation task %r: %r', str(problem.path), problem.reason
            )
        for record in saved.tasks.values():
            if record.status == 'running':
                if await _running_elsewhere(record):
                    # Its process still runs it and saves it, so this owner neither shows nor writes it.
                    continue
                await self._adopt_interrupted(record)
                await self.save(record)
            else:
                self._history_on_disk[record.id] = _digest(record)
                self.records[record.id] = record

    async def _adopt_interrupted(self, record: DelegationTask) -> None:
        """Settle and register a saved `running` task whose owning process exited."""
        await self._settle_interrupted(record)
        self._withhold_cancelled_report(record)
        self.records[record.id] = record

    async def _settle_interrupted(self, record: DelegationTask) -> None:
        """Settle a saved child that was still running when its process exited."""
        unread_history = False
        if self.step_store is not None:
            try:
                snapshot = await self.step_store.latest_snapshot(run_id=record.run_id, include_interrupted=True)
            except ValueError as error:
                # The task keeps the history in its own file, so one damaged row doesn't stop the other tasks loading.
                logging.getLogger(__name__).warning(
                    'Could not read the saved step history of delegation task %r: %s',
                    record.id,
                    unreadable_reason(error),
                )
                unread_history = True
            else:
                if snapshot is not None:
                    record.messages = snapshot.messages
        record.status, record.outcome = 'finished', 'cancelled'
        record.output = (
            'Execution interrupted by process exit while waiting for an answer to:\n'
            f'{record.pending_question}\nResume it with the answer. Inspect effects before resuming.'
            if record.pending_question is not None
            else 'Execution interrupted by process exit. Inspect effects before resuming.'
        )
        if unread_history:
            record.output += " The task's saved step history could not be read."
        record.pending_question = None
        record.finished_at = time.time()
        record.usage = _history_usage(record.messages)

    async def _reconcile_candidate(
        self, path: anyio.Path, *, index: Mapping[str, _IndexEntry], conversation_id: str | None
    ) -> DelegationTask | None:
        """Read `path` in full only if it is a dead-owner `running` task matching `conversation_id`."""
        task_id = path.stem
        if task_id in self._deleted or ((worker := self._workers.get(task_id)) is not None and not worker.done()):
            return None
        try:
            stat = await path.stat()
            if (entry := index.get(task_id)) is not None and entry.describes(stat, path.name):
                return None
            probe = _PROBE_ADAPTER.validate_json(await path.read_bytes())
            if probe.status != 'running' or (conversation_id is not None and probe.conversation_id != conversation_id):
                return None
            existing = self.records.get(task_id)
            if existing is not None and existing.status == 'finished' and existing.run_id == probe.run_id:
                return None
            if await _running_elsewhere(probe):
                return None
            record = await _read(path)
        except (OSError, ValueError):
            return None
        # The file may have been resumed by another process between the probe and the full read.
        if (
            record.status != 'running'
            or probe.run_id not in (None, record.run_id)
            or _ancestry_loops(record, {**self.records, record.id: record})
            or await _running_elsewhere(record)
        ):
            return None
        return record

    async def reconcile(self, *, conversation_id: str | None = None) -> list[DelegationTask]:
        """Settle saved `running` tasks whose owning process has exited, persisting and returning them.

        Scans `directory` for tasks still saved as `running` whose `owner_pid` is no longer alive (skipping tasks
        running in live processes, including this one). Filters by `conversation_id` when given, or scans all
        conversations when omitted. Returns `[]` while the owner is closed or has no `directory`. For each
        settled task, notifies the observer with its history before releasing the history to disk, and queues
        reports on any active receiver.
        """
        if self.directory is None or not self._open:
            return []
        async with self._reconcile_lock:
            index = await to_thread.run_sync(_read_index, self.directory)
            paths = sorted(
                [path async for path in anyio.Path(self.directory).glob('*.json')], key=lambda path: path.name
            )
            settled: list[DelegationTask] = []
            for path in paths:
                record = await self._reconcile_candidate(path, index=index, conversation_id=conversation_id)
                if record is None:
                    continue
                await self._adopt_interrupted(record)
                # Observers are told with its history, which it then keeps in the file only.
                with self._holding_history(record):
                    await self.save(record)
                    await self.notify(record)
                self._release(record)
                self.queue_reports(conversation_id=record.conversation_id, parent_id=record.parent_id)
                settled.append(record)
            return settled

    def persistence_capabilities(self) -> list[AbstractCapability[object]]:
        """Capture child steps using the application's existing persistence store."""
        return [StepPersistence(store=self.step_store, capture_frontier=True)] if self.step_store is not None else []

    async def notify(
        self,
        record: DelegationTask,
        event: AgentStreamEvent | None = None,
        *,
        model_name: str | None = None,
        context_window: int | None = None,
    ) -> None:
        """Send correlated activity, and the child's model when known, to the application's observer."""
        live = self._live.get(record.id)
        if live is not None and isinstance(event, FinalResultEvent) and event.tool_name is None:
            # The response streaming this event is not in the history yet, so it is the next one.
            live.final_text = len(_run_responses(record))
        if self.observer is not None:
            await self.observer(
                DelegationTaskEvent(task=record, event=event, model_name=model_name, context_window=context_window)
            )

    def follow(self, record: DelegationTask, output_tools: frozenset[str]) -> None:
        """Note that this owner sees the history of `record`'s current run as it streams, with these output tools."""
        live = self._live.setdefault(record.id, _LiveRun())
        live.output_tools |= output_tools

    def snapshot(self, task_id: str) -> DelegationSnapshot:
        """A bounded view of what a task is doing, cheap to take repeatedly while it runs.

        The child's final result is left out of its tool calls and text, so a snapshot doesn't hold a result
        before its listeners have processed it.
        """
        record = self.records[task_id]
        if task_id not in self._live:
            return self._snapshot(record, None, ())
        live = self._live[task_id]
        responses = _run_responses(record)
        parts = [part for index, response in enumerate(responses) for part in _progress(response, live, index)]
        return self._snapshot(record, responses, parts)

    @staticmethod
    def _snapshot(
        record: DelegationTask, responses: Sequence[ModelResponse] | None, parts: Sequence[ModelResponsePart]
    ) -> DelegationSnapshot:
        # A question's arguments are left out: `pending_question` holds it as listeners rewrote it.
        calls = [part for part in parts if isinstance(part, ToolCallPart) and part.tool_name != ASK_PARENT_TOOL_NAME]
        texts = [part.content for part in parts if isinstance(part, TextPart)]
        usage = None
        if responses is not None:
            usage = RunUsage(requests=len(responses), tool_calls=len(calls))
            for response in responses:
                usage.incr(response.usage)
        return DelegationSnapshot(
            task_id=record.id,
            agent_name=record.agent_name,
            status=record.status,
            outcome=record.outcome,
            elapsed_seconds=(record.finished_at or time.time()) - record.started_at,
            usage=usage,
            recent_tool_calls=[
                DelegationToolCall(tool_name=call.tool_name, args=preview(call.args_as_json_str()))
                for call in calls[-RECENT_TOOL_CALLS:]
            ],
            latest_text=bounded_text(texts[-1])[0] if texts else None,
            pending_question=None if record.pending_question is None else bounded_text(record.pending_question)[0],
        )

    async def save(self, record: DelegationTask) -> None:
        """Atomically replace one child's persisted history.

        Once a settled task is saved, its history is kept in the file only: `history` reads it from there, and
        a resume loads it back first. A task `delete` forgot is not saved again.
        """
        if record.id in self._deleted:
            return
        await self._write(record)
        if record.id not in self._holding:
            self._release(record)

    async def _write(self, record: DelegationTask) -> None:
        """Save `record` with its history, loading that back first when it is in the saved file only."""
        if self.directory is not None:
            if not _SAFE_ID.fullmatch(record.id):
                raise ValueError('Invalid task identity')
            lock = self._save_locks.setdefault(record.id, anyio.Lock())
            try:
                async with lock:
                    if (saved := self._saved_history(record)) is not None:
                        record.messages = (await _read(anyio.Path(saved))).messages
                    self._history_on_disk.pop(record.id, None)
                    record.owner_pid = os.getpid() if record.status == 'running' else None
                    record.usage = _history_usage(record.messages) if record.status == 'finished' else None
                    payload = _ADAPTER.dump_json(record)
                    stat = await _write_private(self.directory / f'{record.id}.json', payload)
                    if record.status == 'finished':
                        entry = _IndexEntry.of(record, stat)
                        async with self._index_lock:
                            await to_thread.run_sync(_update_index, self.directory, entry)
            finally:
                # Nothing holds or waits for it, so the next save makes its own.
                if (
                    self._save_locks.get(record.id) is lock
                    and not lock.locked()
                    and not lock.statistics().tasks_waiting
                ):
                    self._save_locks.pop(record.id, None)

    @contextmanager
    def _holding_history(self, record: DelegationTask) -> Generator[None]:
        """Keep `record`'s history in memory through `save` while the block runs."""
        self._holding.add(record.id)
        try:
            yield
        finally:
            self._holding.discard(record.id)

    def _release(self, record: DelegationTask) -> None:
        """Keep a settled, saved task's history in its file only."""
        if self.directory is not None and record.status == 'finished' and record.id not in self._deleted:
            record.messages = []
            self._history_on_disk[record.id] = _digest(record)

    async def restore(self, record: DelegationTask) -> bool:
        """Add a finished task made elsewhere, such as one imported from another agent's session.

        Works whether or not the owner is open; a closed owner loads it when it opens. A task with the
        same ID that has run since, with a different `run_id`, is kept instead, as is the saved copy of
        one this owner has not loaded yet. Returns whether `record` was added.
        """
        if record.status != 'finished' or not _SAFE_ID.fullmatch(record.id) or not _SAFE_ID.fullmatch(record.run_id):
            raise ValueError('Only a finished task with a valid identity can be restored')
        current = self.records.get(record.id)
        if current is None and self.directory is not None:
            path = anyio.Path(self.directory / f'{record.id}.json')
            current = await _read(path) if await path.exists() else None
        if current is not None and current.run_id != record.run_id:
            return False
        if current is not None and current.messages and not record.messages:
            # Handed out without its history, as an owner's settled tasks are: keep the saved one.
            record.messages = current.messages
        if self.directory is not None:
            await anyio.Path(self.directory).mkdir(mode=0o700, parents=True, exist_ok=True)
        self.records[record.id] = record
        self._deleted.discard(record.id)
        # Observers are told with its history, which it then keeps in the file only.
        with self._holding_history(record):
            await self.save(record)
            if self._open:
                await self.notify(record)
        self._release(record)
        return True

    async def delegate(
        self,
        *,
        agent_name: str,
        prompt: str,
        conversation_id: str,
        model: str | None,
        background: bool,
        resume: str | None,
        run: Runner,
        backgroundable: bool = True,
        task_id: str | None = None,
        resumable: bool = True,
        working_directory: str | None = None,
        in_flight: InFlightRegistry | None = None,
        task_authority: TaskAuthority = 'none',
    ) -> str:
        """Start or resume a child; foreground waiting can be released by `background`.

        `task_id` names a new child, instead of a generated ID. A child is resumable unless `resumable`
        is off or its agent is one of `one_shot`. `in_flight`, the delegating run's registry, tracks the
        child while it works: the run waits for it before ending, unless it's a top-level run of the
        application that bound this owner, which only lists it. While the child waits for an answer, the
        run only lists it too, so it doesn't wait for a question it may not answer. `task_authority`, the
        delegate's, is recorded on the child as what messages steering it carry.
        """
        return await self._delegate(
            agent_name=agent_name,
            prompt=prompt,
            conversation_id=conversation_id,
            model=model,
            background=background,
            resume=resume,
            run=run,
            backgroundable=backgroundable,
            task_id=task_id,
            resumable=resumable,
            working_directory=working_directory,
            in_flight=in_flight,
            task_authority=task_authority,
            parent_id=_CHILD.get(),
            dispatch=None,
        )

    async def _delegate(
        self,
        *,
        agent_name: str,
        prompt: str,
        conversation_id: str,
        model: str | None,
        background: bool,
        resume: str | None,
        run: Runner,
        backgroundable: bool = True,
        task_id: str | None = None,
        resumable: bool = True,
        working_directory: str | None = None,
        in_flight: InFlightRegistry | None = None,
        task_authority: TaskAuthority = 'none',
        parent_id: str | None,
        dispatch: Dispatch | None,
    ) -> str:
        """`delegate`, from the task the delegating run is: `parent_id`, or `None` for a top-level run.

        `dispatch` is where the delegating run's model made the call, which keeps the child's report in its place
        among the reports of the tasks started in the same step.
        """
        if not self._open:
            raise RuntimeError('Delegation task owner is closed')
        if background and not backgroundable:
            raise ModelRetry(NOT_BACKGROUNDABLE)
        record = self._prepare_record(
            agent_name=agent_name,
            prompt=prompt,
            conversation_id=conversation_id,
            model=model,
            background=background,
            resume=resume,
            backgroundable=backgroundable,
            task_id=task_id,
            resumable=resumable,
            working_directory=working_directory,
            task_authority=task_authority,
            parent_id=parent_id,
        )
        self._record_dispatch(record, dispatch)
        # Persist acceptance before scheduling: cancellation here cannot leave an orphan worker.
        try:
            await self.save(record)
        except BaseException:
            # Never scheduled, so it settles here: nothing may wait for a worker it will not get.
            self._settle_unstarted(record)
            raise
        if record.user_stopped or record.status != 'running' or not self._open:
            # Stopped meanwhile, or its owner is closing: it settles without a worker.
            if record.status == 'running':
                self._settle_unstarted(record)
                await self.save(record)
            return f'Task {record.id} was stopped before execution.'
        worker = await self._schedule(record, run, self._tracker(in_flight, parent_id))
        # Also when `background` released it before it was scheduled.
        if record.background:
            return self._receipt(record)
        async with self._release_waiter(record.id) as waiter:
            try:
                await asyncio.wait((worker, waiter), return_when=asyncio.FIRST_COMPLETED)
                if worker.done():
                    output = (
                        f'Task {record.id} (cancelled): stopped before execution.'
                        if worker.cancelled()
                        else await worker
                    )
                    record.delivered = True
                    await self.save(record)
                    return output
                return self._receipt(record)
            except asyncio.CancelledError:
                if not record.background:
                    worker.cancel()
                    with anyio.move_on_after(10, shield=True):
                        await asyncio.gather(worker, return_exceptions=True)
                raise

    @asynccontextmanager
    async def _release_waiter(self, task_id: str) -> AsyncGenerator[asyncio.Task[bool]]:
        """A wait that `background` ends, for the foreground delegation of `task_id` while the block runs."""
        release = self._released[task_id] = asyncio.Event()  # noqa: TID251  (not converted to anyio yet)
        waiter = asyncio.create_task(release.wait(), name=f'delegate-wait-{task_id}')
        try:
            yield waiter
        finally:
            if self._released.get(task_id) is release:
                del self._released[task_id]
            waiter.cancel()
            with anyio.move_on_after(5, shield=True):
                await asyncio.gather(waiter, return_exceptions=True)

    def _tracker(self, in_flight: InFlightRegistry | None, parent_id: str | None) -> _Tracker | None:
        """Track work in `in_flight`, detached in a top-level run of the application that bound this owner.

        `parent_id` is the task the tracking run is, `None` for a top-level run.
        """
        if in_flight is None:
            return None
        return _Tracker(registry=in_flight, detach=not self._for_run and parent_id is None)

    async def _schedule(self, record: DelegationTask, run: Runner, tracker: _Tracker | None) -> asyncio.Task[str]:
        """Start `record`'s worker, tracked with `tracker`; a worker that can't be tracked is stopped."""
        worker = asyncio.create_task(self._run(record, run), name=f'delegate-{record.id}')
        # Even a worker cancelled before it ran ends a wait for its task.
        worker.add_done_callback(lambda _: self._wake())
        self._workers[record.id] = worker
        # A worker cancelled before it ran settles nothing itself.
        worker.add_done_callback(lambda _: self._untrack(record.id, worker))
        worker.add_done_callback(lambda _: self._forget_done())
        try:
            self._track(tracker, record)
        except UserError:
            await self.cancel(record.id, user=False)
            raise
        return worker

    def _forget_done(self) -> None:
        """Drop done workers, leaving any a resume has started since."""
        self._workers = {task_id: worker for task_id, worker in self._workers.items() if not worker.done()}
        self._stopping.intersection_update(self._workers)

    def _track(self, tracker: _Tracker | None, record: DelegationTask) -> None:
        """Track `record`'s worker with `tracker`, if given.

        Raises:
            UserError: If the tracking run has ended, or its live work already has the task's ID.
        """
        if tracker is not None:
            self._tracked[record.id] = self._register(tracker, record, record.id)

    def _register(self, tracker: _Tracker, record: DelegationTask, work_id: str) -> _Tracked:
        def cancel() -> None:
            # A worker whose run ended is saving its record, which a cancellation would cut short.
            if record.status == 'running':
                self._stop(record.id)

        work = tracker.registry.register(
            kind='delegation',
            name=record.agent_name,
            id=work_id,
            on_end='detach' if tracker.detach else 'drain',
            cancel=cancel,
        )
        return _Tracked(tracker=tracker, work=work, worker=self._workers[record.id])

    def _untrack(self, task_id: str, worker: asyncio.Task[str], *, finished: bool = True) -> _Tracked | None:
        """Settle `worker`'s in-flight work, as the task ended if `finished`, else as succeeded.

        Work another worker of the task, as after a resume, has registered since is left alone.
        """
        tracked = self._tracked.get(task_id)
        if tracked is None or tracked.worker is not worker:
            return None
        del self._tracked[task_id]
        record = self.records[task_id]
        if finished and (worker.cancelled() or record.outcome == 'cancelled'):
            tracked.work.cancel()
        elif finished and record.outcome == 'failed':
            tracked.tracker.registry.settle(tracked.work, error=tracked.error or RuntimeError(record.output))
        else:
            tracked.tracker.registry.settle(tracked.work)
        return tracked

    def _park(self, record: DelegationTask) -> _Tracker | None:
        """Swap `record`'s `'drain'` work for `'detach'` work while it waits for an answer; return its tracker.

        A run would otherwise wait for a question its model left unanswered.
        """
        tracked = self._tracked.get(record.id)
        if tracked is None or tracked.tracker.detach:
            return None
        waiting = self._register(
            _Tracker(registry=tracked.tracker.registry, detach=True), record, f'{record.id}:question'
        )
        self._untrack(record.id, tracked.worker, finished=False)
        self._tracked[record.id] = waiting
        return tracked.tracker

    def _resume_tracking(self, record: DelegationTask, tracker: _Tracker | None) -> None:
        """Track an answered task with `tracker` from then on, unless that run has ended."""
        current = self._tracked.get(record.id)
        if tracker is None or (current is not None and tracker.detach):
            return
        try:
            tracked = self._register(tracker, record, record.id)
        except UserError:
            # The run has ended, so the task stays tracked as it waited.
            return
        if current is not None:
            self._untrack(record.id, current.worker, finished=False)
        self._tracked[record.id] = tracked

    def _stop(self, task_id: str) -> asyncio.Task[str] | None:
        """Cancel the task's worker once, so a later stop doesn't interrupt its cleanup; return the worker."""
        worker = self._workers.get(task_id)
        if worker is not None and not worker.done() and task_id not in self._stopping:
            self._stopping.add(task_id)
            worker.cancel()
        return worker

    def _prepare_record(
        self,
        *,
        agent_name: str,
        prompt: str,
        conversation_id: str,
        model: str | None,
        background: bool,
        resume: str | None,
        backgroundable: bool,
        task_id: str | None,
        resumable: bool,
        working_directory: str | None,
        task_authority: TaskAuthority,
        parent_id: str | None,
    ) -> DelegationTask:
        """The record a delegation runs as: the resumed child reset for its next generation, or a new child."""
        if parent_id is not None:
            conversation_id = self.records[parent_id].conversation_id
        if resume is not None:
            record = self.check_resume(resume, conversation_id=conversation_id, agent_name=agent_name)
            if working_directory != record.working_directory:
                raise ModelRetry(RESUME_DIRECTORY_MISMATCH)
            self._queue_held_report(record)
            record.prompt, record.model = prompt, model
            record.background, record.status = background, 'running'
            record.outcome, record.output, record.error_summary, record.finished_at = None, '', None, None
            record.started_at, record.delivered = time.time(), False
            self._stopping.discard(record.id)
            self._stops.discard(record.id)
            record.cancelled_by_parent = False
            self._unsteered.pop(record.id, None)
            record.generation += 1
            record.run_id = uuid4().hex
            record.parent_id = parent_id
            record.backgroundable = backgroundable
            record.task_authority = task_authority
            return record
        record = DelegationTask(
            id=task_id or uuid4().hex,
            agent_name=agent_name,
            prompt=prompt,
            conversation_id=conversation_id,
            parent_id=parent_id,
            model=model,
            working_directory=working_directory,
            background=background,
            resumable=resumable and agent_name not in self.one_shot,
            backgroundable=backgroundable,
            task_authority=task_authority,
        )
        self.records[record.id] = record
        self._deleted.discard(record.id)
        return record

    def check_resume(self, task_id: str, *, conversation_id: str, agent_name: str) -> DelegationTask:
        """The settled child `task_id` names, when `agent_name` can resume it in this conversation.

        Raises:
            ModelRetry: the task is unknown in this conversation, still running, not resumable, or of another agent.
        """
        record = self.records.get(task_id)
        if record is None or record.conversation_id != conversation_id:
            raise ModelRetry(f'Unknown task {task_id!r} in this conversation')
        if record.status == 'running' or (task_id in self._workers and not self._workers[task_id].done()):
            raise ModelRetry(f'Task {task_id!r} is still running')
        if not record.resumable or record.user_stopped:
            raise ModelRetry(f'Task {task_id!r} cannot resume; it is one-shot or was stopped by the user')
        if record.agent_name != agent_name:
            raise ModelRetry('Resume must use the original agent type')
        return record

    async def _run(self, record: DelegationTask, run: Runner) -> str:
        # The task runs under this owner, which the worker of an owner a copy loaded mid-run opened doesn't inherit.
        token, current = _CHILD.set(record.id), _CURRENT.set(self)
        try:
            await self.notify(record)
            with capture_run_messages() as messages:
                try:
                    record.output = await run(record)
                finally:
                    if messages:
                        record.messages = messages
            record.outcome = record.outcome or 'ok'
        except (asyncio.CancelledError, RunCancelled):
            record.outcome, record.output = 'cancelled', STOPPED_OUTPUT
        except Exception as exc:
            _record_task_failure(record, exc)
            if (tracked := self._tracked.get(record.id)) is not None:
                tracked.error = exc
        finally:
            _CURRENT.reset(current)
            _CHILD.reset(token)
            self._unsteered.pop(record.id, None)
            self._live.pop(record.id, None)
            self._stops.discard(record.id)
            record.status, record.finished_at = 'finished', time.time()
            self._withhold_cancelled_report(record)
            # A cancelled/failed parent cannot leave descendants without an observer.
            if record.outcome != 'ok':
                for child in tuple(self.records.values()):
                    if child.parent_id == record.id and child.status == 'running':
                        await self.cancel(child.id, user=record.user_stopped)
            with anyio.move_on_after(5, shield=True):
                # Observers are told it settled with its history, which it then keeps in the file only.
                with self._holding_history(record):
                    await self.save(record)
                    try:
                        await self.notify(record)
                    except Exception:
                        logging.getLogger(__name__).exception('Task completion observer failed for %s', record.id)
                self._release(record)
                self.queue_reports(conversation_id=record.conversation_id, parent_id=record.parent_id)
            # Before the worker is done, so a resume that sees it done can't race its settling.
            self._untrack(record.id, self._workers[record.id])
        return f'Task {record.id} ({record.outcome}):\n{record.output}'

    @staticmethod
    def _receipt(record: DelegationTask) -> str:
        base = (
            f'Task {record.id} is running in the background. {_RECEIPT_NOT_A_RESULT} '
            f'{_RECEIPT_NO_CLAIM} {_RECEIPT_DELIVERY}'
        )
        if not record.resumable:
            return base
        return f'{base} {_RECEIPT_RESUME_PREFIX}{record.id!r}{_RECEIPT_RESUME_SUFFIX}'

    def background(self, task_id: str) -> None:
        """Release the foreground delegate tool while its child continues."""
        record = self.records[task_id]
        if not record.backgroundable:
            raise ValueError('This workspace cannot outlive its parent run')
        if record.status == 'running':
            record.background = True
            if (release := self._released.get(task_id)) is not None:
                release.set()

    async def cancel(self, task_id: str, *, user: bool = True) -> None:
        """Stop and drain this child and descendants, leaving unrelated siblings running."""
        record = self.records[task_id]
        if user:
            record.user_stopped = True
        worker = self._stop(task_id)
        for child in tuple(self.records.values()):
            if child.parent_id == task_id:
                await self.cancel(child.id, user=user)
        with anyio.move_on_after(10, shield=True) as cleanup:
            if worker is not None:
                await asyncio.gather(worker, return_exceptions=True)
            if record.status == 'running':
                # Its run never started to read steering sent meanwhile.
                self._unsteered.pop(task_id, None)
                self._settle_unstarted(record)
                await self.notify(record)
            await self.save(record)
        if cleanup.cancel_called:
            raise RuntimeError(f'Task {task_id} did not finish cancellation cleanup')

    async def delete(self, conversation_id: str) -> list[str]:
        """Cancel, drain and forget a deleted conversation's tasks, deleting their saved files; returns their IDs.

        Its saved tasks this owner hasn't loaded are deleted too, except one another process is running.
        """
        records = [record for record in self.records.values() if record.conversation_id == conversation_id]
        for record in records:
            if record.status == 'running':
                await self.cancel(record.id, user=False)
        # A worker still settling its record would save it again.
        await asyncio.gather(
            *(worker for record in records if (worker := self._workers.get(record.id)) is not None),
            return_exceptions=True,
        )
        task_ids = {record.id for record in records}
        self._deleted |= task_ids
        for task_id in task_ids:
            del self.records[task_id]
            self._history_on_disk.pop(task_id, None)
            self._dispatch.pop(task_id, None)
        self._queued = {enqueue_id: queued for enqueue_id, queued in self._queued.items() if queued[0] not in task_ids}
        if self.directory is not None:
            for task_id in task_ids:
                # A save already under way, which takes the lock before it yields, finishes first.
                if (lock := self._save_locks.get(task_id)) is not None:
                    async with lock:
                        pass
            async with self._index_lock:
                task_ids |= await self._delete_saved(self.directory, conversation_id, task_ids)
        return sorted(task_ids)

    @staticmethod
    async def _delete_saved(directory: Path, conversation_id: str, task_ids: set[str]) -> set[str]:
        """Delete the saved files of `task_ids` and of `conversation_id`'s saved tasks no live process runs, returning the latter."""
        reader = _IndexedReader(index=await to_thread.run_sync(_read_index, directory))
        saved = await _discover(directory, read=reader)
        live = {task_id for task_id, record in saved.tasks.items() if await _running_elsewhere(record)}
        found = {task_id for task_id, record in saved.tasks.items() if record.conversation_id == conversation_id} - live
        deleted = (task_ids | found) - live
        entries = {task_id: entry for task_id, entry in reader.entries.items() if task_id not in deleted}
        await to_thread.run_sync(_unlink_saved, directory, deleted, entries)
        return found

    def reports(self, *, conversation_id: str, parent_id: str | None = None) -> list[DelegationTask]:
        """Settled background reports ready for delivery to their own parent only, in the order the model called them.

        A report waits while a task the model called before it, in the same response, still runs.
        """
        found = [
            r
            for r in self.records.values()
            if r.conversation_id == conversation_id
            and r.parent_id == parent_id
            and r.background
            and r.status == 'finished'
            and not r.delivered
            and not self._held(r)
        ]
        # Tasks from one step go out in the order the model called them, at the place of the step's first one. A task
        # with no recorded call, such as one loaded from a saved file, is a step of its own.
        dispatch = {r.id: self._dispatch.get(r.id, (r.id, 0, 0)) for r in found}
        first: dict[tuple[str, int], int] = {}
        for index, r in enumerate(found):
            first.setdefault(dispatch[r.id][:2], index)
        return sorted(found, key=lambda r: (first[dispatch[r.id][:2]], dispatch[r.id][2]))

    def _queue_held_report(self, record: DelegationTask) -> None:
        """Queue the report a resumed task is still holding back, out of call order, rather than lose it."""
        receivers = self._receivers.get((record.conversation_id, record.parent_id))
        if receivers is not None and record.background and record.status == 'finished' and not record.delivered:
            self._queue_report(record, receivers[-1])

    def _record_dispatch(self, record: DelegationTask, dispatch: Dispatch | None) -> None:
        """Keep where the model made the call that started this generation of the task, if a delegate tool made it."""
        if dispatch is not None:
            self._dispatch[record.id] = dispatch
        else:
            self._dispatch.pop(record.id, None)

    def _held(self, record: DelegationTask) -> bool:
        """Whether a task the model called before this one, in the same step, is still running.

        Its report waits for theirs, so the reports reach the history in the same order however the tasks' timing
        goes, as a durable replay and the prompt cache need.
        """
        if (dispatch := self._dispatch.get(record.id)) is None:
            return False
        return any(
            other.status == 'running'
            # A task waiting for an answer may wait past the run, so it holds nothing back.
            and other.id not in self._questions
            and (earlier := self._dispatch.get(other.id)) is not None
            and earlier[:2] == dispatch[:2]
            and earlier[2] < dispatch[2]
            for other in self.records.values()
            if other.conversation_id == record.conversation_id and other.parent_id == record.parent_id
        )

    def questions(self, *, conversation_id: str, parent_id: str | None = None) -> list[DelegationTask]:
        """Running children whose question awaits delivery to their own parent, like `reports`."""
        return [
            record
            for task_id, question in self._questions.items()
            if not question.queued
            and (record := self.records[task_id]).conversation_id == conversation_id
            and record.parent_id == parent_id
        ]

    def steer(self, task_id: str, text: str | ModelRequestPart) -> bool:
        """Send a running child a message, which its run reads at its next model request.

        Text is a user message, such as the user's own words from a UI. A part goes as it is, such as the
        delegating agent's message that `message_task` sends for the delegating model.

        Returns `False` when the child is not running, so a caller can offer to resume it instead.
        A message sent before the child's run starts waits for it, and is dropped if the child is stopped
        first; one sent as its final response settles may arrive too late for it to read. Raises `ValueError` for blank text and `KeyError`
        for an unknown task.
        """
        if isinstance(text, str) and not text.strip():
            raise ValueError('Steering text must not be empty')
        if self.records[task_id].status != 'running':
            return False
        part = UserPromptPart(text) if isinstance(text, str) else text
        steering = self._steering.get(task_id)
        if steering is None:
            self._unsteered.setdefault(task_id, []).append(part)
        else:
            steering[-1](part)
        return True

    def history(self, task_id: str) -> list[ModelMessage]:
        """Independent replay history; callers cannot mutate the saved child through it.

        A settled task's history is read from its saved file, since the owner doesn't keep it in memory,
        so async code should call this in a worker thread, as `anyio.to_thread.run_sync(owner.history, task_id)`.
        """
        record = self.records[task_id]
        if (path := self._saved_history(record)) is not None:
            return _ADAPTER.validate_json(path.read_bytes()).messages
        return copy.deepcopy(record.messages)

    def usage(self, task_id: str) -> RunUsage:
        """What the task's runs used, counting tool calls as a run counts them.

        A settled task saved by this version carries it, so reading it takes no history. For one saved by an older
        version, whose history is in its file only, this parses that file, so async code should call it in a worker
        thread, as `anyio.to_thread.run_sync(owner.usage, task_id)`.
        """
        record = self.records[task_id]
        if record.messages:
            return _history_usage(record.messages)
        if record.status == 'finished' and record.usage is not None:
            return copy.deepcopy(record.usage)
        return _history_usage(self.history(task_id))

    def _saved_history(self, record: DelegationTask) -> Path | None:
        """The file holding `record`'s history when the owner doesn't hold it, as after a settled task was saved.

        History a caller has set on the record since replaces the saved one.
        """
        if self.directory is None or record.messages or record.id not in self._history_on_disk:
            return None
        return self.directory / f'{record.id}.json'

    def _unchanged_since_saved(self, record: DelegationTask) -> bool:
        """Whether `record`'s history is in its saved file only and the rest of it is as saved there."""
        saved = None if record.messages else self._history_on_disk.get(record.id)
        return saved is not None and _digest(record) == saved

    async def allow_resume(self, task_id: str) -> None:
        """Explicit user authorization to resume a stopped, resumable child."""
        record = self.records[task_id]
        if (
            not record.resumable
            or record.status == 'running'
            or (task_id in self._workers and not self._workers[task_id].done())
        ):
            raise ValueError('Only a settled, resumable task can be resumed')
        record.user_stopped = False
        await self.save(record)

    def queue_reports(self, *, conversation_id: str, parent_id: str | None) -> None:
        """Queue only settled direct-child reports on an active parent's native queue."""
        receivers = self._receivers.get((conversation_id, parent_id))
        if receivers is None:
            return
        receiver = receivers[-1]
        for record in self.reports(conversation_id=conversation_id, parent_id=parent_id):
            self._queue_report(record, receiver)
        for task_id, question in self._questions.items():
            record = self.records[task_id]
            if question.queued or record.conversation_id != conversation_id or record.parent_id != parent_id:
                continue
            enqueue_id = receiver(_question_part(record, question))
            if enqueue_id is not None:
                question.queued = True
                self._queued_questions[enqueue_id] = task_id

    def _queue_report(
        self, record: DelegationTask, receiver: Callable[[TaskOutputPart | TaskQuestionPart], str | None]
    ) -> None:
        identity = (record.id, record.generation)
        if identity not in self._queued.values() and (enqueue_id := receiver(record.report())) is not None:
            self._queued[enqueue_id] = identity

    @contextmanager
    def receiving(
        self,
        *,
        conversation_id: str,
        parent_id: str | None,
        enqueue: Callable[[TaskOutputPart | TaskQuestionPart], str | None],
        steer: Callable[[ModelRequestPart], str | None] | None = None,
    ) -> Generator[None]:
        """Keep a queue attached only for the lifetime of its owning run.

        `steer` queues a message on a child's own run, for `DelegationTasks.steer`.
        """
        key = (conversation_id, parent_id)
        # What this run queued, which it alone can still deliver.
        queued: set[str] = set()

        def receive(part: TaskOutputPart | TaskQuestionPart) -> str | None:
            enqueue_id = enqueue(part)
            if enqueue_id is not None:
                queued.add(enqueue_id)
            return enqueue_id

        self._receivers.setdefault(key, []).append(receive)
        if steer is not None and parent_id is not None:
            self._steering.setdefault(parent_id, []).append(steer)
            for part in self._unsteered.pop(parent_id, ()):
                steer(part)
        self.queue_reports(conversation_id=conversation_id, parent_id=parent_id)
        try:
            yield
        finally:
            unregister_from_stack(self._receivers, key, receive)
            if steer is not None and parent_id is not None:
                unregister_from_stack(self._steering, parent_id, steer)
            self._queued = {
                enqueue_id: identity for enqueue_id, identity in self._queued.items() if enqueue_id not in queued
            }
            # A question queued on a run that ended before delivering it is queued again on the next one.
            for enqueue_id in queued & self._queued_questions.keys():
                task_id = self._queued_questions.pop(enqueue_id)
                if (question := self._questions.get(task_id)) is not None:
                    question.queued = False
            # Another run of the same parent may still be receiving: it gets what this one could not deliver.
            self.queue_reports(conversation_id=conversation_id, parent_id=parent_id)

    async def held_in_history(self, messages: Sequence[ModelMessage]) -> None:
        """Count the reports and questions `messages` already hold as delivered, so a run doesn't take them again.

        A run that fails before acknowledging a report or question it took into a request leaves it in the request it
        saved, while this owner still holds it undelivered. A run that continues from those messages would otherwise
        get it a second time. A question stays counted as queued, as one a run acknowledged does, until it's answered.

        `DelegationReports` no longer calls this: core skips enqueued content that the history a run starts from
        already holds, and acknowledges it, which settles it as a delivery does.
        """
        for part in [
            part
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, TaskOutputPart | TaskQuestionPart)
        ]:
            if isinstance(part, TaskQuestionPart):
                question = self._questions.get(part.task_id)
                if question is not None and question.question_id == part.question_id:
                    question.queued = True
                continue
            record = self.records.get(part.task_id)
            if record is not None and record.generation == part.generation and not record.delivered:
                record.delivered = True
                await self.save(record)

    async def acknowledge(self, enqueue_id: str) -> None:
        """Persist delivery only after core confirms it entered message history."""
        self._queued_questions.pop(enqueue_id, None)
        identity = self._queued.pop(enqueue_id, None)
        if identity is not None:
            task_id, generation = identity
            record = self.records[task_id]
            if record.generation == generation:
                record.delivered = True
                await self.save(record)

    async def wait_children(self, task_id: str | None) -> None:
        """Wait for direct children to settle, or until one asks a question.

        `None` waits for the children of the top-level run. A child waiting for an answer would otherwise
        wait for its parent forever, so its question ends the wait and the parent gets a turn to answer it.
        """
        while True:
            running = [r.id for r in self.records.values() if r.parent_id == task_id and r.status == 'running']
            if not running or any(child in self._questions for child in running):
                return
            # Cancelling this wait leaves the children running.
            await self._woken.wait()

    def _settle_unstarted(self, record: DelegationTask) -> None:
        """Settle a task that was stopped before it got a worker, and wake whoever waits for it."""
        record.status, record.outcome = 'finished', 'cancelled'
        record.output, record.finished_at = UNSTARTED_OUTPUT, time.time()
        self._withhold_cancelled_report(record)
        # It may have held back the reports of the tasks the model called after it.
        self.queue_reports(conversation_id=record.conversation_id, parent_id=record.parent_id)
        self._wake()

    def _wake(self) -> None:
        """Wake `wait_children`: a child asked a question, its worker finished, or it settled without one."""
        self._woken.set()
        self._woken = anyio.Event()

    def running_count(self, conversation_id: str) -> int:
        """How many children of a conversation are running, or being started by `starting`."""
        running = sum(r.conversation_id == conversation_id and r.status == 'running' for r in self.records.values())
        return running + self._starting.get(conversation_id, 0)

    @contextmanager
    def starting(self, conversation_id: str) -> Generator[None]:
        """Count a child that is about to be delegated as running, so a concurrent delegation can't overrun a limit."""
        self._starting[conversation_id] = self._starting.get(conversation_id, 0) + 1
        try:
            yield
        finally:
            self._starting[conversation_id] -= 1

    @contextmanager
    def publishing(self, *, conversation_id: str, parent_id: str | None, emit: Emitter) -> Generator[None]:
        """Send the task events of a run's children into that run's event stream, while it lasts."""
        key = (conversation_id, parent_id)
        # Several runs, or capabilities of one run, can publish for the same parent; the latest gets the events.
        self._emitters.setdefault(key, []).append(emit)
        try:
            yield
        finally:
            unregister_from_stack(self._emitters, key, emit)

    def delegation_of(self, run_id: str | None) -> DelegationTask | None:
        """The child that the run `run_id` runs, or `None` for a run that isn't one of this owner's delegations.

        A run that a child's tool starts sees the child's ID too, but runs under an ID of its own.
        """
        child = _CHILD.get()
        if child is None:
            return None
        record = self.records[child]
        return record if record.run_id == run_id else None

    async def publish(
        self, record: DelegationTask, event: CapabilityEventT, *, observe: bool = True
    ) -> CapabilityEventT:
        """Emit a task event into its parent's run, when that run is publishing, then send it to the observer.

        Returns the event once the parent run's listeners have seen it, so a caller can read their decisions.
        """
        emitters = self._emitters.get((record.conversation_id, record.parent_id))
        if emitters is not None:
            await emitters[-1](event)
        if observe:
            await self.notify(record, event)
        return event

    def pending_question(self, task_id: str) -> tuple[str, str] | None:
        """The `(question_id, question)` a running child is waiting on an answer to, if any."""
        question = self._questions.get(task_id)
        return None if question is None else (question.question_id, question.text)

    async def ask(self, task_id: str, *, question_id: str, question: str) -> str:
        """Put a child's question to its parent, and wait for `answer`.

        The question is queued on the parent's run like a report. `request_stop` answers it with
        `CANCELLED_ANSWER`.
        """
        if task_id in self._stops:
            # Asked to stop while it was putting the question, so it gets no turn to wait for an answer.
            return CANCELLED_ANSWER
        record = self.records[task_id]
        pending = self._questions[task_id] = _Question(
            question_id=question_id, text=question, answer=asyncio.get_running_loop().create_future()
        )
        self._wake()
        pending.tracker = self._park(record)
        self.queue_reports(conversation_id=record.conversation_id, parent_id=record.parent_id)
        # Saved, so a process exit while it waits leaves the question in the interrupted task's output.
        record.pending_question = question
        await self.save(record)
        try:
            try:
                # The observer learns the task waits, so an application can start its idle parent's next run.
                await self.notify(record)
            except Exception:
                logging.getLogger(__name__).exception('Task question observer failed for %s', record.id)
            return await pending.answer
        finally:
            record.pending_question = None
            if self._questions.get(task_id) is pending:
                del self._questions[task_id]

    def answer(
        self,
        task_id: str,
        *,
        question_id: str,
        answer: str,
        in_flight: InFlightRegistry | None = None,
    ) -> bool:
        """Answer the question a child is waiting on. `False` if it is not waiting on `question_id`.

        `in_flight`, the answering run's registry, tracks the child from then on, as `delegate` does.
        """
        return self._answer(
            task_id, question_id=question_id, answer=answer, in_flight=in_flight, parent_id=_CHILD.get()
        )

    def _answer(
        self, task_id: str, *, question_id: str, answer: str, in_flight: InFlightRegistry | None, parent_id: str | None
    ) -> bool:
        """`answer`, from the task the answering run is: `parent_id`, or `None` for a top-level run."""
        question = self._questions.get(task_id)
        if question is None or question.question_id != question_id or question.answer.done():
            return False
        self._resolve(task_id, question, answer, self._tracker(in_flight, parent_id))
        return True

    def _resolve(self, task_id: str, question: _Question, answer: str, tracker: _Tracker | None = None) -> None:
        """Answer `question`, tracking the child with `tracker`, or as before it asked, first.

        First, so the answering run can't end without waiting for it.
        """
        self._resume_tracking(self.records[task_id], tracker or question.tracker)
        question.answer.set_result(answer)

    def request_stop(self, task_id: str) -> None:
        """Ask a running child to stop before its next model request, and to stop waiting for an answer."""
        self._stops.add(task_id)
        question = self._questions.get(task_id)
        if question is not None and not question.answer.done():
            self._resolve(task_id, question, CANCELLED_ANSWER)

    def cancelling(self, task_id: str, *, by: str | None) -> bool:
        """Note that `by` (a task's id, or `None` for the run) cancelled this child with `cancel_task`.

        When `by` is the child's parent, a `cancelled` outcome isn't reported back to it: it already knows, and
        a report queued as its run ends would turn its output into another turn. A report of any other outcome,
        such as a child that finished before it stopped, is still delivered. Set in memory only, so it can't hold
        up the stop: returns whether it changed, for the caller to save the task once the stop is sent, so an owner
        that settles it after a process exit withholds the report too.
        """
        record = self.records[task_id]
        if by != record.parent_id or record.cancelled_by_parent:
            return False
        record.cancelled_by_parent = True
        return True

    def _withhold_cancelled_report(self, record: DelegationTask) -> None:
        if record.outcome == 'cancelled' and record.cancelled_by_parent:
            record.delivered = True

    def stop_requested(self, task_id: str) -> bool:
        """Whether `request_stop` asked this child to stop."""
        return task_id in self._stops


@contextmanager
def isolated(owner: DelegationTasks | None) -> Generator[None]:
    """Bind `owner`, or no owner, for a run that isn't a delegation of the bound owner, with no current child."""
    current, child = _CURRENT.set(owner), _CHILD.set(None)
    try:
        yield
    finally:
        _CHILD.reset(child)
        _CURRENT.reset(current)


def dispatch_of(ctx: RunContext[Any]) -> Dispatch:
    """Where the model made the delegating call, so the task's report keeps its place among its step's."""
    return ctx.run_id or '', ctx.run_step, position_in_response(ctx, ctx.tool_call_id)


def run_owned(owner: DelegationTasks) -> bool:
    """Whether `owner` was opened by a run for itself, rather than bound by the application."""
    return owner._for_run  # pyright: ignore[reportPrivateUsage]


def task_handle(ctx: RunContext[Any]) -> DelegationReports | None:
    """The `DelegationReports` naming the task a run is, which the delegate tool passes the run it starts.

    It carries the task's owner, ID and conversation, so the run's own `SubAgents` and delegate tools read them from
    the run itself. `None` for a run that isn't a task, such as a top-level run.
    """
    found: list[DelegationReports] = []

    def visit(capability: AbstractCapability[Any]) -> None:
        if isinstance(capability, DelegationReports) and capability.task_id is not None:
            found.append(capability)

    # A context built without a run, such as a test's, has no root capability, so it names no task.
    roots: list[AbstractCapability[Any]] = [] if ctx.root_capability is None else [ctx.root_capability]
    for root in roots:
        root.apply(visit)
    return found[0] if found else None


def tasks_of_run(
    ctx: RunContext[Any], opened: Callable[[], DelegationTasks | None] | None
) -> tuple[DelegationTasks | None, str | None]:
    """The owner a run's delegations go to, and the task the run is in it, `None` for a run that isn't a task.

    A task's run reads both from its `task_handle`. `opened` reads the owner a run of a task-control `SubAgents` opened
    for itself from the run's state. Any other run uses the owner bound to its execution context, if any.
    """
    if (task := task_handle(ctx)) is not None:
        return task.owner, task.task_id
    # Only a task-control `SubAgents` passes `opened`, and its tools run in the run's own code, never inside a durable
    # unit, whose context refuses to read the run's state. A context built without a run, such as an application's
    # own, has no run state, so no owner the run opened.
    if opened is not None:
        has_state = ctx._run_state is not None  # pyright: ignore[reportPrivateUsage]
        if has_state and (owner := opened()) is not None:
            return owner, None
    return _CURRENT.get(), _CHILD.get()


class DelegationReports(AbstractCapability[object]):
    """Use core's queued-message seam for automated reports."""

    _unconfirmed: ClassVar[CapabilityState[list[str]]] = CapabilityState(list[str])
    """Reports and questions delivered into a request the model hasn't answered yet, by enqueue ID.

    See `answers_request`.
    """

    def __init__(
        self,
        owner: DelegationTasks,
        *,
        conversation_id: str,
        task_id: str | None = None,
        priority: Literal['asap', 'when_idle'] = 'when_idle',
    ) -> None:
        self.priority: Literal['asap', 'when_idle'] = priority
        self.owner = owner
        self.conversation_id = conversation_id
        self.task_id = task_id
        self.id = 'delegation_reports'

    async def wrap_run(self, ctx: RunContext[object], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        with self.owner.receiving(
            conversation_id=self.conversation_id,
            parent_id=self.task_id,
            enqueue=lambda part: enqueue_while_open(ctx, part, priority=self.priority),
            # Like a report, steering a run that has read its last queued messages is dropped.
            steer=lambda part: enqueue_while_open(ctx, part, priority='asap'),
        ):
            result = await handler()
            # A run that didn't fail returns the history holding what it delivered, also into a request no model
            # answered, such as one recorded at a pause.
            await self._acknowledge(ctx)
            return result

    async def after_node_run(
        self, ctx: RunContext[object], *, node: AgentNode[object], result: NodeResult[object]
    ) -> NodeResult[object]:
        """Acknowledge reports and questions once the model answers the request that carried them."""
        if answers_request(node):
            await self._acknowledge(ctx)
        return result

    @on_event(EnqueuedMessagesEvent)
    async def delivered(self, ctx: RunContext[object], event: EnqueuedMessagesEvent) -> None:
        if event.already_in_history:
            await self.owner.acknowledge(event.enqueue_id)
        else:
            self._unconfirmed(ctx).append(event.enqueue_id)

    async def _acknowledge(self, ctx: RunContext[object]) -> None:
        """Acknowledge the reports and questions delivered into a request the model hasn't answered yet."""
        unconfirmed = self._unconfirmed(ctx)
        confirmed = list(unconfirmed)
        unconfirmed.clear()
        for enqueue_id in confirmed:
            await self.owner.acknowledge(enqueue_id)

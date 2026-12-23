"""Where the `compaction` plugin's `reset` strategy keeps the work log of each conversation a live session runs."""

import hashlib
import shutil
from collections.abc import Callable, Container, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import anyio.to_thread
from pydantic import TypeAdapter

from pydantic_ai import ModelMessage
from pydantic_ai_harness.work_log import (
    FileWorkLogStore,
    InMemoryWorkLogStore,
    WorkLogEntry,
    WorkLogRecord,
    WorkLogStore,
)

WORK_LOGS = 'work-logs'
"""The `reset` strategy's work logs' folder, beside the settings database and `sessions.db`: one file per conversation."""

_RECORD = TypeAdapter(WorkLogRecord)
"""Reads an entry back as a record, without the `seq` its new log assigns again."""


def tasks_folder(folder: Path, conversation_id: str) -> Path:
    """The folder of the work logs of the tasks a conversation started, beside its own log in `folder`."""
    return folder / hashlib.sha256(conversation_id.encode()).hexdigest()


async def delete_work_logs(folder: Path, conversation_id: str) -> None:
    """Delete a conversation's work log in `folder`, and its tasks': a log holds the full results of its tool calls."""
    log = Path(FileWorkLogStore(folder).locate(conversation_id))
    tasks = tasks_folder(folder, conversation_id)

    def delete() -> None:
        log.unlink(missing_ok=True)
        if tasks.is_dir():
            shutil.rmtree(tasks)

    await anyio.to_thread.run_sync(delete)


@dataclass
class SessionWorkLogStore:
    """The work logs of a live session: each conversation's in `files`, and a delegated task's with its conversation.

    A task runs under its own conversation ID, which no `ConversationDeleted` names, and Pax can resume it from its
    saved history after a restart, so its log is kept in the store `task_files` gives for the conversation that
    started it, which goes when that conversation is deleted. A fork's log starts as a copy of the log it was forked
    from.
    """

    files: WorkLogStore
    """Conversations' logs: a `FileWorkLogStore` beside the settings database, or in memory on a host that saves none."""

    task_files: Callable[[str], WorkLogStore]
    """The store for the logs of the tasks a conversation started, given that conversation's ID."""

    shown: Callable[[], str]
    """The ID of the conversation the session shows."""

    tasks: Callable[[], Container[str]]
    """The IDs of the delegated tasks the session lists, those of the conversation it shows."""

    _starters: dict[str, str | None] = field(default_factory=dict[str, str | None], init=False, repr=False)
    """The conversation that started each task whose log was seen, `None` for a log that is no task's: decided once,
    since a task stays its conversation's after the session shows another."""
    _task_stores: dict[str, WorkLogStore] = field(default_factory=dict[str, WorkLogStore], init=False, repr=False)
    _checked: set[str] = field(default_factory=set[str], init=False, repr=False)
    """Conversations whose log `inherit` has already started, or found needs no start."""
    _deleted: set[str] = field(default_factory=set[str], init=False, repr=False)
    """Deleted conversations with tasks this session saw, whose logs from then on stay in memory."""

    def _store(self, log_id: str) -> WorkLogStore:
        if log_id not in self._starters:
            self._starters[log_id] = self.shown() if log_id in self.tasks() else None
        if (starter := self._starters[log_id]) is None:
            return self.files
        if (store := self._task_stores.get(starter)) is None:
            store = self._task_stores[starter] = (
                InMemoryWorkLogStore() if starter in self._deleted else self.task_files(starter)
            )
        return store

    async def append(self, log_id: str, record: WorkLogRecord) -> int:
        return await self._store(log_id).append(log_id, record)

    async def read(self, log_id: str, start: int = 1, stop: int | None = None) -> list[WorkLogEntry]:
        return await self._store(log_id).read(log_id, start, stop)

    def locate(self, log_id: str) -> str | None:
        return self._store(log_id).locate(log_id)

    async def inherit(self, conversation_id: str, messages: Sequence[ModelMessage]) -> None:
        """Start a fork's empty log with the entries its source logged up to the fork.

        A fork keeps its source's messages, the reset notices that point the model at the log among them, under a
        new conversation ID, so the newest message another conversation wrote names the source. The fork ends with
        the last of the source's entries whose run is still in its history. Earlier entries are copied whether or not
        their run is: a reset keeps the user's later prompts in one message stamped with the newest of their runs.
        Runs the source made after the fork are not the fork's, so their entries are left out.
        """
        if conversation_id in self._checked:
            return
        self._checked.add(conversation_id)
        sources = [message.conversation_id for message in messages if message.conversation_id != conversation_id]
        source = next((source for source in reversed(sources) if source is not None), None)
        if source is None or await self.read(conversation_id, stop=2):
            return
        runs = {message.run_id for message in messages}
        entries = await self.read(source)
        end = max((entry['seq'] for entry in entries if entry['run_id'] in runs), default=0)
        for entry in entries:
            if entry['seq'] <= end:
                await self.append(conversation_id, _RECORD.validate_python(entry))

    def task_started(self, task_id: str) -> None:
        """Keep `task_id`'s log with the conversation shown as the task starts, before the session can show another."""
        self._starters[task_id] = self.shown()

    def discard(self, conversation_id: str, *, deleted: bool) -> None:
        """Forget what this session keeps of a conversation's log and its tasks' logs.

        A task of a `deleted` conversation can still be running, left behind by `/new`, so it stays the conversation's.
        What it logs from here on stays in memory, since nothing would delete a file it wrote.
        """
        self._starters.pop(conversation_id, None)
        self._checked.discard(conversation_id)
        self._task_stores.pop(conversation_id, None)
        if deleted and conversation_id in self._starters.values():
            self._deleted.add(conversation_id)
        else:
            self._deleted.discard(conversation_id)

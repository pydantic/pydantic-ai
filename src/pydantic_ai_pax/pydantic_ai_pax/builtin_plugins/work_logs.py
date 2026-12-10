"""Where the `compaction` plugin's `reset` strategy keeps the work log of each conversation a live session runs."""

from collections.abc import Callable, Container, Sequence
from dataclasses import dataclass, field

from pydantic import TypeAdapter

from pydantic_ai import ModelMessage
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLogEntry, WorkLogRecord, WorkLogStore

_RECORD = TypeAdapter(WorkLogRecord)
"""Reads an entry back as a record, without the `seq` its new log assigns again."""


@dataclass
class SessionWorkLogStore:
    """The work logs of a live session: each conversation's in `files`, and a delegated task's in memory.

    A task runs under its own conversation ID, which no `ConversationDeleted` names, so a file of its own would
    outlive the conversation that started it; its log lasts until Pax exits. A fork's log starts as a copy of the
    log it was forked from.
    """

    files: WorkLogStore
    """Conversations' logs: a `FileWorkLogStore` beside the settings database, or in memory without one."""

    tasks: Callable[[], Container[str]]
    """The IDs of the delegated tasks the session lists, those of the conversation it shows."""

    _task_logs: InMemoryWorkLogStore = field(default_factory=InMemoryWorkLogStore, init=False, repr=False)
    _is_task: dict[str, bool] = field(default_factory=dict[str, bool], init=False, repr=False)
    """Whether each log seen is a task's, decided once: a task stays one after the session shows another conversation."""
    _checked: set[str] = field(default_factory=set[str], init=False, repr=False)
    """Conversations whose log `inherit` has already started, or found needs no start."""

    def _store(self, log_id: str) -> WorkLogStore:
        if (is_task := self._is_task.get(log_id)) is None:
            is_task = self._is_task[log_id] = log_id in self.tasks()
        return self._task_logs if is_task else self.files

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
        entries = await self.files.read(source) or await self._task_logs.read(source)
        end = max((entry['seq'] for entry in entries if entry['run_id'] in runs), default=0)
        for entry in entries:
            if entry['seq'] <= end:
                await self.append(conversation_id, _RECORD.validate_python(entry))

    def task_started(self, task_id: str) -> None:
        """Keep `task_id`'s log in memory, decided as the task starts, before the session can show another conversation."""
        self._is_task[task_id] = True

    def discard(self, log_id: str) -> None:
        """Forget what this session keeps of `log_id`'s log, such as when its conversation was deleted."""
        self._task_logs.discard(log_id)
        self._is_task.pop(log_id, None)
        self._checked.discard(log_id)

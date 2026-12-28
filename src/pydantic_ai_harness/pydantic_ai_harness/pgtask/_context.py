from __future__ import annotations

import asyncio
import importlib
import re
import weakref
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from pgtask import JSONValue, Task, get_current_task

from .._durable import scoped_step_name

ENGINE_NAME = 'pgtask'

# pgtask suspends a sleeping task by raising this from `Task.sleep_for`, but neither exports it nor declares it in its
# type stub, so it's looked up in the native module that defines it.
try:
    TaskSuspended: type[Exception] = vars(importlib.import_module('pgtask._native'))['TaskSuspended']
# Only reached on a pgtask version whose internals moved, which the supported range doesn't include.
except (ImportError, KeyError) as _error:  # pragma: no cover
    raise ImportError(
        "`PGTaskDurability` needs pgtask's internal `pgtask._native.TaskSuspended` error, which the installed pgtask "
        'does not define. Install a pgtask version supported by `pydantic-ai-harness[pgtask]`.'
    ) from _error

StepT = TypeVar('StepT')


class RecordingFailed:
    """Stands in for a replay patch answer whose recording failed in this attempt."""


PatchAnswers = dict[str, 'asyncio.Task[bool] | bool | RecordingFailed']
"""Each replay patch's answer in an attempt, per patch ID, shared by the agent runs in it.

While it's being recorded, the recording task stands in for it, so a run that asks meanwhile waits for it rather than
recording a second marker. Once done it's replaced by its answer, or by a `RecordingFailed`.
"""

_UNSUPPORTED_STEP_NAME_CHAR = re.compile(r'[^A-Za-z0-9._:-]')


@dataclass
class TaskSteps:
    """Runs steps for one attempt of a pgtask task, numbering repeated step names in encounter order.

    pgtask takes an explicit `occurrence` for a step name that recurs instead of counting encounters
    itself. Numbering them here maps each step of a replayed attempt to the same checkpoint, as long
    as the steps are reached in the same order.
    """

    task: Task
    occurrences: Counter[str]
    run_counts: Counter[str]
    patch_answers: PatchAnswers

    async def step(self, name: str, operation: Callable[[], Awaitable[StepT]], *, scoped: bool = True) -> StepT:
        # Step names are built from the agent, toolset, and tool names, which can hold characters
        # pgtask rejects (the agent's own toolset has the id `<agent>`).
        name, occurrence = self._occurrence(name, scoped)
        return await self.task.step(name, operation, occurrence=occurrence)

    async def sleep_for(self, name: str, seconds: float) -> None:
        """Sleep durably, suspending the task until the wait is over, numbered like a step."""
        name, occurrence = self._occurrence(name)
        await self.task.sleep_for(name, seconds, occurrence=occurrence)

    async def wait_for_signal(self, name: str, signal_name: str, timeout: float | None) -> JSONValue:
        """Wait durably for a signal, suspending the task until it arrives, numbered like a step.

        Returns `None` when `timeout` seconds pass first.
        """
        name, occurrence = self._occurrence(name)
        return await self.task.wait_for_signal(name, signal_name, occurrence=occurrence, timeout=timeout)

    def next_run_id(self, agent_name: str) -> str:
        """A `run_id` for the next run of `agent_name` in this task, numbered in encounter order like a step."""
        index = self.run_counts[agent_name]
        self.run_counts[agent_name] += 1
        return f'{self.task.id}:{agent_name}:{index}'

    def _occurrence(self, name: str, scoped: bool = True) -> tuple[str, int]:
        name = _UNSUPPORTED_STEP_NAME_CHAR.sub('_', scoped_step_name(name) if scoped else name)
        occurrence = self.occurrences[name]
        self.occurrences[name] += 1
        return name, occurrence


# The counters are shared by every step of an attempt, wherever it runs, so they are keyed by the task
# object rather than held in a `ContextVar`: one set in a spawned subtask would not be seen by its
# siblings. pgtask makes one `Task` per attempt, so a retry starts from zero. A `Task` holds dicts and
# so is unhashable, which rules out a `WeakKeyDictionary`; the entry is dropped when the task is.
_occurrences: dict[int, Counter[str]] = {}
_run_counts: dict[int, Counter[str]] = {}
_patch_answers: dict[int, PatchAnswers] = {}


def current_task_steps() -> TaskSteps | None:
    """Return the steps of the pgtask task running in this call chain, or `None` outside a handler."""
    task = get_current_task()
    if task is None:
        return None
    key = id(task)
    occurrences = _occurrences.get(key)
    if occurrences is None:
        occurrences = _occurrences[key] = Counter[str]()
        _run_counts[key] = Counter[str]()
        _patch_answers[key] = {}
        weakref.finalize(task, _occurrences.pop, key, None)
        weakref.finalize(task, _run_counts.pop, key, None)
        weakref.finalize(task, _patch_answers.pop, key, None)
    return TaskSteps(task, occurrences, _run_counts[key], _patch_answers[key])

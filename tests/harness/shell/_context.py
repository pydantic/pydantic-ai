"""A run context for calling a shell toolset's tools directly."""

from __future__ import annotations

import contextlib
import os
import signal
from pathlib import Path

from pydantic_ai import RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import LocalWorkspaceBackend, Workspace
from tests._timeouts import READINESS_WAIT_TIMEOUT


def run_context(working_dir: Path) -> RunContext[None]:
    return RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        run_step=0,
        workspace=Workspace(LocalWorkspaceBackend(working_dir)),
    )


def set_deadline(seconds: int) -> str:
    return f'end=$(($(date +%s)+{seconds}))'


SET_DEADLINE = set_deadline(READINESS_WAIT_TIMEOUT)
"""Shell that sets `$end`, the time a held job gives up: a test waits that long for what it causes, so only a hang reaches it."""

PAST_DEADLINE = '[ $(date +%s) -ge $end ]'


def bounded_until(condition: str, *, sleep: str = '0.01', seconds: int = READINESS_WAIT_TIMEOUT) -> str:
    """Shell that waits until `condition` holds, or the deadline, `seconds` from the start, has passed.

    A job runs under `setsid`, so one that outlives a killed pytest waits on a file in a removed test directory
    unless its wait ends on its own.
    """
    return f'{set_deadline(seconds)}; until {condition} || {PAST_DEADLINE}; do sleep {sleep}; done'


def kill_jobs(working_dir: Path) -> None:
    """Signal the process group of every job a test started under `working_dir`.

    A handle holds `<pid> <process group or ->`, as the launcher records it.
    """
    for handle in working_dir.glob('.pydantic-ai-harness/shell/*/handle'):
        with contextlib.suppress(OSError):
            fields = handle.read_text().split()
            if len(fields) > 1 and fields[1].isdigit():
                os.killpg(int(fields[1]), signal.SIGKILL)

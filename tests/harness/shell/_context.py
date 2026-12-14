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


HELD_DEADLINE = 120
"""Seconds a held job waits for its file before it ends on its own. A test sets the file within a few seconds."""


def bounded_until(condition: str, *, sleep: str = '0.01') -> str:
    """Shell that waits until `condition` holds, or `HELD_DEADLINE` seconds have passed.

    A job runs under `setsid`, so one that outlives a killed pytest waits on a file in a removed test directory
    unless its wait ends on its own.
    """
    return (
        f'end=$(($(date +%s)+{HELD_DEADLINE})); until {condition} || [ $(date +%s) -ge $end ]; do sleep {sleep}; done'
    )


def kill_jobs(working_dir: Path) -> None:
    """Signal the process group of every job a test started under `working_dir`.

    A handle holds `<pid> <process group or ->`, as the launcher records it.
    """
    for handle in working_dir.glob('.pydantic-ai-harness/shell/*/handle'):
        with contextlib.suppress(OSError):
            fields = handle.read_text().split()
            if len(fields) > 1 and fields[1].isdigit():
                os.killpg(int(fields[1]), signal.SIGKILL)

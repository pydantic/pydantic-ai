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


def kill_jobs(working_dir: Path) -> None:
    """Signal the process group of every job a test started under `working_dir`.

    A job runs under `setsid`, so a pytest that dies first leaves it behind; a command that waits on a file in the
    test's temporary directory then never sees it. The first field of a job's `handle` is its group.
    """
    for handle in working_dir.glob('.pydantic-ai-harness/shell/*/handle'):
        with contextlib.suppress(OSError, ValueError, IndexError):
            os.killpg(int(handle.read_text().split()[0]), signal.SIGKILL)

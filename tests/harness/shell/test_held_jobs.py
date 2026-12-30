"""The helpers that keep a shell test's job from outliving a killed pytest."""

from __future__ import annotations

import os
from pathlib import Path

import anyio
import pytest

from tests._timeouts import READINESS_WAIT_TIMEOUT

from ._context import bounded_until, kill_jobs
from .test_persistent import shell

pytestmark = pytest.mark.skipif(os.name == 'nt', reason='POSIX shell commands and process groups')


async def test_a_wait_past_its_deadline_ends_without_its_condition() -> None:
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        result = await anyio.run_process(['sh', '-c', bounded_until('[ -e never ]', seconds=0)])
    assert result.returncode == 0


def _group_alive(group: int) -> str:
    """Shell that succeeds while a process of `group` runs; a zombie awaiting its parent no longer does."""
    return f"ps -e -o pgid= -o stat= | awk -v g={group} '$1 == g && $2 !~ /^Z/ {{ found = 1 }} END {{ exit !found }}'"


async def test_kill_jobs_ends_the_group_a_job_recorded(tmp_path: Path) -> None:
    output = await shell(tmp_path, {'command': 'sleep 600', 'mode': 'background'})
    group = int(output.split('kill -- -')[1].split('`')[0])
    kill_jobs(tmp_path)
    # The shell waits for every member of the group to go, so the test holds no polling loop of its own.
    await anyio.run_process(['sh', '-c', bounded_until(f'! {_group_alive(group)}')])
    assert (await anyio.run_process(['sh', '-c', _group_alive(group)], check=False)).returncode == 1

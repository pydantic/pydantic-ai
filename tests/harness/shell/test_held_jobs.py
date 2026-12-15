"""The helpers that keep a shell test's job from outliving a killed pytest."""

from __future__ import annotations

from pathlib import Path

import anyio
import pytest

from tests._timeouts import READINESS_WAIT_TIMEOUT

from ._context import bounded_until, kill_jobs
from .test_persistent import shell


async def test_a_wait_past_its_deadline_ends_without_its_condition() -> None:
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        result = await anyio.run_process(['sh', '-c', bounded_until('[ -e never ]', seconds=0)])
    assert result.returncode == 0


@pytest.mark.skipif(not Path('/proc/self/stat').exists(), reason='reads the process group of a job from /proc')
async def test_kill_jobs_ends_the_group_a_job_recorded(tmp_path: Path) -> None:
    output = await shell(tmp_path, {'command': 'sleep 600', 'mode': 'background'})
    group = int(output.split('kill -- -')[1].split('`')[0])
    kill_jobs(tmp_path)
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        # real-wait: every member of the group leaves `/proc`, or turns zombie until its parent reaps it, once the signal lands
        while _running(group):
            await anyio.sleep(0.01)


def _running(group: int) -> bool:
    """Whether any process of `group` is alive: a zombie awaiting its parent no longer runs."""
    for stat in Path('/proc').glob('[0-9]*/stat'):
        try:
            # `comm` sits in parentheses and may hold spaces: the fields after the last `)` are state, parent, group.
            state, _, process_group = stat.read_text(encoding='utf-8').rsplit(')', 1)[1].split()[:3]
        except OSError:
            continue
        if int(process_group) == group and state != 'Z':
            return True
    return False

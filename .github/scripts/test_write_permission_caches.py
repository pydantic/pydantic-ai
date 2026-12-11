"""A job with a write or `id-token` permission, or with no `permissions:` block at the job or workflow level, restores
no cache.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from workflow_caches import GITHUB, Job, Step, Workflow, load, possible_caches as _caches

# `actions/stale` keeps its progress between runs in a cache, and no input turns that off.
EXEMPT = {('stale.yml', 'stale')}


def _has_write(permissions: dict[str, str] | str | None) -> bool:
    if isinstance(permissions, dict):
        return 'write' in permissions.values()
    # Without `permissions`, the repository's default applies.
    return permissions != 'read-all'


def _jobs_with_write_permissions() -> Iterator[tuple[tuple[str, str], Job]]:
    for path in sorted((GITHUB / 'workflows').glob('*.yml')):
        workflow = Workflow.model_validate(load(path))
        for name, job in workflow.jobs.items():
            if _has_write(workflow.permissions if job.permissions is None else job.permissions):
                yield (path.name, name), job


def test_jobs_with_write_permissions_build_from_clean_caches():
    caches = {
        job_id: list(_caches(job.steps)) for job_id, job in _jobs_with_write_permissions() if job_id not in EXEMPT
    }
    assert {job_id: found for job_id, found in caches.items() if found} == {}


def test_jobs_with_write_permissions_call_only_local_workflows():
    calls = {job_id: job.uses for job_id, job in _jobs_with_write_permissions() if job.uses}
    assert {job_id: uses for job_id, uses in calls.items() if not uses.startswith('./.github/workflows/')} == {}


def test_jobs_with_write_permissions_are_found():
    jobs = {job_id for job_id, _ in _jobs_with_write_permissions()}
    assert {
        ('at-claude.yml', 'at-claude'),  # `id-token`, issues and pull requests
        ('benchmark.yml', 'benchmarks'),  # `id-token: write`
        ('pr-guard.yml', 'guard'),  # issues and pull requests
        ('pydantic-ai-weekly-ce-audit.lock.yml', 'safe_outputs'),
    } <= jobs
    assert EXEMPT <= jobs


@pytest.mark.parametrize(
    ('permissions', 'has_write'),
    [
        pytest.param({'contents': 'write'}, True, id='contents'),
        pytest.param({'contents': 'read', 'id-token': 'write'}, True, id='id-token'),
        pytest.param('write-all', True, id='write-all'),
        pytest.param(None, True, id='repository default'),
        pytest.param({'contents': 'read'}, False, id='read'),
        pytest.param('read-all', False, id='read-all'),
        pytest.param({}, False, id='none'),
    ],
)
def test_has_write(permissions: dict[str, str] | str | None, has_write: bool):
    assert _has_write(permissions) is has_write


@pytest.mark.parametrize(
    'step',
    [
        pytest.param(Step(uses='astral-sh/setup-uv@sha'), id='uv default'),
        pytest.param(
            Step.model_validate({'uses': 'astral-sh/setup-uv@sha', 'with': {'enable-cache': 'auto'}}), id='uv auto'
        ),
        pytest.param(
            Step.model_validate({'uses': 'astral-sh/setup-uv@sha', 'with': {'enable-cache': '${{ inputs.cache }}'}}),
            id='expression',
        ),
        pytest.param(Step.model_validate({'uses': 'actions/setup-node@sha', 'with': {'cache': 'npm'}}), id='npm'),
        pytest.param(Step(uses='actions/setup-node@sha'), id='npm default'),
        pytest.param(Step.model_validate({'uses': 'actions/setup-python@sha', 'with': {'cache': 'pip'}}), id='pip'),
        pytest.param(Step(uses='actions/cache@sha'), id='cache'),
        pytest.param(Step(uses='actions/cache/restore@sha'), id='cache restore'),
        pytest.param(Step(uses='CodSpeedHQ/action@sha'), id='instruments default'),
        pytest.param(Step(uses='./.github/actions/build-pax-web-ui'), id='local action default'),
        pytest.param(Step(uses='./.github/actions/setup-douwebot-tools'), id='local action with a cache step'),
        pytest.param(
            Step.model_validate({'uses': './.github/actions/setup-uv', 'with': {'enable-cache': 'false'}}),
            id='local action with its cache off',
        ),
    ],
)
def test_a_step_that_may_restore_a_cache_is_reported(step: Step):
    assert list(_caches([step]))

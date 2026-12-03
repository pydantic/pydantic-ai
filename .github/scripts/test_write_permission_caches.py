"""A job with a write or `id-token` permission, or with no `permissions:` block at the job or workflow level, restores
no cache.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, Field

GITHUB = Path(__file__).parents[1]

# Actions a job with write permissions may use, with the inputs that turn their caches off. Add an action only after
# reading whether it restores a cache.
CACHE_INPUTS: dict[str, dict[str, str]] = {
    'CodSpeedHQ/action': {'cache-instruments': 'false'},
    'actions/checkout': {},
    'actions/create-github-app-token': {},
    'actions/download-artifact': {},
    'actions/github-script': {},
    'actions/setup-node': {'cache': '', 'package-manager-cache': 'false'},
    'actions/setup-python': {'cache': ''},
    'actions/upload-artifact': {},
    'anthropics/claude-code-action': {},
    'astral-sh/setup-uv': {'enable-cache': 'false'},
    'github/gh-aw-actions/setup': {},
    'github/gh-aw-actions/setup-cli': {},
    'lycheeverse/lychee-action': {},
    'peter-evans/create-issue-from-file': {},
    'pypa/gh-action-pypi-publish': {},
    'slackapi/slack-github-action': {},
}

# `actions/stale` keeps its progress between runs in a cache, and no input turns that off.
EXEMPT = {('stale.yml', 'stale')}


class Step(BaseModel):
    uses: str = ''
    options: dict[str, str] = Field(default_factory=dict[str, str], alias='with')

    @property
    def action(self) -> str:
        return self.uses.partition('@')[0]


class Job(BaseModel):
    uses: str = ''
    permissions: dict[str, str] | str | None = None
    steps: list[Step] = []


class Workflow(BaseModel):
    permissions: dict[str, str] | str | None = None
    jobs: dict[str, Job]


class CompositeRuns(BaseModel):
    steps: list[Step]


class CompositeAction(BaseModel):
    runs: CompositeRuns


def _load(path: Path) -> object:
    return yaml.load(path.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)


def _has_write(permissions: dict[str, str] | str | None) -> bool:
    if isinstance(permissions, dict):
        return 'write' in permissions.values()
    # Without `permissions`, the repository's default applies.
    return permissions != 'read-all'


def _jobs_with_write_permissions() -> Iterator[tuple[tuple[str, str], Job]]:
    for path in sorted((GITHUB / 'workflows').glob('*.yml')):
        workflow = Workflow.model_validate(_load(path))
        for name, job in workflow.jobs.items():
            if _has_write(workflow.permissions if job.permissions is None else job.permissions):
                yield (path.name, name), job


def _caches(steps: list[Step]) -> Iterator[str]:
    """What keeps `steps` from being known to restore no cache."""
    for step in steps:
        if step.action.startswith('./'):
            action = CompositeAction.model_validate(_load(GITHUB.parent / step.action / 'action.yml'))
            yield from _caches(action.runs.steps)
        elif step.action and step.action not in CACHE_INPUTS:
            yield f'{step.action} is not in CACHE_INPUTS'
        else:
            for name, off in CACHE_INPUTS.get(step.action, {}).items():
                value = step.options.get(name, '')
                if value != off:
                    yield f'{step.action} needs `{name}` {off!r}, not {value!r}'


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
        ('at-claude.yml', 'at-claude'),  # `contents: write`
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
        pytest.param(Step(uses='./.github/actions/build-clai2-web-ui'), id='local action default'),
        pytest.param(Step(uses='./.github/actions/setup-douwebot-tools'), id='local action with a cache step'),
    ],
)
def test_a_step_that_may_restore_a_cache_is_reported(step: Step):
    assert list(_caches([step]))

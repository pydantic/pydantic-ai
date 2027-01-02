"""A job with a secret, a write or `id-token` permission, or no `permissions:` block at the job or workflow level,
restores no cache, except those in `EXEMPT`. `CACHE_MODES` lists every job or workflow that sets a `cache-mode`, except
in generated `*.lock.yml` files.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import TypeAdapter

sys.path.insert(0, str(Path(__file__).parent))

from workflow_caches import GITHUB, CompositeAction, Job, Step, Workflow, load, possible_caches as _caches

# `actions/stale` keeps its progress between runs in a cache, and no input turns that off.
EXEMPT = {('stale.yml', 'stale')}

# The `cache-mode` of each job that sets one, or whose workflow does.
CACHE_MODES = {
    ('latest-versions-canary.yml', 'resolve'): 'none',
    ('latest-versions-canary.yml', 'latest-versions'): 'none',
    ('latest-versions-canary.yml', 'resolve-result'): 'none',
    ('ci.yml', 'quality'): 'read',
    ('ci.yml', 'workflow-checks'): 'read',
    ('ci.yml', 'docs-only'): 'read',
    ('ci.yml', 'content-checks'): 'read',
    ('ci.yml', 'docs-assets'): 'none',
    ('ci.yml', 'test-harness-browser-use'): 'read',
}

# The ref a privileged job checks out before it calls a local action with `./`.
DEFAULT_BRANCH = '${{ github.event.repository.default_branch }}'

# Checkouts of the workflow's own commit: no `ref`, or this one. It is the default branch unless a pull request event or
# a manual run picks another.
OWN_COMMIT_REFS = {'', '${{ job.workflow_sha }}'}

# The events whose runs check out the pull request's merge commit.
PULL_REQUEST_EVENTS = {'pull_request', 'pull_request_review', 'pull_request_review_comment', 'merge_group'}

# A `./` reference to a repository local action or to the gh-aw detector's checkout of one.
DOT_SLASH_ACTION = re.compile(r'\./(?:\.gh-aw-detector/)?\.github/actions/([\w-]+)')

# A secret other than `GITHUB_TOKEN`, however a job reaches it.
SECRET = re.compile(r"secrets\.(?!GITHUB_TOKEN\b)|secrets\[|toJSON\(secrets|'secrets': 'inherit'")


def _has_write(permissions: dict[str, str] | str | None) -> bool:
    if isinstance(permissions, dict):
        return 'write' in permissions.values()
    # Without `permissions`, the repository's default applies.
    return permissions != 'read-all'


def _jobs() -> Iterator[tuple[tuple[str, str], Job, bool, bool, set[str]]]:
    """Each job, whether it has a write permission, whether it holds a secret other than `GITHUB_TOKEN`, and the
    events that start its workflow.
    """
    for path in sorted((GITHUB / 'workflows').glob('*.yml')):
        raw_workflow = TypeAdapter(dict[str, object]).validate_python(load(path))
        raw_jobs = TypeAdapter(dict[str, object]).validate_python(raw_workflow['jobs'])
        workflow = Workflow.model_validate(raw_workflow)
        triggers = TypeAdapter(dict[str, object] | list[str] | str).validate_python(raw_workflow['on'])
        events = {triggers} if isinstance(triggers, str) else set(triggers)
        for name, job in workflow.jobs.items():
            writes = _has_write(workflow.permissions if job.permissions is None else job.permissions)
            holds_secret = SECRET.search(str(raw_jobs[name]) + str(raw_workflow.get('env', ''))) is not None
            yield (path.name, name), job, writes, holds_secret, events


def _jobs_with_write_permissions() -> Iterator[tuple[tuple[str, str], Job]]:
    for job_id, job, writes, _, _ in _jobs():
        if writes:
            yield job_id, job


def _privileged_jobs() -> Iterator[tuple[tuple[str, str], Job, set[str]]]:
    for job_id, job, writes, holds_secret, events in _jobs():
        if writes or holds_secret:
            yield job_id, job, events


def test_privileged_jobs_build_from_clean_caches():
    caches = {job_id: list(_caches(job.steps)) for job_id, job, _ in _privileged_jobs() if job_id not in EXEMPT}
    assert {job_id: found for job_id, found in caches.items() if found} == {}


def test_cache_modes():
    modes: dict[tuple[str, str], str] = {}
    for path in (GITHUB / 'workflows').glob('*.yml'):
        if path.name.endswith('.lock.yml'):
            continue
        workflow = Workflow.model_validate(load(path))
        for name, job in workflow.jobs.items():
            if mode := job.cache_mode or workflow.cache_mode:
                modes[path.name, name] = mode
    assert modes == CACHE_MODES


def test_privileged_jobs_run_no_local_action_with_a_dollar_slash_reference():
    """`$/` is the running workflow's commit, the pull request's merge commit on a pull request event."""
    calls = {
        job_id: [step.uses for step in job.steps if step.uses.startswith('$/')] for job_id, job, _ in _privileged_jobs()
    }
    assert {job_id: uses for job_id, uses in calls.items() if uses} == {}


def test_privileged_jobs_calling_dot_slash_check_out_the_default_branch():
    """`./` resolves against the job's checkout, so a privileged job checks out the default branch before it calls a
    local action. A checkout of the workflow's own commit counts only where no pull request event starts the workflow.
    """
    offenders: dict[tuple[str, str], list[str]] = {}
    for job_id, job, events in _privileged_jobs():
        checked_out: dict[str, str] = {}
        for step in job.steps:
            if step.action == 'actions/checkout':
                checked_out[step.options.get('path', '')] = step.options.get('ref', '')
            elif step.uses.startswith('./'):
                ref = checked_out.get('.gh-aw-detector' if step.uses.startswith('./.gh-aw-detector/') else '')
                if ref != DEFAULT_BRANCH and not (ref in OWN_COMMIT_REFS and not events & PULL_REQUEST_EVENTS):
                    offenders.setdefault(job_id, []).append(step.uses)
    assert offenders == {}


def test_local_actions_called_with_dot_slash_run_only_shell_steps():
    """The lockfile tool follows `$/` into a local action but not `./`, so a `./` action holds no remote `uses:`."""
    sources = [*(GITHUB / 'workflows').glob('*.yml'), *(GITHUB / 'workflows' / 'shared').glob('*.md')]
    called = {name for path in sources for name in DOT_SLASH_ACTION.findall(path.read_text(encoding='utf-8'))}
    assert {'setup-douwebot-tools', 'fetch-dynamic-prompt', 'install-subprocess-isolation-deps'} <= called
    for name in sorted(called):
        action = CompositeAction.model_validate(load(GITHUB / 'actions' / name / 'action.yml'))
        assert [step.uses for step in action.runs.steps if step.uses] == [], name


def test_jobs_with_write_permissions_call_only_local_workflows():
    calls = {job_id: job.uses for job_id, job in _jobs_with_write_permissions() if job.uses}
    assert {job_id: uses for job_id, uses in calls.items() if not uses.startswith('./.github/workflows/')} == {}


def test_jobs_with_write_permissions_are_found():
    jobs = {job_id for job_id, _ in _jobs_with_write_permissions()}
    assert {
        ('at-claude.yml', 'at-claude'),  # `id-token`, issues and pull requests
        ('pr-guard.yml', 'guard'),  # issues and pull requests
        ('pydantic-ai-weekly-ce-audit.lock.yml', 'safe_outputs'),
    } <= jobs
    assert EXEMPT <= jobs


def test_jobs_with_a_secret_are_found():
    jobs = {job_id for job_id, _, _ in _privileged_jobs()}
    assert {
        ('ci.yml', 'harness-localstack-integration'),
        ('gateway-model-health.yml', 'gateway-model-health'),
        ('sandbox-live.yml', 'live'),
        ('community-demand.yml', 'classify'),
        ('feature-digest.yml', 'rank'),
        ('pydantic-ai-weekly-ce-audit.lock.yml', 'detection'),
    } <= jobs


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
        pytest.param(Step(uses='$/.github/actions/build-pax-web-ui'), id='local action default'),
        pytest.param(Step(uses='./.github/actions/build-pax-web-ui'), id='repository-relative local action default'),
        pytest.param(
            Step.model_validate({'uses': '$/.github/actions/setup-uv', 'with': {'enable-cache': 'false'}}),
            id='local action with its cache off',
        ),
    ],
)
def test_a_step_that_may_restore_a_cache_is_reported(step: Step):
    assert list(_caches([step]))

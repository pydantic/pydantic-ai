"""Jobs whose output ships build from clean caches.

What ships is a tagged release, Pax's `main` channel, and the web UI bundle and engine pin committed for them.
A job is on that path when it ships something itself, or when a job on the path downloads an artifact it uploads.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, Field

GITHUB = Path(__file__).parents[1]

# The jobs that ship something, and the `github.ref_type` they run on.
SHIPPING_JOBS = {
    ('ci.yml', 'release'): 'tag',
    ('ci.yml', 'gh-aw-engine-pin-bump'): 'tag',
    ('clai2-bleeding.yml', 'publish'): 'branch',
    ('clai2-web-bundle.yml', 'pull-request'): 'branch',
}
PUBLISHES = re.compile(
    r'pypa/gh-action-pypi-publish@|\bgh release (?:create|upload)\b|\buv publish\b|\btwine upload\b|\bnpm publish\b'
)

# Actions a job on the path may use, with the inputs that turn their caches off. Add an action only after reading
# whether it restores a cache.
CACHE_INPUTS: dict[str, dict[str, str]] = {
    'actions/checkout': {},
    'actions/create-github-app-token': {},
    'actions/download-artifact': {},
    'actions/setup-node': {'cache': '', 'package-manager-cache': 'false'},
    'actions/upload-artifact': {},
    'astral-sh/setup-uv': {'enable-cache': 'false'},
    'pypa/gh-action-pypi-publish': {},
}

EXPRESSION = re.compile(
    r"\$\{\{ (?P<name>[\w.-]+)(?: == '(?P<equal>[^']*)' && '(?P<then>[^']*)' \|\| '(?P<otherwise>[^']*)')? \}\}"
)


class Step(BaseModel):
    uses: str = ''
    run: str = ''
    options: dict[str, str] = Field(default_factory=dict[str, str], alias='with')

    @property
    def action(self) -> str:
        return self.uses.partition('@')[0]


class Job(BaseModel):
    uses: str = ''
    options: dict[str, str] = Field(default_factory=dict[str, str], alias='with')
    steps: list[Step] = []


class Input(BaseModel):
    default: str = ''


class Call(BaseModel):
    inputs: dict[str, Input] = {}


class Triggers(BaseModel):
    workflow_call: Call | str = ''


class Workflow(BaseModel):
    on: Triggers | list[str] | str
    jobs: dict[str, Job]


class CompositeRuns(BaseModel):
    steps: list[Step]


class CompositeAction(BaseModel):
    inputs: dict[str, Input] = {}
    runs: CompositeRuns


@dataclass
class RunJob:
    """A job of a workflow run, with the context its expressions read."""

    name: str
    steps: list[Step]
    context: dict[str, str]


def _load(path: Path) -> object:
    return yaml.load(path.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)


def _workflow(name: str) -> Workflow:
    return Workflow.model_validate(_load(GITHUB / 'workflows' / name))


def _resolve(value: str, context: dict[str, str]) -> str:
    """Evaluate the expression forms these jobs set their cache inputs with. Any other expression stays as written."""
    match = EXPRESSION.fullmatch(value)
    if match is None or match['name'] not in context:
        return value
    actual = context[match['name']]
    if match['equal'] is None:
        return actual
    return (match['then'] if actual == match['equal'] else '') or match['otherwise']


def _called(inputs: dict[str, Input], options: dict[str, str], context: dict[str, str]) -> dict[str, str]:
    """The context of a reusable workflow or local action called with `options`."""
    values = {name: declared.default for name, declared in inputs.items()} | options
    return {'github.ref_type': context['github.ref_type']} | {
        f'inputs.{name}': _resolve(value, context) for name, value in values.items()
    }


def _run_jobs(workflow: str, context: dict[str, str]) -> Iterator[RunJob]:
    for name, job in _workflow(workflow).jobs.items():
        if not job.uses:
            yield RunJob(name, job.steps, context)
            continue
        called = Path(job.uses).name
        triggers = _workflow(called).on
        assert isinstance(triggers, Triggers), called
        inputs = triggers.workflow_call.inputs if isinstance(triggers.workflow_call, Call) else {}
        for run_job in _run_jobs(called, _called(inputs, job.options, context)):
            yield RunJob(f'{name} / {run_job.name}', run_job.steps, run_job.context)


def _artifacts(job: RunJob, action: str) -> set[str]:
    return {step.options['name'] for step in job.steps if step.action == action}


def _release_path(workflow: str, shipping: str, ref_type: str) -> list[RunJob]:
    jobs = list(_run_jobs(workflow, {'github.ref_type': ref_type}))
    path = [job for job in jobs if job.name == shipping]
    for consumer in path:  # Grows as producers are found.
        for artifact in _artifacts(consumer, 'actions/download-artifact'):
            producers = [job for job in jobs if artifact in _artifacts(job, 'actions/upload-artifact')]
            assert producers, f'{consumer.name} downloads {artifact}, which no job of {workflow} uploads'
            path += [job for job in producers if job not in path]
    return path


def _caches(steps: list[Step], context: dict[str, str]) -> Iterator[str]:
    """What keeps `steps` from being known to restore no cache."""
    for step in steps:
        if step.action.startswith('./'):
            action = CompositeAction.model_validate(_load(GITHUB.parent / step.action / 'action.yml'))
            yield from _caches(action.runs.steps, _called(action.inputs, step.options, context))
        elif step.action and step.action not in CACHE_INPUTS:
            yield f'{step.action} is not in CACHE_INPUTS'
        else:
            for name, off in CACHE_INPUTS.get(step.action, {}).items():
                value = _resolve(step.options.get(name, ''), context)
                if value != off:
                    yield f'{step.action} needs `{name}` {off!r}, not {value!r}'


@pytest.mark.parametrize(('shipping', 'ref_type'), SHIPPING_JOBS.items())
def test_release_path_jobs_build_from_clean_caches(shipping: tuple[str, str], ref_type: str):
    caches = {job.name: list(_caches(job.steps, job.context)) for job in _release_path(*shipping, ref_type)}
    assert caches == {name: [] for name in caches}


def test_release_path_follows_artifacts():
    paths = {
        shipping: sorted(job.name for job in _release_path(*shipping, ref_type))
        for shipping, ref_type in SHIPPING_JOBS.items()
    }
    assert paths == {
        ('ci.yml', 'release'): ['release', 'release-build', 'test-clai2-web / web-ui'],
        ('ci.yml', 'gh-aw-engine-pin-bump'): ['gh-aw-engine-pin', 'gh-aw-engine-pin-bump'],
        ('clai2-bleeding.yml', 'publish'): ['publish', 'validate / web-ui'],
        ('clai2-web-bundle.yml', 'pull-request'): ['build', 'pull-request'],
    }


def test_every_publishing_job_is_a_shipping_job():
    files = [*(GITHUB / 'workflows').glob('*.yml'), *(GITHUB / 'actions').glob('*/action.yml')]
    publishing_files = {
        path.relative_to(GITHUB).as_posix() for path in files if PUBLISHES.search(path.read_text('utf-8'))
    }
    assert publishing_files == {'workflows/ci.yml', 'workflows/clai2-bleeding.yml'}
    publishing = {
        (workflow, name)
        for workflow in ('ci.yml', 'clai2-bleeding.yml')
        for name, job in _workflow(workflow).jobs.items()
        if any(PUBLISHES.search(f'{step.uses} {step.run}') for step in job.steps)
    }
    assert publishing == {('ci.yml', 'release'), ('clai2-bleeding.yml', 'publish')}
    assert publishing <= SHIPPING_JOBS.keys()


def test_web_ui_job_keeps_its_caches_on_branches():
    web_ui = next(
        job for job in _run_jobs('ci.yml', {'github.ref_type': 'branch'}) if job.name == 'test-clai2-web / web-ui'
    )
    assert list(_caches(web_ui.steps, web_ui.context)) == [
        "actions/setup-node needs `cache` '', not 'npm'",
        "astral-sh/setup-uv needs `enable-cache` 'false', not 'true'",
    ]


@pytest.mark.parametrize(
    'step',
    [
        pytest.param(Step(uses='astral-sh/setup-uv@sha'), id='uv default'),
        pytest.param(
            Step.model_validate({'uses': 'astral-sh/setup-uv@sha', 'with': {'enable-cache': 'auto'}}), id='uv auto'
        ),
        pytest.param(
            Step.model_validate(
                {
                    'uses': 'astral-sh/setup-uv@sha',
                    'with': {'enable-cache': "${{ github.ref_type == 'tag' && 'true' || 'false' }}"},
                }
            ),
            id='uv on tags',
        ),
        pytest.param(
            Step.model_validate(
                {'uses': 'astral-sh/setup-uv@sha', 'with': {'enable-cache': "${{ github.ref_type != 'tag' }}"}}
            ),
            id='unknown expression',
        ),
        pytest.param(
            Step.model_validate(
                {'uses': 'actions/setup-node@sha', 'with': {'cache': 'npm', 'package-manager-cache': 'false'}}
            ),
            id='npm',
        ),
        pytest.param(Step(uses='actions/setup-node@sha'), id='npm default'),
        pytest.param(Step(uses='actions/cache@sha'), id='cache'),
        pytest.param(Step(uses='actions/cache/restore@sha'), id='cache restore'),
        pytest.param(Step(uses='./.github/actions/build-clai2-web-ui'), id='local action default'),
        pytest.param(Step(uses='./.github/actions/setup-douwebot-tools'), id='local action with a cache step'),
    ],
)
def test_a_step_that_may_restore_a_cache_is_reported(step: Step):
    assert list(_caches([step], {'github.ref_type': 'tag'}))

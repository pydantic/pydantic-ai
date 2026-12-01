"""Jobs whose output ships build from clean caches, and download the artifacts they ship by ID.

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


# A download names the upload's `artifact-id`. `none` fails the download when that output is empty, which
# `download-artifact` would otherwise read as every artifact of the run.
BY_ID = re.compile(r"\$\{\{ needs\.(?P<job>[\w-]+)\.outputs\.(?P<output>[\w-]+) \|\| 'none' \}\}")
JOB_OUTPUT = re.compile(r'\$\{\{ jobs\.(?P<job>[\w-]+)\.outputs\.(?P<output>[\w-]+) \}\}')
UPLOAD_ID = re.compile(r'\$\{\{ steps\.(?P<step>[\w-]+)\.outputs\.artifact-id \}\}')


class Step(BaseModel):
    id: str = ''
    uses: str = ''
    run: str = ''
    options: dict[str, str] = Field(default_factory=dict[str, str], alias='with')

    @property
    def action(self) -> str:
        return self.uses.partition('@')[0]


class Job(BaseModel):
    uses: str = ''
    options: dict[str, str] = Field(default_factory=dict[str, str], alias='with')
    needs: list[str] | str = []
    outputs: dict[str, str] = {}
    steps: list[Step] = []


class Input(BaseModel):
    default: str = ''


class Output(BaseModel):
    value: str


class Call(BaseModel):
    inputs: dict[str, Input] = {}
    outputs: dict[str, Output] = {}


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
    job: Job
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


def _call(workflow: str) -> Call:
    triggers = _workflow(workflow).on
    assert isinstance(triggers, Triggers), workflow
    # `workflow_call:` without inputs or outputs loads as an empty string.
    return triggers.workflow_call if isinstance(triggers.workflow_call, Call) else Call()


def _run_jobs(workflow: str, context: dict[str, str]) -> dict[str, RunJob]:
    jobs: dict[str, RunJob] = {}
    for name, job in _workflow(workflow).jobs.items():
        if not job.uses:
            jobs[name] = RunJob(name, job, context)
            continue
        called = Path(job.uses).name
        for inner, run_job in _run_jobs(called, _called(_call(called).inputs, job.options, context)).items():
            jobs[f'{name} / {inner}'] = RunJob(f'{name} / {inner}', run_job.job, run_job.context)
    return jobs


def _producer(workflow: str, consumer: RunJob, download: Step, jobs: dict[str, RunJob]) -> RunJob:
    """The job that uploads the artifact `download` names by ID."""
    assert ' / ' not in consumer.name, f'{consumer.name} is in a called workflow; its `needs` name jobs of that file'
    by_id = BY_ID.fullmatch(download.options.get('artifact-ids', ''))
    assert by_id is not None and download.options.keys() <= {'artifact-ids', 'path'}, (
        f'{consumer.name} must download by ID only: {download.options}'
    )
    name, output = by_id['job'], by_id['output']
    needs = consumer.job.needs
    assert name in ([needs] if isinstance(needs, str) else needs), f'{consumer.name} does not need {name}'
    called = _workflow(workflow).jobs[name].uses
    if called:
        job_output = JOB_OUTPUT.fullmatch(_call(Path(called).name).outputs[output].value)
        assert job_output is not None, f'{called} does not pass on a job output as {output}'
        name, output = f'{name} / {job_output["job"]}', job_output['output']
    producer = jobs[name]
    upload_id = UPLOAD_ID.fullmatch(producer.job.outputs[output])
    assert upload_id is not None, f'{name} output {output} is not an artifact ID'
    assert [step.action for step in producer.job.steps if step.id == upload_id['step']] == ['actions/upload-artifact']
    return producer


def _release_path(workflow: str, shipping: str, ref_type: str) -> list[RunJob]:
    jobs = _run_jobs(workflow, {'github.ref_type': ref_type})
    path = [jobs[shipping]]
    for consumer in path:  # Grows as producers are found.
        for step in consumer.job.steps:
            if step.action == 'actions/download-artifact':
                producer = _producer(workflow, consumer, step, jobs)
                if producer not in path:
                    path.append(producer)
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
    caches = {job.name: list(_caches(job.job.steps, job.context)) for job in _release_path(*shipping, ref_type)}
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
    web_ui = _run_jobs('ci.yml', {'github.ref_type': 'branch'})['test-clai2-web / web-ui']
    assert list(_caches(web_ui.job.steps, web_ui.context)) == [
        "actions/setup-node needs `cache` '', not 'npm'",
        "astral-sh/setup-uv needs `enable-cache` 'false', not 'true'",
    ]


@pytest.mark.parametrize(
    'options',
    [
        pytest.param({'name': 'release-dist'}, id='name'),
        pytest.param({'pattern': 'release-*'}, id='pattern'),
        pytest.param({}, id='every artifact'),
        pytest.param({'artifact-ids': '${{ needs.release-build.outputs.artifact-id }}'}, id='no fallback'),
        pytest.param(
            {'artifact-ids': "${{ needs.release-build.outputs.artifact-id || 'none' }}", 'run-id': '1'},
            id='another run',
        ),
        pytest.param({'artifact-ids': "${{ needs.check.outputs.artifact-id || 'none' }}"}, id='not a need'),
    ],
)
def test_a_download_that_is_not_by_id_is_reported(options: dict[str, str]):
    jobs = _run_jobs('ci.yml', {'github.ref_type': 'tag'})
    with pytest.raises(AssertionError, match='must download by ID only|does not need'):
        _producer('ci.yml', jobs['release'], Step.model_validate({'with': options}), jobs)


def test_a_download_in_a_called_workflow_is_reported():
    jobs = _run_jobs('ci.yml', {'github.ref_type': 'tag'})
    release = jobs['release']
    download = next(step for step in release.job.steps if step.action == 'actions/download-artifact')
    with pytest.raises(AssertionError, match='is in a called workflow'):
        _producer('ci.yml', RunJob('caller / release', release.job, release.context), download, jobs)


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

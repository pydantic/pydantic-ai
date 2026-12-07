"""uv caches save only on `main`, and each uv cache in `ci.yml` has one job that saves it.

A merge group restores only its own caches and `main`'s, and `setup-uv` saves nothing in a merge group. A pull
request's cache serves only that pull request, and the repository's cache storage cannot hold those alongside `main`'s:
GitHub evicts the least recently used caches to stay under the limit, `main`'s among them (#15958).

`ci.yml` gives jobs that install the same environment one cache key, and only the job whose environment holds the
others' saves it: the first save fixes a key's contents, and an exact hit saves nothing.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, Field

GITHUB = Path(__file__).parents[1]
SETUP_UV = 'astral-sh/setup-uv'
LOCAL_SETUP_UV = './.github/actions/setup-uv'
ON_MAIN = "${{ github.ref == 'refs/heads/main' }}"


class Step(BaseModel):
    uses: str = ''
    options: dict[str, str] = Field(default_factory=dict[str, str], alias='with')

    @property
    def action(self) -> str:
        return self.uses.partition('@')[0]


class Job(BaseModel):
    steps: list[Step] = []


class Workflow(BaseModel):
    jobs: dict[str, Job]


class Input(BaseModel):
    default: str = ''


class CompositeRuns(BaseModel):
    steps: list[Step]


class CompositeAction(BaseModel):
    inputs: dict[str, Input] = {}
    runs: CompositeRuns


def _load(path: Path) -> object:
    return yaml.load(path.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)


def _workflow_steps() -> Iterator[tuple[tuple[str, str], Step]]:
    for path in sorted((GITHUB / 'workflows').glob('*.yml')):
        for name, job in Workflow.model_validate(_load(path)).jobs.items():
            for step in job.steps:
                yield (path.name, name), step


def _caches(step: Step) -> bool:
    return step.action in (SETUP_UV, LOCAL_SETUP_UV) and step.options.get('enable-cache', 'auto') != 'false'


def _saves_off_main(step: Step) -> bool:
    # `setup-uv` saves on every event but `merge_group` by default; the local action saves only on `main`.
    default = ON_MAIN if step.action == LOCAL_SETUP_UV else 'auto'
    return _caches(step) and step.options.get('save-cache', default) not in (ON_MAIN, 'false')


def test_the_local_action_saves_only_on_main():
    action = CompositeAction.model_validate(_load(GITHUB / 'actions' / 'setup-uv' / 'action.yml'))
    assert action.inputs['save-cache'].default == ON_MAIN
    assert {step.options.get('save-cache') for step in action.runs.steps if step.action == SETUP_UV} == {
        '${{ inputs.save-cache }}'
    }


def test_uv_caches_save_only_on_main():
    assert [job_id for job_id, step in _workflow_steps() if _saves_off_main(step)] == []


def test_each_uv_cache_in_ci_has_one_saving_job():
    savers: dict[str, set[str]] = {}
    for (workflow, job), step in _workflow_steps():
        if workflow == 'ci.yml' and _caches(step) and step.options.get('save-cache') != 'false':
            savers.setdefault(step.options.get('cache-suffix', ''), set()).add(job)
    assert {suffix: jobs for suffix, jobs in savers.items() if len(jobs) > 1} == {}
    assert savers['all-extras'] == {'test-all-extras'}


@pytest.mark.parametrize(
    ('options', 'saves_off_main'),
    [
        pytest.param({'uses': SETUP_UV}, True, id='uv default'),
        pytest.param({'uses': SETUP_UV, 'with': {'enable-cache': 'true'}}, True, id='uv cache'),
        pytest.param({'uses': SETUP_UV, 'with': {'save-cache': 'true'}}, True, id='uv save'),
        pytest.param({'uses': SETUP_UV, 'with': {'save-cache': 'auto'}}, True, id='uv save auto'),
        pytest.param({'uses': LOCAL_SETUP_UV, 'with': {'save-cache': 'true'}}, True, id='local save'),
        pytest.param({'uses': SETUP_UV, 'with': {'save-cache': ON_MAIN}}, False, id='uv on main'),
        pytest.param({'uses': SETUP_UV, 'with': {'enable-cache': 'false'}}, False, id='uv no cache'),
        pytest.param({'uses': LOCAL_SETUP_UV}, False, id='local default'),
        pytest.param({'uses': LOCAL_SETUP_UV, 'with': {'save-cache': 'false'}}, False, id='local restore only'),
        pytest.param({'uses': 'actions/checkout'}, False, id='other action'),
    ],
)
def test_saves_off_main(options: dict[str, object], saves_off_main: bool):
    assert _saves_off_main(Step.model_validate(options)) is saves_off_main

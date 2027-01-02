from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
from collections.abc import Mapping
from pathlib import Path
from xml.etree import ElementTree

import pytest
import yaml
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))
import latest_versions_canary_report as report

CANARY = Path(__file__).parents[1] / 'workflows' / 'latest-versions-canary.yml'
CANARY_PR = CANARY.with_name('latest-versions-canary-pr.yml')
NIGHTLY = CANARY.with_name('latest-versions-canary-nightly.yml')
REPO = 'pydantic/pydantic-ai'
BOT = 'github-actions[bot]'
DAY = dt.timedelta(days=1)
START = dt.datetime(2026, 10, 20, 7, 23, tzinfo=dt.UTC)
UNION = 'TypeError in pydantic_ai_slim/pydantic_ai/models/anthropic.py::_map_message'
SDK_CREATE = 'TypeError in pydantic_ai_slim/pydantic_ai/models/anthropic.py::_messages_create (raised in anthropic)'
SDK_MAP = 'TypeError in pydantic_ai_slim/pydantic_ai/models/anthropic.py::_map_message (raised in anthropic)'
PREFECT = 'TypeError in tests/conftest.py::prefect_test_server (raised in prefect)'
DBOS = 'ImportError in tests/conftest.py::dbos_fixture'
SETTINGS = 'AssertionError in tests/models/test_model_settings_support.py'
COHERE = 'ImportError in pydantic_ai_slim/pydantic_ai/models/cohere.py'
REPO_FILES = (
    'pydantic_ai_slim/pydantic_ai/models/anthropic.py',
    'pydantic_ai_slim/pydantic_ai/models/cohere.py',
    'pydantic_ai_slim/pydantic_ai/durable_exec/temporal/_model.py',
    'tests/conftest.py',
    'tests/durable_exec/temporal/test_model_and_serialization.py',
    'tests/models/test_anthropic.py',
    'tests/models/test_cohere.py',
    'tests/models/test_model_settings_support.py',
)
SEPARATOR = '_ ' * 30

# Reconstructed from the scheduled run https://github.com/pydantic/pydantic-ai/actions/runs/39741853792,
# where `anthropic`'s message params became `Union` aliases. On Python 3.11 the call raises inside
# `typing.py`, through short entries with relative paths:
UNION_311 = f"""
tests/durable_exec/temporal/test_model_and_serialization.py:3076:
{SEPARATOR}
.venv/lib/python3.11/site-packages/temporalio/testing/_activity.py:227: in run_async
    return await fn(*args)
pydantic_ai_slim/pydantic_ai/durable_exec/temporal/_model.py:121: in request_activity
    response = await self.model.request(messages, settings, params)
tests/durable_exec/temporal/test_model_and_serialization.py:3034: in render
    return await model._map_message(messages, params, settings)
pydantic_ai_slim/pydantic_ai/models/anthropic.py:2560: in _map_message
    system_prompt_parts.append(BetaTextBlockParam(text=part.content, type='text'))
../../_temp/uv-python-dir/cpython-3.11.17-linux-x86_64-gnu/lib/python3.11/typing.py:1289: in __call__
    return self._getitem(self, *args, **kwds)
{SEPARATOR}

self = typing.Union, args = ()

    @_SpecialForm
    def Union(self, parameters):
>       raise TypeError(f"Cannot instantiate {{self!r}}")
E       TypeError: Cannot instantiate typing.Union

../../_temp/uv-python-dir/cpython-3.11.17-linux-x86_64-gnu/lib/python3.11/typing.py:486: TypeError
"""


def union_315(root: Path) -> str:
    """On Python 3.15 the same call raises in C, so `_map_message` is the last, long entry."""
    model = f'{root}/pydantic_ai_slim/pydantic_ai/models/anthropic.py'
    return f"""
{model}:1225: in request
    response = await self._messages_create(messages, False, settings, params)
{model}:1424: in _messages_create
    system_prompt, anthropic_messages = await self._map_message(messages, params, settings)
{SEPARATOR}

self = AnthropicModel()

    async def _map_message(  # noqa: C901
        self,
        messages: list[ModelMessage],
    ) -> tuple[str, list[BetaMessageParam]]:
        def cache_point(part: object) -> object:
            return part

>       system_prompt_parts.append(BetaTextBlockParam(text=part.content, type='text'))
E       TypeError: 'typing.Union' object is not callable

{model}:2560: TypeError
"""


# A different cause in the same file and exception class: the SDK rejecting a keyword.
SDK_CREATE_TEXT = f"""
tests/models/test_anthropic.py:400:
{SEPARATOR}
pydantic_ai_slim/pydantic_ai/models/anthropic.py:1424: in _messages_create
    return await self.client.beta.messages.create(**kwargs)
.venv/lib/python3.11/site-packages/anthropic/_utils/_utils.py:283: in wrapper
    return func(*args, **kwargs)
{SEPARATOR}

>   ???
E   TypeError: AsyncMessages.create() got an unexpected keyword argument 'container'

.venv/lib/python3.11/site-packages/anthropic/resources/beta/messages/messages.py:1200: TypeError
"""

# And a third in the same function, raised by the SDK rather than by `typing`.
SDK_MAP_TEXT = f"""
tests/models/test_anthropic.py:510:
{SEPARATOR}
pydantic_ai_slim/pydantic_ai/models/anthropic.py:2570: in _map_message
    content = to_param(part)
.venv/lib/python3.11/site-packages/anthropic/lib/_parse.py:88: in to_param
    raise TypeError('unsupported block')
E   TypeError: unsupported block

.venv/lib/python3.11/site-packages/anthropic/lib/_parse.py:88: TypeError
"""

PREFECT_TEXT = """
tests/conftest.py:738: in prefect_test_server
    from prefect.testing.utilities import prefect_test_harness
.venv/lib/python3.11/site-packages/prefect/testing/utilities.py:34: in <module>
    from prefect.server.api.server import SubprocessASGIServer
E   TypeError: Body() got an unexpected keyword argument 'min_items'

.venv/lib/python3.11/site-packages/prefect/server/api/concurrency_limits_v2.py:305: TypeError
"""


# A second cause in the same `conftest.py`, raised by its own fixture.
DBOS_TEXT = """
    @pytest.fixture
    def dbos_fixture():
>       from dbos import _logger
E       ImportError: cannot import name '_logger' from 'dbos'

tests/conftest.py:523: ImportError
"""

# What pytest-xdist reports, as pytest's JUnit writes it: an `error` whose text is xdist's raw message.
CRASHED_WORKER = "worker 'gw3' crashed while running 'tests/models/test_anthropic.py::test_request'"
DIFFERENT_COLLECTION = """Different tests were collected between gw0 and gw1. The difference is:
--- gw0

+++ gw1

@@ -1,2 +1 @@
 tests/models/test_anthropic.py::test_request
-tests/models/test_anthropic.py::test_container
To see why this happens see 'Known limitations' in documentation for pytest-xdist"""


def assertion_text(line: int) -> str:
    return f"""
    def test_case():
>       assert settings == snapshot()
E       AssertionError: assert {{'max_retries': 3}} == {{'max_retries': 2}}

tests/models/test_model_settings_support.py:{line}: AssertionError
"""


COHERE_TEXT = """
ImportError while importing test module 'tests/models/test_cohere.py'.
Traceback:
../../_temp/uv-python-dir/cpython-3.11.17-linux-x86_64-gnu/lib/python3.11/importlib/__init__.py:126: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/models/test_cohere.py:12: in <module>
    from pydantic_ai.models.cohere import CohereModel
pydantic_ai_slim/pydantic_ai/models/cohere.py:8: in <module>
    from cohere import AssistantChatMessageV2
E   ImportError: cannot import name 'AssistantChatMessageV2' from 'cohere'
"""

Case = tuple[str, str, str, str, str]


def case(file: str, name: str, text: str, *, tag: str = 'failure', message: str = '') -> Case:
    return file, name, tag, message or 'junit message', text


SUITES = tuple(sorted(report.LEG_SUITES))
TOTAL_LEGS = len(SUITES) * 2


def write_leg(
    reports: Path,
    python: str,
    *,
    suite: str = 'all-extras-1',
    test: str = 'failure',
    install: str = 'success',
    legs: int = TOTAL_LEGS,
    pytest_exit: int | None = None,
    cases: list[Case] | None = None,
    moved: str | None = None,
    resolve_attempt: int | None = 1,
) -> None:
    leg = reports / f'latest-versions-canary-{python}-{suite}'
    leg.mkdir(parents=True)
    status = pytest_exit if pytest_exit is not None else {'failure': 1, 'success': 0}.get(test)
    outcome = {
        'resolve_attempt': resolve_attempt,
        'install': install,
        'test': test,
        'legs': legs,
        'pytest_exit': status,
    }
    (leg / 'outcome.json').write_text(json.dumps(outcome))
    if cases is not None:
        suite_xml = ElementTree.Element('testsuites')
        for file, name, tag, message, text in cases:
            module = file.removesuffix('.py').replace('/', '.')
            testcase = ElementTree.SubElement(
                suite_xml, 'testcase', {'classname': '' if not name else module, 'name': name or module, 'file': file}
            )
            result = ElementTree.SubElement(testcase, tag, {'message': message})
            result.text = text
        (leg / 'junit.xml').write_bytes(ElementTree.tostring(suite_xml))
    if moved is not None:
        (leg / 'moved.txt').write_text(moved)


def write_python_legs(
    reports: Path,
    python: str,
    *,
    cases: list[Case] | None = None,
    suite: str = 'all-extras-1',
    test: str = 'failure',
    legs: int = TOTAL_LEGS,
    pytest_exit: int | None = None,
    moved: str | None = None,
) -> None:
    """Write all six suite legs for one Python version, putting `cases`/`test` on `suite` and passing the rest."""
    for name in SUITES:
        if name == suite:
            write_leg(
                reports,
                python,
                suite=name,
                test=test,
                legs=legs,
                pytest_exit=pytest_exit,
                cases=cases,
                moved=moved,
            )
        else:
            write_leg(reports, python, suite=name, test='success', legs=legs, moved=moved)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    checkout = tmp_path / 'checkout'
    for file in REPO_FILES:
        (checkout / file).parent.mkdir(parents=True, exist_ok=True)
        (checkout / file).write_text('')
    return checkout


class FakeClient(report.attention.GitHubClient):
    """GitHub issues and comments held in memory; every write is recorded."""

    def __init__(self) -> None:
        super().__init__('token')
        self.issues: dict[int, dict[str, object]] = {}
        self.comments: dict[int, list[dict[str, object]]] = {}
        self.created: list[dict[str, object]] = []
        self.posted: list[tuple[int, str]] = []
        self.now = START

    def add_issue(self, signature: str, *, run_id: int = 1, **fields: object) -> int:
        number = 100 + len(self.issues)
        marker = report.Marker(run_id=run_id, status='failing', signature=signature)
        self.issues[number] = {
            'number': number,
            'title': f'Latest versions canary: {signature}',
            'body': f'<!-- pydantic-ai-latest-versions-canary:v1 {marker.model_dump_json()} -->\nThe canary run failed.',
            'user': {'login': BOT},
            'state': 'open',
            'created_at': self.now.isoformat(),
            'closed_at': None,
            'state_reason': None,
            **fields,
        }
        self.comments[number] = []
        return number

    def close(self, number: int, reason: str = 'completed') -> None:
        self.issues[number].update(state='closed', closed_at=self.now.isoformat(), state_reason=reason)

    def first_pages(self, path: str, *, count: int) -> tuple[list[dict[str, object]], bool]:
        assert path == f'/repos/{REPO}/issues?state=open&creator=github-actions%5Bbot%5D'
        return [issue for issue in self.issues.values() if issue['state'] == 'open'], True

    def last_pages(self, path: str, *, count: int = 1) -> list[dict[str, object]]:
        return self.comments[int(path.split('/issues/')[1].split('/')[0])]

    def get(self, path: str) -> object:
        query = urllib.parse.parse_qs(urllib.parse.urlparse(path).query)['q'][0]
        assert query == f'repo:{REPO} is:issue is:closed author:app/github-actions in:title "Latest versions canary"'
        closed = [issue for issue in self.issues.values() if issue['state'] == 'closed']
        return {'items': sorted(closed, key=lambda issue: -int(str(issue['number'])))}

    def post(self, path: str, payload: Mapping[str, object]) -> object:
        if path == f'/repos/{REPO}/issues':
            number = 100 + len(self.issues)
            issue: dict[str, object] = {
                **payload,
                'number': number,
                'user': {'login': BOT},
                'state': 'open',
                'created_at': self.now.isoformat(),
            }
            self.issues[number] = issue
            self.comments[number] = []
            self.created.append(issue)
            return issue
        number = int(path.split('/issues/')[1].split('/')[0])
        body = str(payload['body'])
        self.comments[number].append({'body': body, 'user': {'login': BOT}, 'created_at': self.now.isoformat()})
        self.posted.append((number, body))
        return {}


def run(
    client: FakeClient, root: Path, reports: Path, run_id: int, *, green: bool = False, day: float | None = None
) -> list[str]:
    """Report one scheduled run on day `run_id`, or on `day` for a re-run, testing a commit made an hour before it."""
    client.now = START + (run_id if day is None else day) * DAY
    observation = report.Observation({}, complete=True) if green else report.collect(reports, root)
    canary = report.Run(REPO, run_id, f'{run_id:040x}', 'https://github.com', client.now - dt.timedelta(hours=1))
    return report.reconcile(client, canary, observation, report.read_moved(reports))


def failing_reports(tmp_path: Path, name: str, cases: list[Case]) -> Path:
    reports = tmp_path / name
    write_python_legs(reports, '3.11', cases=cases)
    write_python_legs(reports, '3.15', cases=cases)
    return reports


def test_one_cause_is_one_signature_across_modules_and_interpreters(tmp_path: Path, root: Path):
    reports = tmp_path / 'reports'
    temporal = 'tests/durable_exec/temporal/test_model_and_serialization.py'
    write_python_legs(
        reports,
        '3.11',
        cases=[
            case(temporal, 'test_reprepares_messages', UNION_311),
            case('tests/models/test_anthropic.py', 'test_request', UNION_311),
            case('tests/models/test_anthropic.py', 'test_container', SDK_CREATE_TEXT),
            case('tests/models/test_anthropic.py', 'test_blocks', SDK_MAP_TEXT),
            case('tests/conftest.py', 'test_flow', PREFECT_TEXT, tag='error', message='failed on setup'),
            case('tests/conftest.py', 'test_workflow', DBOS_TEXT, tag='error', message='failed on setup'),
            case('tests/models/test_model_settings_support.py', 'test_max_retries', assertion_text(1100)),
            case('tests/models/test_model_settings_support.py', 'test_wire', assertion_text(1180)),
            case('tests/models/test_cohere.py', '', COHERE_TEXT, tag='error', message='collection failure'),
        ],
    )
    write_python_legs(reports, '3.15', cases=[case('tests/models/test_anthropic.py', 'test_request', union_315(root))])

    observation = report.collect(reports, root)

    assert {signature: sorted(failure.pythons) for signature, failure in observation.failures.items()} == {
        UNION: ['3.11', '3.15'],
        SDK_CREATE: ['3.11'],
        SDK_MAP: ['3.11'],
        PREFECT: ['3.11'],
        DBOS: ['3.11'],
        SETTINGS: ['3.11'],
        COHERE: ['3.11'],
    }
    assert list(observation.failures[UNION].tests) == [
        f'{temporal}::test_reprepares_messages',
        'tests/models/test_anthropic.py::test_request',
    ]
    assert observation.failures[COHERE].tests == {
        'tests/models/test_cohere.py': "ImportError: cannot import name 'AssistantChatMessageV2' from 'cohere'"
    }
    assert observation.failures[PREFECT].tests == {
        'tests/conftest.py::test_flow': "TypeError: Body() got an unexpected keyword argument 'min_items'"
    }
    assert observation.complete


def test_stage_failures_and_missing_reports(tmp_path: Path, root: Path):
    reports = tmp_path / 'resolve-fail'
    obs = report.collect(reports, root, report.Resolution('failure', 'failure'))
    assert list(obs.failures) == ['dependency resolution fails']
    assert not obs.complete
    client = FakeClient()
    canary = report.Run(REPO, 1, 'a' * 40, 'https://github.com', START)
    assert report.reconcile(client, canary, obs, {}) == ['#100: filed `dependency resolution fails`']
    assert '(the resolve job).' in str(client.created[0]['body'])
    assert 'raise the floor' in str(client.created[0]['body'])

    reports = tmp_path / 'more'
    write_leg(reports, '3.11', suite='all-extras-1', install='failure', test='skipped')
    write_leg(reports, '3.12', suite='all-extras-2', test='cancelled')
    write_leg(reports, '3.13', suite='durable-exec', install='skipped', test='skipped')
    write_leg(reports, '3.14', suite='harness-temporal', cases=[])
    (reports / 'latest-versions-canary-3.15-all-extras-3').mkdir()
    (reports / 'latest-versions-canary-3.15').mkdir()
    (reports / 'unrelated').mkdir()
    observation = report.collect(reports, root)
    assert list(observation.failures) == [
        'canary job on Python 3.13 fails before its install step',
        'canary job on Python 3.15 left no readable report',
        'install fails on Python 3.11',
        'pytest fails on Python 3.14 with no failing test reported',
        'test step times out or is cancelled on Python 3.12',
    ]
    assert observation.failures['test step times out or is cancelled on Python 3.12'].details == [
        'leg 3.12-all-extras-2'
    ]
    assert observation.failures['install fails on Python 3.11'].details == ['leg 3.11-all-extras-1']
    assert not observation.complete


def test_a_failure_that_stops_a_leg_files_before_test_failures(tmp_path: Path, root: Path):
    reports = tmp_path / 'reports'
    write_leg(reports, '3.11', cases=[case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    write_leg(reports, '3.15', install='failure', test='skipped')
    assert list(report.collect(reports, root).failures) == ['install fails on Python 3.15', UNION]


def test_a_session_that_stopped_short_is_incomplete(tmp_path: Path, root: Path):
    union = case('tests/models/test_anthropic.py', 'test_request', UNION_311)
    interrupted = tmp_path / 'interrupted'
    write_leg(interrupted, '3.11', pytest_exit=3, cases=[union])
    write_leg(interrupted, '3.15', pytest_exit=2, cases=[union])
    crashed = tmp_path / 'crashed'
    write_leg(crashed, '3.11', cases=[union])
    crash = case(
        'tests/models/test_anthropic.py',
        'test_request',
        CRASHED_WORKER,
        tag='error',
        message=f'failed on setup with "{CRASHED_WORKER}"',
    )
    write_leg(crashed, '3.15', cases=[crash])
    mismatched = tmp_path / 'mismatched'
    write_leg(mismatched, '3.11', cases=[union])
    write_leg(mismatched, '3.15', cases=[case('gw1', 'gw1', DIFFERENT_COLLECTION, tag='error')])

    assert list(report.collect(interrupted, root).failures) == [UNION]
    assert not report.collect(interrupted, root).complete
    for reports, stop, detail in (
        (crashed, 'a pytest-xdist worker crashes', CRASHED_WORKER),
        (mismatched, 'pytest-xdist workers collect different tests', DIFFERENT_COLLECTION.splitlines()[0]),
    ):
        observation = report.collect(reports, root)
        assert list(observation.failures) == [stop, UNION]
        assert observation.failures[stop].tests == {}
        assert observation.failures[stop].details == [detail]
        assert not observation.complete

    # The crash issue names the node the worker was running.
    filer = FakeClient()
    assert run(filer, root, crashed, 1)[0] == '#100: filed `a pytest-xdist worker crashes`'
    assert f'```text\n{CRASHED_WORKER}\n```' in str(filer.created[0]['body'])

    # An open issue for a signature the stopped session never reached is not told it passes.
    client = FakeClient()
    run(client, root, failing_reports(tmp_path, 'prefect', [case('tests/conftest.py', 'test_flow', PREFECT_TEXT)]), 1)
    assert run(client, root, interrupted, 2) == [f'#101: filed `{UNION}`']
    assert client.posted == []


def test_a_report_cut_short_names_the_failures_before_the_cut(
    tmp_path: Path, root: Path, monkeypatch: pytest.MonkeyPatch
):
    union = case('tests/models/test_anthropic.py', 'test_request', UNION_311)
    prefect = case('tests/conftest.py', 'test_flow', PREFECT_TEXT)
    reports = failing_reports(tmp_path, 'reports', [union, prefect])
    junit = (reports / 'latest-versions-canary-3.11-all-extras-1' / 'junit.xml').read_bytes()
    cut = junit.rindex(b'<testcase')
    # Python 3.11's report passes the read limit and 3.15's breaks off, both before the Prefect failure.
    monkeypatch.setattr(report, '_REPORT_FILE_LIMIT', cut)
    (reports / 'latest-versions-canary-3.15-all-extras-1' / 'junit.xml').write_bytes(junit[:cut])

    observation = report.collect(reports, root)
    assert {signature: sorted(failure.pythons) for signature, failure in observation.failures.items()} == {
        UNION: ['3.11', '3.15']
    }
    limit_reason, parse_reason = observation.failures[UNION].details
    assert (
        limit_reason == f'Python 3.11 (3.11-all-extras-1) JUnit report read only in part: junit.xml exceeds {cut} bytes'
    )
    assert parse_reason.startswith('Python 3.15 (3.15-all-extras-1) JUnit report read only in part: no element found')
    assert not observation.complete

    # The issue says its count stops at the cut, and an open issue for a signature past it is not told it passes.
    client = FakeClient()
    run(client, root, failing_reports(tmp_path, 'prefect', [prefect]), 1)
    assert run(client, root, reports, 2) == [f'#101: filed `{UNION}`']
    assert limit_reason in str(client.created[1]['body'])
    assert client.posted == []


def test_an_unreadable_report_is_named_as_such(tmp_path: Path, root: Path, monkeypatch: pytest.MonkeyPatch):
    reports = failing_reports(tmp_path, 'reports', [case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    monkeypatch.setattr(report, '_REPORT_FILE_LIMIT', 200)
    (reports / 'latest-versions-canary-3.15-all-extras-1' / 'junit.xml').write_bytes(b'<testsuites><testcase')

    observation = report.collect(reports, root)
    assert {signature: failure.details for signature, failure in observation.failures.items()} == {
        'pytest fails on Python 3.11 and leaves no readable JUnit report': [
            'leg 3.11-all-extras-1: junit.xml exceeds 200 bytes'
        ],
        'pytest fails on Python 3.15 and leaves no readable JUnit report': [
            'leg 3.15-all-extras-1: unclosed token: line 1, column 12'
        ],
    }
    assert not observation.complete


def test_a_missing_leg_makes_the_run_incomplete(tmp_path: Path, root: Path):
    reports = tmp_path / 'reports'
    write_leg(reports, '3.11', cases=[case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    assert not report.collect(reports, root).complete


class _Step(BaseModel):
    id: str = ''
    uses: str = ''
    run: str = ''
    settings: dict[str, str] = Field(default_factory=dict[str, str], alias='with')
    env: dict[str, str] = Field(default_factory=dict[str, str])


class _Matrix(BaseModel):
    python_version: list[str] = Field(alias='python-version')
    suite: list[str]
    shard: list[str]
    exclude: list[dict[str, str]] = Field(default_factory=list[dict[str, str]])


class _Strategy(BaseModel):
    matrix: dict[str, object] = Field(default_factory=dict[str, object])


class _Job(BaseModel):
    needs: str | list[str] | None = None
    condition: str | None = Field(default=None, alias='if')
    permissions: dict[str, str] | None = None
    concurrency: dict[str, str] | None = None
    uses: str | None = None
    outputs: dict[str, str] = Field(default_factory=dict[str, str])
    strategy: _Strategy | None = None
    env: dict[str, str] = Field(default_factory=dict[str, str])
    steps: list[_Step] = Field(default_factory=list[_Step])


class _Workflow(BaseModel):
    triggers: dict[str, object] = Field(default_factory=dict[str, object], alias='on')
    permissions: dict[str, str] | None = None
    concurrency: dict[str, str] | None = None
    jobs: dict[str, _Job]


def _step(path: Path, job: str, action: str) -> tuple[_Job, _Step]:
    # `BaseLoader` reads every scalar as a string, as the runner receives `with:` inputs.
    workflow = _Workflow.model_validate(yaml.load(path.read_text(encoding='utf-8'), Loader=yaml.BaseLoader))
    (step,) = [step for step in workflow.jobs[job].steps if step.uses.startswith(f'actions/{action}@')]
    return workflow.jobs[job], step


def _canary_matrix_entries(job: _Job) -> list[tuple[str, str, str]]:
    """Each `(python, suite, shard)` entry declared by `latest-versions-canary.yml`'s strategy matrix."""
    assert job.strategy is not None
    matrix = _Matrix.model_validate(job.strategy.matrix)
    excluded = {(entry.get('suite'), entry.get('shard')) for entry in matrix.exclude}
    return [
        (python, suite, shard)
        for python in matrix.python_version
        for suite in matrix.suite
        for shard in matrix.shard
        if (suite, shard) not in excluded
    ]


def _render_report_name(template: str, python: str, suite: str, shard: str) -> str:
    """Evaluate `latest-versions-canary.yml`'s `REPORT_NAME` expression for one matrix entry."""
    rendered = template.strip()
    rendered = rendered.replace('${{ matrix.python-version }}', python)
    rendered = rendered.replace('${{ matrix.suite }}', suite)
    shard_expr = re.compile(
        r"\$\{\{\s*matrix\.suite == 'all-extras' && format\('-\{0\}', matrix\.shard\) \|\| ''\s*\}\}"
    )
    rendered, count = shard_expr.subn(f'-{shard}' if suite == 'all-extras' else '', rendered)
    assert count == 1, f'unexpected REPORT_NAME template: {template!r}'
    assert '${{' not in rendered, f'unresolved expression in REPORT_NAME: {rendered!r}'
    return rendered


def test_one_uploaded_leg_or_two_land_where_the_report_job_reads_them(tmp_path: Path, root: Path):
    leg, upload = _step(CANARY, 'latest-versions', 'upload-artifact')
    _, download = _step(NIGHTLY, 'report', 'download-artifact')
    # A leg writes its report only under `canary-report/$REPORT_NAME/` and uploads `canary-report/`, so the
    # artifact holds one directory named like the artifact.
    assert upload.settings['name'] == '${{ env.REPORT_NAME }}'
    assert upload.settings['path'] == '${{ runner.temp }}/canary-report/'
    outside = re.compile(r'canary-report/(?!\$\{REPORT_NAME\}|\$\{\{ env\.REPORT_NAME \}\}|$)', re.MULTILINE)
    assert outside.findall(CANARY.read_text(encoding='utf-8')) == []
    # A leg that runs again uploads its report under the same name.
    assert upload.settings['overwrite'] == 'true'

    all_entries = _canary_matrix_entries(leg)
    all_names = [
        (python, _render_report_name(leg.env['REPORT_NAME'], python, suite, shard))
        for python, suite, shard in all_entries
    ]
    assert len(all_names) == 12
    assert len({name for _, name in all_names}) == 12
    # A runner lost mid-run leaves a subset of artifacts, as in https://github.com/pydantic/pydantic-ai/actions/runs/45775560566.
    for subset in (all_names, [all_names[-1]]):
        label = f'{len(subset)}-legs'
        reports = tmp_path / label / 'reports'
        for python, name in subset:
            parsed = report.match_leg(name)
            assert parsed is not None
            _, suite = parsed
            # The leg's `canary-report/`.
            uploaded = tmp_path / label / name
            write_leg(
                uploaded,
                python,
                suite=suite,
                legs=len(all_names),
                cases=[case('tests/models/test_anthropic.py', 'test_request', UNION_311)],
                moved='anthropic  0.60.0 -> 0.70.0\n',
            )
            # `actions/download-artifact` v8.0.2 extracts into `path` itself when `merge-multiple` is set or
            # one artifact matched, and each artifact into `path/<name>/` otherwise.
            merged = download.settings.get('merge-multiple') == 'true' or len(subset) == 1
            shutil.copytree(uploaded, reports if merged else reports / name, dirs_exist_ok=True)

        observation = report.collect(reports, root)
        expected_pythons = sorted({python for python, _ in subset})
        assert {signature: sorted(failure.pythons) for signature, failure in observation.failures.items()} == {
            UNION: expected_pythons
        }
        assert observation.complete == (len(subset) == len(all_names))
        with_lists = {python for python, name in subset if 'all-extras' in name}
        assert report.read_moved(reports) == {python: ['anthropic  0.60.0 -> 0.70.0'] for python in with_lists}


def test_unexpected_leg_cannot_stand_in_for_a_missing_shard(tmp_path: Path, root: Path):
    leg, _ = _step(CANARY, 'latest-versions', 'upload-artifact')
    all_names = [
        (python, _render_report_name(leg.env['REPORT_NAME'], python, suite, shard))
        for python, suite, shard in _canary_matrix_entries(leg)
    ]
    # Drop one real shard and substitute an unexpected directory name or an unsharded directory.
    for bogus_dir in ('latest-versions-canary-3.15-bogus', 'latest-versions-canary-3.15'):
        reports = tmp_path / bogus_dir
        for python, name in all_names[:-1]:
            parsed = report.match_leg(name)
            assert parsed is not None
            write_leg(reports, python, suite=parsed[1], test='success', legs=len(all_names))
        bogus = reports / bogus_dir
        bogus.mkdir(parents=True)
        (bogus / 'outcome.json').write_text(
            json.dumps({'resolve_attempt': 1, 'install': 'success', 'test': 'success', 'legs': len(all_names)})
        )
        assert not report.collect(reports, root).complete

    # Two unsharded directories alone also cannot satisfy completeness.
    unsharded = tmp_path / 'two-unsharded'
    for python in ('3.11', '3.15'):
        leg_dir = unsharded / f'latest-versions-canary-{python}'
        leg_dir.mkdir(parents=True)
        (leg_dir / 'outcome.json').write_text(
            json.dumps({'resolve_attempt': 1, 'install': 'success', 'test': 'success', 'legs': 2})
        )
    assert not report.collect(unsharded, root).complete


def test_canary_resolves_once_and_splits_suites_and_shards_without_dropping_tests():
    workflow = _Workflow.model_validate(yaml.load(CANARY.read_text(encoding='utf-8'), Loader=yaml.BaseLoader))
    assert workflow.permissions == {'contents': 'read'}
    resolve_job = workflow.jobs['resolve']
    lock_uploads = [
        step
        for step in resolve_job.steps
        if step.uses.startswith('actions/upload-artifact@') and step.settings['name'] == 'canary-resolved-lock'
    ]
    assert len(lock_uploads) == 1
    # A re-run of all jobs uploads the lock again under the same name.
    assert lock_uploads[0].settings['overwrite'] == 'true'

    job = workflow.jobs['latest-versions']
    assert job.needs == 'resolve'
    lock_downloads = [
        step
        for step in job.steps
        if step.uses.startswith('actions/download-artifact@') and step.settings['name'] == 'canary-resolved-lock'
    ]
    assert len(lock_downloads) == 1
    install_step = next(step for step in job.steps if 'uv sync' in step.run)
    assert 'uv sync --frozen --all-extras --all-packages' in install_step.run

    names = [
        _render_report_name(job.env['REPORT_NAME'], python, suite, shard)
        for python, suite, shard in _canary_matrix_entries(job)
    ]
    assert names == [
        f'latest-versions-canary-{python}-{suffix}'
        for python in ('3.11', '3.15')
        for suffix in (
            'all-extras-1',
            'all-extras-2',
            'all-extras-3',
            'all-extras-4',
            'durable-exec',
            'harness-temporal',
        )
    ]
    test_step = next(step for step in job.steps if 'junit-xml' in step.run)
    assert '--ignore=tests/durable_exec -m "not temporal"' in test_step.run
    assert '-o junit_family=xunit1 tests/durable_exec' in test_step.run
    assert '-o junit_family=xunit1 -m temporal' in test_step.run
    assert 'shard_durations.py select' in test_step.run
    # `select` prints no paths: without both flags every shard would run the whole suite.
    assert '--ignore-file "${RUNNER_TEMP}/shard-ignore.txt"' in test_step.run
    assert '--shard-ignore-file="${RUNNER_TEMP}/shard-ignore.txt"' in test_step.run


def test_a_recurring_stage_failure_comment_names_the_leg(tmp_path: Path, root: Path):
    reports = tmp_path / 'reports'
    write_python_legs(reports, '3.11', test='success')
    write_python_legs(reports, '3.15', suite='harness-temporal', test='cancelled')
    client = FakeClient()
    client.add_issue('test step times out or is cancelled on Python 3.15')

    run(client, root, reports, 2)

    [(_, comment)] = client.posted
    assert '(Python 3.15; leg 3.15-harness-temporal).' in comment


@pytest.mark.parametrize(
    ('result', 'step', 'signature', 'note'),
    [
        ('failure', 'failure', 'dependency resolution fails', ''),
        ('cancelled', 'cancelled', 'resolve step times out or is cancelled', ''),
        ('failure', 'cancelled', 'resolve step times out or is cancelled', ''),
        (
            'failure',
            'skipped',
            'canary resolve job fails before its resolve step',
            'the resolve job stopped before its resolve step',
        ),
        (
            'failure',
            'success',
            'canary resolve job fails after resolving',
            'the resolve job failed after its resolve step succeeded',
        ),
        ('failure', '', 'canary resolve job fails', 'the resolve job ended `failure`'),
        ('cancelled', '', 'canary resolve job is cancelled', 'the resolve job ended `cancelled`'),
    ],
)
def test_a_failed_resolve_does_not_complete_a_run(
    tmp_path: Path, root: Path, result: str, step: str, signature: str, note: str
):
    reports = tmp_path / 'reports'
    write_python_legs(reports, '3.11', test='success', moved='anthropic  0.60.0 -> 0.70.0\n')
    write_python_legs(reports, '3.15', test='success')
    resolution = report.Resolution(result, step)

    observation = report.collect(reports, root, resolution)

    assert {name: failure.note for name, failure in observation.failures.items()} == {signature: note}
    assert not observation.complete
    assert report.read_moved(reports, resolution) == {}


def test_rerunning_only_the_failed_legs_still_completes_a_run(tmp_path: Path, root: Path):
    # Neither `resolve` nor the legs that passed run again, so all name the first attempt's lock.
    reports = tmp_path / 'reports'
    write_python_legs(reports, '3.11', test='success')
    write_python_legs(reports, '3.15', test='success')

    assert report.collect(reports, root, report.Resolution(attempt=1)).complete


@pytest.mark.parametrize('stamp', [1, None])
def test_a_leg_naming_another_attempts_lock_is_not_counted(tmp_path: Path, root: Path, stamp: int | None):
    reports = tmp_path / 'reports'
    for python in ('3.11', '3.15'):
        for suite in SUITES:
            if (python, suite) != ('3.15', 'durable-exec'):
                write_leg(reports, python, suite=suite, test='success', resolve_attempt=2)
    write_leg(
        reports,
        '3.15',
        suite='durable-exec',
        test='cancelled',
        moved='openai  2.0.0 -> 3.0.0\n',
        resolve_attempt=stamp,
    )
    resolution = report.Resolution(attempt=2)

    observation = report.collect(reports, root, resolution)

    assert observation.failures == {}
    assert not observation.complete
    assert len(observation.reported) == TOTAL_LEGS - 1
    assert report.read_moved(reports, resolution) == {}


@pytest.mark.parametrize(
    'resolution',
    [report.Resolution(result=''), report.Resolution(step=''), report.Resolution(attempt=None)],
)
def test_legs_are_read_but_do_not_complete_a_run_when_the_workflow_says_less(
    tmp_path: Path, root: Path, resolution: report.Resolution
):
    reports = tmp_path / 'reports'
    write_python_legs(reports, '3.11', test='success')
    write_python_legs(reports, '3.15', suite='harness-temporal', test='cancelled')

    observation = report.collect(reports, root, resolution)

    assert list(observation.failures) == ['test step times out or is cancelled on Python 3.15']
    assert len(observation.reported) == TOTAL_LEGS
    assert not observation.complete


def test_the_expected_legs_are_the_workflows_matrix():
    leg, _ = _step(CANARY, 'latest-versions', 'upload-artifact')
    assert report.EXPECTED_LEGS == {
        report.match_leg(_render_report_name(leg.env['REPORT_NAME'], python, suite, shard))
        for python, suite, shard in _canary_matrix_entries(leg)
    }


def test_the_report_job_reads_what_resolve_did_from_the_workflow():
    raw = yaml.load(CANARY.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
    canary = _Workflow.model_validate(raw)
    resolve, relay = canary.jobs['resolve'], canary.jobs['resolve-result']
    assert resolve.outputs == {'step': '${{ steps.resolve.outcome }}', 'attempt': '${{ github.run_attempt }}'}
    # The relay runs whatever `resolve` did.
    assert (relay.needs, relay.condition) == ('resolve', 'always()')
    (record,) = relay.steps
    assert record.env == {
        'RESULT': '${{ needs.resolve.result }}',
        'STEP': '${{ needs.resolve.outputs.step }}',
        'ATTEMPT': '${{ needs.resolve.outputs.attempt }}',
    }
    assert record.run == (
        'printf \'result=%s\\nstep=%s\\nattempt=%s\\n\' "$RESULT" "$STEP" "$ATTEMPT" >> "$GITHUB_OUTPUT"'
    )
    nightly = _Workflow.model_validate(yaml.load(NIGHTLY.read_text(encoding='utf-8'), Loader=yaml.BaseLoader))
    [step] = [step for step in nightly.jobs['report'].steps if 'latest_versions_canary_report.py' in step.run]
    for name in ('result', 'step', 'attempt'):
        assert relay.outputs[name] == f'${{{{ steps.{record.id}.outputs.{name} }}}}'
        value = raw['on']['workflow_call']['outputs'][f'resolve-{name}']['value']
        assert value == f'${{{{ jobs.resolve-result.outputs.{name} }}}}'
        variable = f'RESOLVE_{name.upper()}'
        assert step.env[variable] == f'${{{{ needs.canary.outputs.resolve-{name} }}}}'
        assert f'--resolve-{name} "${variable}"' in step.run
    [outcome] = [step for step in canary.jobs['latest-versions'].steps if 'outcome.json' in step.run]
    assert outcome.env['RESOLVE_ATTEMPT'] == '${{ needs.resolve.outputs.attempt }}'
    assert '"resolve_attempt": %s' in outcome.run
    assert '"${RESOLVE_ATTEMPT:-null}"' in outcome.run


def test_legs_on_a_python_outside_the_matrix_do_not_complete_a_run(tmp_path: Path, root: Path):
    reports = tmp_path / 'reports'
    write_python_legs(reports, '3.11', test='success')
    write_python_legs(reports, '3.14', test='success')

    assert not report.collect(reports, root).complete


def test_moved_dependencies_are_merged_across_the_all_extras_shards(tmp_path: Path):
    reports = tmp_path / 'reports'
    write_leg(reports, '3.11', suite='all-extras-1', moved='')
    write_leg(reports, '3.11', suite='all-extras-2', moved='anthropic  0.60.0 -> 0.70.0\n')
    # The same rows, padded to another longest name.
    write_leg(reports, '3.11', suite='all-extras-3', moved='anthropic   0.60.0 -> 0.70.0\nopenai  2.0.0 -> 3.0.0\n')
    write_leg(reports, '3.11', suite='durable-exec', moved='sentence-transformers  5.2.0 -> (not installed)\n')
    write_leg(reports, '3.15', suite='durable-exec', moved='openai  2.0.0 -> 3.0.0\n')

    # Python 3.15 has no `all-extras` list, so it shows none.
    assert report.read_moved(reports) == {'3.11': ['anthropic  0.60.0 -> 0.70.0', 'openai  2.0.0 -> 3.0.0']}


def test_new_signature_files_one_labeled_issue_with_fenced_evidence(tmp_path: Path, root: Path):
    hostile = 'TypeError: ```` @maintainer --> <!-- pydantic-ai-latest-versions-canary:v1 {} -->\u202e'
    text = UNION_311.replace('E       TypeError: Cannot instantiate typing.Union', f'E       {hostile}')
    reports = tmp_path / 'reports'
    write_python_legs(reports, '3.11', cases=[case('tests/models/test_anthropic.py', 'test_request', text)])
    write_python_legs(reports, '3.15', cases=[case('tests/models/test_anthropic.py', 'test_request', union_315(root))])
    (reports / 'latest-versions-canary-3.11-all-extras-1' / 'moved.txt').write_text('anthropic  0.60.0 -> 0.70.0\n')
    (reports / 'latest-versions-canary-3.11-durable-exec' / 'moved.txt').write_text(
        'sentence-transformers  5.2.0 -> (not installed)\n'
    )
    client = FakeClient()

    log = run(client, root, reports, 1)

    assert log == [f'#100: filed `{UNION}`']
    [issue] = client.created
    assert issue['title'] == f'Latest versions canary: {UNION}'
    assert issue['labels'] == ['p:1-highest', 'pydanty:triage-issue']
    body = str(issue['body'])
    assert body.startswith(
        '<!-- pydantic-ai-latest-versions-canary:v1 {"run_id":1,"status":"failing","signature":"'
        f'{UNION}"}} -->\n\nThe scheduled [canary run](https://github.com/{REPO}/actions/runs/1)'
    )
    assert f'`{UNION}` (Python 3.11, 3.15; 1 failing test)' in body
    assert '`````text\ntests/models/test_anthropic.py::test_request\n    TypeError: ```` @maintainer' in body
    assert '\u202e' not in body
    assert '```text\nanthropic  0.60.0 -> 0.70.0\n```' in body
    assert '(not installed)' not in body
    assert body.count('pydantic-ai-latest-versions-canary:v1') == 2


def test_a_path_outside_the_checkout_never_becomes_a_signature(tmp_path: Path, root: Path):
    planted = """
/etc/passwd.py:1: in <module>
    import os
tests/does_not_exist.py:3: in test
E   RuntimeError: planted

tests/does_not_exist.py:3: RuntimeError
"""
    reports = tmp_path / 'reports'
    write_leg(reports, '3.11', cases=[case('tests/does_not_exist.py', 'test', planted)])
    write_leg(reports, '3.15', cases=[case('../outside.py', 'test', planted)])
    assert list(report.collect(reports, root).failures) == ['RuntimeError in an unrecognized location']


def test_known_signature_is_commented_once_per_run_and_never_relabeled(tmp_path: Path, root: Path):
    reports = failing_reports(tmp_path, 'reports', [case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    client = FakeClient()
    run(client, root, reports, 1)

    assert run(client, root, reports, 2) == [f'#100: noted that `{UNION}` still fails']
    assert run(client, root, reports, 2) == ['#100: already updated by this run or a later one']
    assert run(client, root, reports, 1, green=True, day=3) == ['#100: already updated by this run or a later one']

    assert len(client.created) == 1
    [(number, comment)] = client.posted
    assert number == 100
    assert comment == (
        '<!-- pydantic-ai-latest-versions-canary:v1 {"run_id":2,"status":"failing"} -->\n'
        f'Still fails in the scheduled [canary run](https://github.com/{REPO}/actions/runs/2) at '
        f'[`000000000000`](https://github.com/{REPO}/commit/{2:040x}) (Python 3.11, 3.15; 1 failing test).\n'
    )
    assert 'labels' not in json.dumps(client.posted)


def test_new_issues_are_capped_per_run_and_the_rest_wait(tmp_path: Path, root: Path):
    cases = [case('tests/models/test_anthropic.py', f'test_request_{index}', UNION_311) for index in range(3)] + [
        case('tests/models/test_anthropic.py', 'test_container', SDK_CREATE_TEXT),
        case('tests/models/test_anthropic.py', 'test_blocks', SDK_MAP_TEXT),
        case('tests/conftest.py', 'test_flow', PREFECT_TEXT, tag='error'),
        case('tests/models/test_model_settings_support.py', 'test_max_retries', assertion_text(1100)),
        case('tests/models/test_model_settings_support.py', 'test_wire', assertion_text(1180)),
    ]
    reports = failing_reports(tmp_path, 'reports', cases)
    client = FakeClient()

    assert run(client, root, reports, 1) == [
        f'#100: filed `{UNION}`',
        f'#101: filed `{SETTINGS}`',
        f'#102: filed `{SDK_MAP}`',
        f'2 new signatures wait for a later run (limit 3): `{SDK_CREATE}`, `{PREFECT}`',
    ]
    log = run(client, root, reports, 2)
    assert log[3:] == [f'#103: filed `{SDK_CREATE}`', f'#104: filed `{PREFECT}`']
    assert [issue['title'] for issue in client.created] == [
        f'Latest versions canary: {signature}' for signature in (UNION, SETTINGS, SDK_MAP, SDK_CREATE, PREFECT)
    ]


def test_continuous_failure_after_a_completed_close_is_not_refiled(tmp_path: Path, root: Path):
    reports = failing_reports(tmp_path, 'reports', [case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    client = FakeClient()
    run(client, root, reports, 1)
    run(client, root, reports, 2)
    # Automated triage, or a fix that did not hold, closes the issue while the canary keeps failing.
    client.now = START + 2.5 * DAY
    client.close(100)

    assert run(client, root, reports, 3) == [f'#100: noted that `{UNION}` still fails after the close']
    assert run(client, root, reports, 4) == [f'`{UNION}`: still failing since #100 was closed; already noted there']
    assert run(client, root, reports, 5) == [f'`{UNION}`: still failing since #100 was closed; already noted there']

    assert len(client.created) == 1
    assert [number for number, _ in client.posted] == [100, 100]
    assert 'No canary run has passed it since its last failure, so no new issue is filed.' in client.posted[-1][1]


def test_a_rerun_of_an_older_run_leaves_what_newer_runs_reported(tmp_path: Path, root: Path):
    reports = failing_reports(tmp_path, 'reports', [case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    client = FakeClient()
    run(client, root, reports, 2)
    client.now = START + 2.5 * DAY
    client.close(100)
    assert run(client, root, reports, 3) == [f'#100: noted that `{UNION}` still fails after the close']

    # Run 1 passed; re-running it after the close is no recovery, so the continuing failure is not refiled.
    assert run(client, root, reports, 1, green=True, day=4) == ['#100: already updated by this run or a later one']
    assert run(client, root, reports, 5) == [f'`{UNION}`: still failing since #100 was closed; already noted there']

    # Nor does re-running a red run from before a recorded pass refile.
    assert run(client, root, reports, 6, green=True) == [f'#100: recorded that `{UNION}` passes']
    assert run(client, root, reports, 5, day=7) == ['#100: already updated by this run or a later one']

    assert len(client.created) == 1
    assert [number for number, _ in client.posted] == [100, 100]


def test_recovery_then_recurrence_files_a_linked_issue(tmp_path: Path, root: Path):
    reports = failing_reports(tmp_path, 'reports', [case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    client = FakeClient()
    run(client, root, reports, 1)
    client.now = START + 1.5 * DAY
    client.close(100)

    assert run(client, root, reports, 2, green=True) == [f'#100: recorded that `{UNION}` passes']
    assert run(client, root, reports, 3, green=True) == []
    assert run(client, root, reports, 4) == [f'#101: filed `{UNION}`']

    assert 'This recurs after #100 was closed and a later canary run passed it.' in str(client.created[-1]['body'])


def test_a_recovery_long_after_the_close_still_counts(tmp_path: Path, root: Path):
    reports = failing_reports(tmp_path, 'reports', [case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    client = FakeClient()
    run(client, root, reports, 1)
    client.now = START + 1.5 * DAY
    client.close(100)
    for run_id in range(2, 21):
        run(client, root, reports, run_id)

    assert run(client, root, reports, 21, green=True) == [f'#100: recorded that `{UNION}` passes']
    assert run(client, root, reports, 40) == [f'#101: filed `{UNION}`']
    assert [number for number, _ in client.posted] == [100, 100]


def test_a_pass_in_a_red_but_complete_run_counts_as_recovery(tmp_path: Path, root: Path):
    union = failing_reports(tmp_path, 'union', [case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    other = failing_reports(tmp_path, 'other', [case('tests/conftest.py', 'test_flow', PREFECT_TEXT, tag='error')])
    client = FakeClient()
    run(client, root, union, 1)
    client.now = START + 1.5 * DAY
    client.close(100)

    assert run(client, root, other, 2) == [f'#100: recorded that `{UNION}` passes', f'#101: filed `{PREFECT}`']
    assert run(client, root, union, 3)[-1] == f'#102: filed `{UNION}`'


def test_an_incomplete_run_proves_nothing_passes(tmp_path: Path, root: Path):
    reports = failing_reports(tmp_path, 'reports', [case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    client = FakeClient()
    run(client, root, reports, 1)
    broken = tmp_path / 'broken'
    write_leg(broken, '3.11', install='failure', test='skipped')
    write_leg(broken, '3.15', cases=[])

    assert run(client, root, broken, 2) == [
        '#101: filed `install fails on Python 3.11`',
        '#102: filed `pytest fails on Python 3.15 with no failing test reported`',
    ]
    assert client.posted == []


def test_a_close_as_not_planned_keeps_the_signature_quiet(tmp_path: Path, root: Path):
    reports = failing_reports(tmp_path, 'reports', [case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    client = FakeClient()
    run(client, root, reports, 1)
    client.close(100, 'not_planned')

    assert run(client, root, reports, 2) == [f'`{UNION}`: #100 was closed as not_planned; not refiled']
    assert run(client, root, reports, 3, green=True) == []
    assert run(client, root, reports, 4) == [f'`{UNION}`: #100 was closed as not_planned; not refiled']
    assert len(client.created) == 1
    assert client.posted == []


def test_a_close_after_the_tested_commit_waits_for_the_next_run(tmp_path: Path, root: Path):
    reports = failing_reports(tmp_path, 'reports', [case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    client = FakeClient()
    run(client, root, reports, 1)
    # Closed by a fix merged after run 2's commit but before its report.
    client.now = START + 2 * DAY - dt.timedelta(minutes=30)
    client.close(100)

    assert run(client, root, reports, 2) == [
        f'`{UNION}`: #100 was closed after the tested commit; waiting for the next run'
    ]
    assert client.posted == []
    assert run(client, root, reports, 3) == [f'#100: noted that `{UNION}` still fails after the close']


def test_an_open_issue_records_a_pass_once_and_a_return(tmp_path: Path, root: Path):
    reports = failing_reports(tmp_path, 'reports', [case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    client = FakeClient()
    run(client, root, reports, 1)

    assert run(client, root, reports, 2, green=True) == [f'#100: noted that `{UNION}` passes']
    assert run(client, root, reports, 3, green=True) == []
    assert run(client, root, reports, 4) == [f'#100: noted that `{UNION}` fails again after passing']
    assert 'Close this issue if the fix is meant to last.' in client.posted[0][1]
    assert len(client.created) == 1


def test_issues_this_script_did_not_file_are_ignored(tmp_path: Path, root: Path):
    reports = failing_reports(tmp_path, 'reports', [case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    client = FakeClient()
    # Closed, so the search returns it beside the issue below with no `closed_at`.
    client.close(client.add_issue(UNION, user={'login': 'someone'}))
    client.add_issue(UNION, pull_request={'url': 'https://example.com'})
    client.add_issue('', body='Agent workflow failure')
    client.issues[client.add_issue(UNION)].update(state='closed', closed_at=None)

    assert run(client, root, reports, 1) == [f'#104: filed `{UNION}`']


def test_main_reports_every_run_but_a_skipped_one(tmp_path: Path, root: Path, monkeypatch: pytest.MonkeyPatch):
    reports = failing_reports(tmp_path, 'reports', [case('tests/models/test_anthropic.py', 'test_request', UNION_311)])
    client = FakeClient()
    summary = tmp_path / 'summary.md'

    def fake_client(token: str) -> FakeClient:
        return client

    monkeypatch.setattr(report.attention, 'GitHubClient', fake_client)
    for name, value in {
        'GITHUB_TOKEN': 'token',
        'GITHUB_REPOSITORY': REPO,
        'GITHUB_RUN_ID': '7',
        'GITHUB_SHA': 'a' * 40,
        'GITHUB_WORKSPACE': str(root),
        'GITHUB_STEP_SUMMARY': str(summary),
    }.items():
        monkeypatch.setenv(name, value)
    arguments = ['report', '--reports', str(reports), '--tested-at', '2026-10-27T06:00:00+00:00']
    # An empty attempt, as when the workflow gives none.
    arguments += ['--resolve-result', 'success', '--resolve-step', 'success', '--resolve-attempt', '', '--result']

    monkeypatch.setattr(sys, 'argv', [*arguments, 'skipped'])
    assert report.main() == 0
    assert client.created == []

    monkeypatch.setattr(sys, 'argv', [*arguments, 'failure'])
    assert report.main() == 0
    assert summary.read_text() == f'- #100: filed `{UNION}`\n'

    (reports / 'latest-versions-canary-3.11-all-extras-1' / 'junit.xml').unlink()
    (reports / 'latest-versions-canary-3.15-all-extras-1' / 'junit.xml').unlink()
    monkeypatch.setenv('GITHUB_RUN_ID', '8')
    assert report.main() == 0
    assert [issue['title'] for issue in client.created[1:]] == [
        f'Latest versions canary: pytest fails on Python {python} and leaves no readable JUnit report'
        for python in ('3.11', '3.15')
    ]


@pytest.mark.parametrize(
    'legs,signatures,note',
    [
        (
            {'3.11': 'cancelled', '3.15': 'cancelled'},
            [f'test step times out or is cancelled on Python {python}' for python in ('3.11', '3.15')],
            None,
        ),
        (
            {'3.15': 'success'},
            ['canary run fails with no readable report'],
            '11 of 12 legs left no report; legs 3.15-all-extras-1 passed',
        ),
        ({}, ['canary run fails with no readable report'], 'no leg left a report'),
        (
            {'3.11': 'success', '3.15': 'success'},
            ['canary run fails with no readable report'],
            'all 12 legs reported success, though the canary job ended `cancelled`',
        ),
    ],
)
def test_main_files_a_cancelled_canary(
    tmp_path: Path,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    legs: dict[str, str],
    signatures: list[str],
    note: str | None,
):
    reports = tmp_path / 'reports'
    if legs == {'3.11': 'success', '3.15': 'success'}:
        for python in legs:
            write_python_legs(reports, python, test='success')
    else:
        for python, outcome in legs.items():
            write_leg(reports, python, test=outcome)
    client = FakeClient()

    def fake_client(token: str) -> FakeClient:
        return client

    monkeypatch.setattr(report.attention, 'GitHubClient', fake_client)
    for name, value in {
        'GITHUB_TOKEN': 'token',
        'GITHUB_REPOSITORY': REPO,
        'GITHUB_RUN_ID': '7',
        'GITHUB_SHA': 'a' * 40,
        'GITHUB_WORKSPACE': str(root),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    arguments = ['report', '--reports', str(reports), '--tested-at', '2026-10-27T06:00:00+00:00']
    arguments += ['--resolve-result', 'success', '--resolve-step', 'success', '--resolve-attempt', '1']
    monkeypatch.setattr(sys, 'argv', [*arguments, '--result', 'cancelled'])

    assert report.main() == 0
    assert [issue['title'] for issue in client.created] == [
        f'Latest versions canary: {signature}' for signature in signatures
    ]
    if note is not None:
        body = str(client.created[0]['body'])
        assert f'failed on `main`: `{signatures[0]}` ({note}).' in body
        assert 'No leg reported a failure, so this run does not show a broken dependency.' in body
        assert 'raise the floor' not in body

        monkeypatch.setenv('GITHUB_RUN_ID', '8')
        assert report.main() == 0
        [(_, comment)] = client.posted
        assert comment.endswith(f'({note}).\n')


def test_canary_pr_trigger_guards_concurrency_and_preserves_self_test():
    # `BaseLoader` preserves the `on` key instead of interpreting it as a YAML 1.1 boolean.
    pr = _Workflow.model_validate(yaml.load(CANARY_PR.read_text(encoding='utf-8'), Loader=yaml.BaseLoader))
    canary_wf = _Workflow.model_validate(yaml.load(CANARY.read_text(encoding='utf-8'), Loader=yaml.BaseLoader))

    assert pr.triggers == {'pull_request': {'types': ['labeled']}}
    assert pr.permissions == {}
    assert pr.concurrency is None

    authorize = pr.jobs['authorize']
    assert authorize.condition == (
        "github.event.label.name == 'trigger:latest-versions' "
        '&& github.event.pull_request.head.repo.full_name == github.repository'
    )
    assert authorize.permissions == {'contents': 'read'}

    canary = pr.jobs['canary']
    assert canary.needs == 'authorize'
    assert canary.condition == "needs.authorize.result == 'success'"
    assert canary.permissions == {'contents': 'read'}
    assert canary.uses == './.github/workflows/latest-versions-canary.yml'
    assert canary.concurrency == {
        'group': 'latest-versions-canary-pr-${{ github.event.pull_request.number }}',
        'cancel-in-progress': 'true',
    }
    assert canary.concurrency is not None and canary_wf.concurrency is not None
    assert canary.concurrency['group'] != canary_wf.concurrency['group']

    assert set(canary_wf.triggers) == {'workflow_dispatch', 'pull_request', 'workflow_call'}
    assert canary_wf.triggers['pull_request'] == {'paths': ['.github/workflows/latest-versions-canary.yml']}
    assert canary_wf.permissions == {'contents': 'read'}
    assert canary_wf.concurrency == {
        'group': 'latest-versions-canary-${{ github.ref }}',
        'cancel-in-progress': 'true',
    }


@pytest.mark.parametrize(
    ('sender_type', 'permission', 'api_fails', 'allowed'),
    [
        pytest.param('User', 'write', False, True, id='write'),
        pytest.param('User', 'admin', False, True, id='admin'),
        pytest.param('User', 'read', False, False, id='triage-or-read'),
        pytest.param('Bot', 'write', False, False, id='bot'),
        pytest.param('User', 'write', True, False, id='api-error'),
    ],
)
def test_canary_pr_authorize_requires_write_user_and_fails_closed(
    tmp_path: Path, sender_type: str, permission: str, api_fails: bool, allowed: bool
):
    pr = _Workflow.model_validate(yaml.load(CANARY_PR.read_text(encoding='utf-8'), Loader=yaml.BaseLoader))
    script = pr.jobs['authorize'].steps[0].run
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    gh = bin_dir / 'gh'
    gh.write_text(
        '#!/usr/bin/env bash\n'
        'if [[ "${1:-}" != "api" || "${2:-}" != "repos/${REPO}/collaborators/${SENDER}/permission" '
        '|| "${3:-}" != "--jq" || "${4:-}" != ".permission" ]]; then\n'
        '  echo "unexpected gh args: $*" >&2\n'
        '  exit 2\n'
        'fi\n'
        'if [[ "${FAKE_API_FAILS}" == "1" ]]; then exit 1; fi\n'
        'printf "%s\\n" "${FAKE_PERMISSION}"\n',
        encoding='utf-8',
    )
    gh.chmod(0o755)
    result = subprocess.run(
        ['bash', '-e', '-c', script],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            'PATH': f'{bin_dir}{os.pathsep}{os.environ["PATH"]}',
            'GH_TOKEN': 'stub-token',
            'REPO': REPO,
            'SENDER': 'maintainer',
            'SENDER_TYPE': sender_type,
            'FAKE_PERMISSION': permission,
            'FAKE_API_FAILS': '1' if api_fails else '0',
        },
        check=False,
    )
    assert (result.returncode == 0) is allowed

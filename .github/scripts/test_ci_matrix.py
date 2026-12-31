"""Pull requests and merge groups test one Python version; `main` (every two hours) and tags test all of them.

The one exception is `test-python-3-13`, which runs the tests that need an older Python. Pull requests and
merge groups run the same legs: if the merge queue collected coverage the pull request did not, a
`pragma: no cover` line only it reaches would fail `strict-no-cover` in the queue, and a line only it covers
would fail the pull request's gate.

These tests expand every matrix for each event from `ci.yml` itself and evaluate the job-level `env`
expressions per leg, so a check placed on a version pull requests skip fails here.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Mapping
from functools import cache
from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter, ValidationError

WORKFLOW = Path(__file__).parents[1] / 'workflows' / 'ci.yml'
EXAMPLES_NIGHTLY = WORKFLOW.with_name('examples-nightly.yml')

# Job-level env vars that put a check on specific legs; each such leg must run on a pull request.
LANE_VARS = (
    'COLLECT_COVERAGE',
    'BLOCKBUSTER_ENABLED',
    'PYTEST_TEST_BUDGET_SECONDS',
    'PYTEST_COLLECT_BUDGET_SECONDS',
    'TYPECHECK_EXAMPLES',
    'DURABLE_EXEC_MANIFEST_FRESHNESS',
)
REDUCED_JOBS = ('test', 'test-all-extras', 'test-durable-exec', 'test-lowest-versions', 'test-examples')
PULL_REQUEST_PYTHON = '3.14'
PYTHONS = ('3.11', '3.12', '3.13', '3.14', '3.15')
# The `classify` outputs of each route a change can take through the test jobs: the full one, and the narrower
# ones for a change confined to `pydantic-ai-harness` (and `pydantic-ai-pax`) or to `pydantic-ai-pax`.
ROUTES = {
    'full': {'clai2_only': 'false', 'harness_only': 'false'},
    'harness_only': {'clai2_only': 'false', 'harness_only': 'true'},
    'clai2_only': {'clai2_only': 'true', 'harness_only': 'false'},
}

Leg = dict[str, object]


_MAPPING: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])
_TOP_LEVEL: TypeAdapter[dict[str | bool, object]] = TypeAdapter(dict[str | bool, object])
_LIST: TypeAdapter[list[object]] = TypeAdapter(list[object])


def _maybe_mapping(value: object) -> dict[str, object] | None:
    try:
        return _MAPPING.validate_python(value)
    except ValidationError:
        return None


def _mapping(value: object) -> dict[str, object]:
    return _MAPPING.validate_python(value)


def _list(value: object) -> list[object]:
    return _LIST.validate_python(value)


@cache
def _workflow(path: Path = WORKFLOW) -> dict[str, object]:
    loaded = _TOP_LEVEL.validate_python(yaml.safe_load(path.read_text(encoding='utf-8')))
    # PyYAML reads the bare `on` key as the boolean `True`.
    return {'on' if key is True else str(key): value for key, value in loaded.items()}


def _job(name: str) -> dict[str, object]:
    return _mapping(_mapping(_workflow()['jobs'])[name])


# --- A small evaluator for the GitHub Actions expressions these jobs use ----------------------------------------------

_TOKEN = re.compile(
    r"\s*(?:(?P<str>'(?:[^']|'')*')|(?P<num>\d+(?:\.\d+)?)|(?P<op>==|!=|&&|\|\||[()!,])|(?P<name>[A-Za-z_][\w.-]*))"
)


class _Expression:
    def __init__(self, source: str, context: Mapping[str, object]):
        self.tokens: list[tuple[str, str]] = []
        position = 0
        source = source.strip()
        while position < len(source):
            match = _TOKEN.match(source, position)
            assert match is not None and match.lastgroup is not None, f'cannot parse {source[position:]!r}'
            self.tokens.append((match.lastgroup, match.group(match.lastgroup)))
            position = match.end()
        self.position = 0
        self.context = context

    def evaluate(self) -> object:
        value = self._or()
        assert self.position == len(self.tokens), self.tokens[self.position :]
        return value

    def _peek(self) -> str | None:
        return self.tokens[self.position][1] if self.position < len(self.tokens) else None

    def _take(self) -> tuple[str, str]:
        token = self.tokens[self.position]
        self.position += 1
        return token

    def _or(self) -> object:
        value = self._and()
        while self._peek() == '||':
            self._take()
            right = self._and()
            value = value if _truthy(value) else right
        return value

    def _and(self) -> object:
        value = self._comparison()
        while self._peek() == '&&':
            self._take()
            right = self._comparison()
            value = right if _truthy(value) else value
        return value

    def _comparison(self) -> object:
        value = self._unary()
        while (operator := self._peek()) in ('==', '!='):
            self._take()
            equal = _equal(value, self._unary())
            value = equal if operator == '==' else not equal
        return value

    def _unary(self) -> object:
        if self._peek() == '!':
            self._take()
            return not _truthy(self._unary())
        return self._primary()

    def _primary(self) -> object:
        kind, text = self._take()
        if text == '(':
            value = self._or()
            assert self._take()[1] == ')'
            return value
        if kind == 'str':
            return text[1:-1].replace("''", "'")
        if kind == 'num':
            return float(text)
        assert kind == 'name', text
        if text in ('true', 'false'):
            return text == 'true'
        if text == 'null':
            return None
        if self._peek() == '(':
            self._take()
            arguments: list[object] = []
            while self._peek() != ')':
                arguments.append(self._or())
                if self._peek() == ',':
                    self._take()
            self._take()
            return _call(text, arguments)
        return _lookup(self.context, text)


def _truthy(value: object) -> bool:
    return value not in (False, None, 0, '')


def _equal(left: object, right: object) -> bool:
    if isinstance(left, str) and isinstance(right, str):
        return left.lower() == right.lower()
    if isinstance(left, (int, float)) and isinstance(right, str):
        return float(left) == float(right)
    if isinstance(left, str) and isinstance(right, (int, float)):
        return float(left) == float(right)
    return left == right


def _call(name: str, arguments: list[object]) -> object:
    if name == 'fromJSON':
        (argument,) = arguments
        assert isinstance(argument, str)
        return json.loads(argument)
    if name == 'format':
        template, *values = arguments
        assert isinstance(template, str)
        return template.format(*map(_text, values))
    raise AssertionError(f'unsupported function {name}()')


def _lookup(context: Mapping[str, object], path: str) -> object:
    root, *parts = path.split('.')
    # An unmodeled context would read as empty, and a guard reading it would pass without checking anything.
    assert root in context, f'{path} reads a context these tests do not model'
    value: object = context[root]
    for part in parts:
        mapping = _maybe_mapping(value)
        if mapping is None:
            return None
        value = mapping.get(part)
    return value


def _render(value: object, context: Mapping[str, object]) -> object:
    """Evaluate a YAML value as Actions would: a lone `${{ }}` keeps its type, embedded ones become text."""
    if not isinstance(value, str) or '${{' not in value:
        return value
    whole = re.fullmatch(r'\s*\$\{\{(.*)\}\}\s*', value, re.DOTALL)
    if whole and '${{' not in whole.group(1):
        return _Expression(whole.group(1), context).evaluate()
    return re.sub(
        r'\$\{\{(.*?)\}\}', lambda m: _text(_Expression(m.group(1), context).evaluate()), value, flags=re.DOTALL
    )


def _text(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return '' if value is None else str(value)


# --- Matrix expansion -------------------------------------------------------------------------------------------------


def _matches(leg: Leg, pattern: Mapping[str, object]) -> bool:
    for key, expected in pattern.items():
        actual = leg.get(key)
        if (expected_mapping := _maybe_mapping(expected)) is not None:
            actual_mapping = _maybe_mapping(actual)
            if actual_mapping is None or not _matches(actual_mapping, expected_mapping):
                return False
        # Actions compares typed values: a boolean `true` leg doesn't match an `exclude` entry's string `"true"`.
        elif type(actual) is not type(expected) or actual != expected:
            return False
    return True


def _context(event_name: str, route: str) -> dict[str, object]:
    """The `github` and `needs` contexts a test job's expressions see for an event on a route."""
    return {'github': {'event_name': event_name}, 'needs': {'classify': {'outputs': ROUTES[route]}}}


def _expand(job_name: str, event_name: str, route: str = 'full') -> list[Leg]:
    """The legs of a job's matrix, following GitHub's product, then `exclude`, then `include` order."""
    context = _context(event_name, route)
    matrix = _mapping(_mapping(_job(job_name)['strategy'])['matrix'])
    excludes = [_mapping(entry) for entry in _list(matrix.pop('exclude', []))]
    includes = [_mapping(entry) for entry in _values(matrix.pop('include', []), context)]
    dimensions = {key: _values(values, context) for key, values in matrix.items()}
    legs: list[Leg] = [dict(zip(dimensions, values)) for values in itertools.product(*dimensions.values())]
    legs = [leg for leg in legs if not any(_matches(leg, entry) for entry in excludes)]
    for entry in includes:
        extendable = [
            leg for leg in legs if all(key not in dimensions or _matches(leg, {key: entry[key]}) for key in entry)
        ]
        if extendable:
            for leg in extendable:
                leg.update(entry)
        else:
            legs.append(dict(entry))
    return legs


def _values(values: object, context: Mapping[str, object]) -> list[object]:
    """A matrix list, given either as a YAML list of (possibly templated) values or as one expression."""
    if isinstance(values, str):
        return _list(_render(values, context))
    return [_render(value, context) for value in _list(values)]


def _identity(leg: Leg) -> str:
    return json.dumps(
        {key: value if _maybe_mapping(value) is not None else _text(value) for key, value in leg.items()},
        sort_keys=True,
        default=str,
    )


def _lane_values(job_name: str, leg: Leg, event_name: str, route: str) -> dict[str, str]:
    env = _mapping(_job(job_name).get('env', {}))
    context = {**_context(event_name, route), 'matrix': leg}
    return {
        name: value
        for name in LANE_VARS
        if name in env and (value := _text(_render(env[name], context))) not in ('', 'false')
    }


# --- Tests ------------------------------------------------------------------------------------------------------------


def test_ci_runs_on_the_merge_queue_without_cancelling_it():
    workflow = _workflow()
    triggers = _mapping(workflow['on'])
    assert _mapping(triggers['merge_group'])['types'] == ['checks_requested']

    cancel_in_progress = _mapping(workflow['concurrency'])['cancel-in-progress']
    for event_name, cancels in (('pull_request', True), ('merge_group', False), ('schedule', False)):
        assert _render(cancel_in_progress, {'github': {'event_name': event_name}}) is cancels


def test_jobs_sharing_the_all_extras_cache_run_on_the_image_that_saves_it():
    """setup-uv keys the cache by the runner's OS: a restoring job on another image misses it every time.

    Then it downloads the whole environment, which can outlast `test-examples`'s 10-minute limit and, in a
    merge group, cancel the run.
    """
    jobs = {
        name: _mapping(job)
        for path in (WORKFLOW, EXAMPLES_NIGHTLY)
        for name, job in _mapping(_workflow(path)['jobs']).items()
    }
    sharing = {
        name
        for name, job in jobs.items()
        for step in _list(job.get('steps', []))
        if _mapping(_mapping(step).get('with') or {}).get('cache-suffix') == 'all-extras'
    }
    assert {'test-all-extras', 'test-examples', 'quality', 'workflow-checks', 'import-examples'} <= sharing
    assert {name: jobs[name]['runs-on'] for name in sharing} == {
        name: jobs['test-all-extras']['runs-on'] for name in sharing
    }


def test_merge_groups_stop_a_matrix_at_its_first_failed_leg():
    """A merge group's `cancel-after-` job acts once the whole matrix has finished, so its legs must fail fast."""
    jobs = _mapping(_workflow()['jobs'])
    matrix_jobs = [name for name in jobs if 'strategy' in _mapping(jobs[name])]
    assert matrix_jobs
    for name in matrix_jobs:
        fail_fast = _mapping(_mapping(jobs[name])['strategy'])['fail-fast']
        for event_name, stops in (('merge_group', True), ('pull_request', False), ('schedule', False)):
            assert _render(fail_fast, {'github': {'event_name': event_name}}) is stops, (name, event_name)


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('job_name', REDUCED_JOBS)
def test_pull_requests_run_a_subset_of_the_full_matrix(job_name: str, route: str):
    full = {_identity(leg) for leg in _expand(job_name, 'schedule', route)}
    reduced = {_identity(leg) for leg in _expand(job_name, 'pull_request', route)}

    assert reduced < full
    assert {_identity(leg) for leg in _expand(job_name, 'merge_group', route)} == reduced
    # A tag, the one push that starts this workflow.
    assert {_identity(leg) for leg in _expand(job_name, 'push', route)} == full


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('job_name', REDUCED_JOBS)
def test_pull_requests_keep_every_leg_that_carries_a_check(job_name: str, route: str):
    reduced = {_identity(leg) for leg in _expand(job_name, 'pull_request', route)}
    for leg in _expand(job_name, 'schedule', route):
        if lanes := _lane_values(job_name, leg, 'schedule', route):
            assert _identity(leg) in reduced, f'{job_name} {leg} sets {lanes} but a pull request skips it'


def test_pull_requests_and_merge_groups_test_one_python():
    for name, job in _mapping(_workflow()['jobs']).items():
        matrix = _mapping(_mapping(_mapping(job).get('strategy', {})).get('matrix', {}))
        if 'python-version' not in matrix:
            continue
        for event_name, route in itertools.product(('pull_request', 'merge_group'), ROUTES):
            assert {_text(leg['python-version']) for leg in _expand(name, event_name, route)} <= {PULL_REQUEST_PYTHON}
    assert {_text(leg['python-version']) for leg in _expand('test', 'schedule')} == set(PYTHONS)


def test_coverage_is_reported_on_the_python_that_measured_it():
    """An older Python counts bare annotations as statements, which Python 3.14 never executes."""
    measured = {leg['python-version'] for leg in _expand('test-all-extras', 'pull_request')}
    steps = [_mapping(step) for step in _list(_job('coverage')['steps'])]
    reported = {
        _mapping(step['with'])['python-version'] for step in steps if step.get('uses') == '$/.github/actions/setup-uv'
    }
    assert reported == measured == {'3.14'}


def test_python_3_13_job_runs_every_test_that_needs_it():
    """A test only Python 3.13 can run is untested, and uncovered, on pull requests unless this job lists it."""
    root = WORKFLOW.parents[2]
    (step,) = [
        step for step in map(_mapping, _list(_job('test-python-3-13')['steps'])) if step.get('name') == 'run tests'
    ]
    run = str(step['run'])
    skipped = {
        path.relative_to(root).as_posix()
        for path in (root / 'tests').rglob('test_*.py')
        if re.search(
            r'skipif\(sys\.version_info >= \(3, 14\)|skipif\(not (?:voyageai|sentence_transformers)_installed'
            r"|importorskip\('(?:voyageai|sentence_transformers)'",
            path.read_text(encoding='utf-8'),
        )
    }
    assert {'tests/test_embeddings.py', 'tests/test_utils.py', 'tests/evals/test_utils.py'} <= skipped
    assert {path for path in skipped if path not in run} == set()
    # `tests/test_examples.py -k embeddings` selects the examples by their file's name.
    capped = {
        path.relative_to(root).as_posix()
        for directory in ('docs', 'pydantic_ai_slim/pydantic_ai', 'src')
        for path in (root / directory).rglob('*')
        if path.suffix in ('.md', '.py') and 'max_py="3.13"' in path.read_text(encoding='utf-8')
    }
    assert capped and all('embeddings' in path for path in capped), capped
    assert 'tests/test_examples.py -k embeddings' in run


def _all_extras_splits(version: str, route: str) -> int:
    """The shards `test-all-extras` splits a Python version's tests into on a route."""
    if route == 'harness_only':
        return 4
    return {'3.11': 7, '3.12': 7, '3.14': 8}.get(version, 6)


def _all_extras_test_paths(route: str, shard: object) -> str:
    if route != 'harness_only':
        return ''
    if shard != 1:
        return 'tests/harness tests/pax'
    # The root tests that read the Harness source or skills, which no other job on this route runs (#18929).
    return (
        'tests/harness tests/pax tests/test_role_sites.py tests/test_no_direct_model_calls.py '
        'tests/test_capability_decides_from_the_record.py tests/test_egress_guard.py '
        'tests/test_skill_references.py'
    )


@pytest.mark.parametrize('event_name', ('pull_request', 'merge_group', 'schedule'))
@pytest.mark.parametrize('route', ('full', 'harness_only'))
def test_all_extras_shards_match_the_partition(event_name: str, route: str):
    job = _job('test-all-extras')
    env = _mapping(job['env'])
    versions = PYTHONS if event_name == 'schedule' else (PULL_REQUEST_PYTHON,)
    expected: set[tuple[str, int]] = {
        (version, shard) for version in versions for shard in range(1, _all_extras_splits(version, route) + 1)
    }
    legs = _expand('test-all-extras', event_name, route)
    assert len(legs) == len(expected)
    assert {(leg['python-version'], leg['shard']) for leg in legs} == expected
    assert job['timeout-minutes'] == 30
    for leg in legs:
        version = _text(leg['python-version'])
        splits = _all_extras_splits(version, route)
        context = {**_context(event_name, route), 'matrix': leg}
        assert _render(env['SPLITS'], context) == splits
        assert _render(env['SHARD'], context) == leg['shard']
        assert _render(job['name'], context) == f'test on {version} (all-extras, shard {leg["shard"]}/{splits})'
        assert _render(env['COLLECT_COVERAGE'], context) is (version == '3.14')
        test_paths = _render(env['TEST_PATHS'], context)
        assert test_paths == _all_extras_test_paths(route, leg['shard'])
        # A missing path fails the shard with pytest's 'file or directory not found'.
        assert all((WORKFLOW.parents[2] / path).exists() for path in _text(test_paths).split())
        step_context = {**context, 'env': {'COLLECT_COVERAGE': _text(_render(env['COLLECT_COVERAGE'], context))}}
        for step in map(_mapping, _list(job['steps'])):
            if step.get('name') in ('combine coverage files', 'store coverage files'):
                assert _Expression(str(step['if']), step_context).evaluate() is (version == '3.14')


def test_every_dependency_resolution_runs_on_a_pull_request():
    resolutions = {_text(leg['resolution']) for leg in _expand('test-durable-exec', 'pull_request')}
    assert resolutions == {'locked', 'lowest'}
    assert _expand('test-lowest-versions', 'pull_request')


@pytest.mark.parametrize('event_name', ('pull_request', 'merge_group', 'schedule'))
@pytest.mark.parametrize('route', ('full', 'harness_only'))
def test_lowest_versions_shards_match_the_partition(event_name: str, route: str):
    """A leg missing from the matrix would leave its shard's modules untested."""
    job = _job('test-lowest-versions')
    env = _mapping(job['env'])
    splits = env['SPLITS']
    assert isinstance(splits, int)
    versions = PYTHONS[:-1] if event_name == 'schedule' else (PULL_REQUEST_PYTHON,)
    legs = _expand('test-lowest-versions', event_name, route)
    assert [(leg['python-version'], leg['shard']) for leg in legs] == [
        (version, shard) for version in versions for shard in range(1, splits + 1)
    ]
    for leg in legs:
        context = {**_context(event_name, route), 'matrix': leg}
        assert _render(env['SHARD'], context) == leg['shard']
        expected = f'test on {leg["python-version"]} (lowest-versions, shard {leg["shard"]}/{splits})'
        assert _render(job['name'], context) == expected


def test_render_local_runtime_job_opts_into_its_tests():
    """Without the variable the module's tests skip, so the job would pass without running them."""
    step = _mapping(_list(_job('test-render-local-runtime')['steps'])[-1])
    module = 'tests/harness/render/test_local_runtime_live.py'
    assert module in str(step['run'])
    assert (WORKFLOW.parents[2] / module).exists()
    assert _mapping(step['env'])['PYDANTIC_AI_HARNESS_RENDER_LOCAL_RUNTIME'] == '1'


@pytest.mark.parametrize('event_name', ('pull_request', 'merge_group', 'schedule'))
def test_durable_exec_runs_each_suite_in_its_own_leg(event_name: str):
    def suites(route: str) -> dict[tuple[str, str], set[str]]:
        legs: dict[tuple[str, str], set[str]] = {}
        for leg in _expand('test-durable-exec', event_name, route):
            legs.setdefault((_text(leg['python-version']), _text(leg['resolution'])), set()).add(_text(leg['suite']))
        return legs

    full = suites('full')
    assert all(legs == {'durable-exec', 'harness-temporal'} for legs in full.values())
    if event_name == 'schedule':
        return  # `classify` narrows the route of a pull request only.
    # A `pydantic-ai-harness`-only change keeps every harness leg, and of `tests/durable_exec` only the
    # leg that runs the contract manifest freshness test.
    assert suites('harness_only') == {
        key: {'durable-exec', 'harness-temporal'} if key == ('3.14', 'locked') else {'harness-temporal'} for key in full
    }


@pytest.mark.parametrize('event_name', ('pull_request', 'merge_group', 'schedule'))
@pytest.mark.parametrize('route', ('full', 'harness_only'))
def test_durable_exec_shards_its_slow_coverage_legs(event_name: str, route: str):
    job = _job('test-durable-exec')
    env = _mapping(job['env'])
    legs = _expand('test-durable-exec', event_name, route)
    sharded: set[tuple[str, str]] = {('3.14', 'locked'), ('3.14', 'lowest')} if route == 'full' else set()
    assert {
        (_text(leg['python-version']), _text(leg['resolution']))
        for leg in legs
        if leg.get('shard') == 2 and leg['suite'] == 'durable-exec'
    } == sharded
    for leg in legs:
        key = (_text(leg['python-version']), _text(leg['resolution']))
        splits = 2 if leg['suite'] == 'durable-exec' and key in sharded else 1
        context = {**_context(event_name, route), 'matrix': leg}
        assert _render(env['SPLITS'], context) == splits
        assert leg.get('shard', 1) in range(1, splits + 1)
        suffix = f', shard {leg["shard"]}/2' if splits == 2 else ''
        assert _render(job['name'], context) == f'test {leg["suite"]} on {key[0]} ({key[1]}{suffix})'


def test_durable_exec_suite_selects_its_tests():
    """Each `suite` leg runs its own pytest selection, so neither leg passes without running its tests."""
    (step,) = [
        step for step in map(_mapping, _list(_job('test-durable-exec')['steps'])) if step.get('name') == 'run tests'
    ]
    assert _mapping(step['env'])['SUITE'] == '${{ matrix.suite }}'
    script = '\n'.join(line for line in str(step['run']).splitlines() if not line.lstrip().startswith('#'))
    harness, durable = script.split('if [[ "$SUITE" == "harness-temporal" ]]; then\n', 1)[1].split('\nelif ', 1)
    assert '-m temporal' in harness and 'tests/durable_exec' not in harness
    assert 'tests/durable_exec' in durable and '-m temporal' not in durable


# Steps that add coverage, or report to the author of the pull request.
PULL_REQUEST_STEP_COMMANDS = ('coverage run', 'shard_durations.py report')


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('job_name', REDUCED_JOBS)
def test_pull_requests_keep_every_leg_a_coverage_or_report_step_runs_on(job_name: str, route: str):
    reduced = {_identity(leg) for leg in _expand(job_name, 'pull_request', route)}
    for step in map(_mapping, _list(_job(job_name)['steps'])):
        condition, run = step.get('if'), step.get('run')
        if not isinstance(run, str):
            continue
        if condition is None:
            if 'coverage run' in run and 'COLLECT_COVERAGE' not in run:
                raise AssertionError(
                    f'{job_name}: {step.get("name")!r} runs `coverage run` without gating on `COLLECT_COVERAGE`'
                )
            continue
        if not isinstance(condition, str):
            continue
        if 'matrix.' not in condition or not any(command in run for command in PULL_REQUEST_STEP_COMMANDS):
            continue
        condition = re.sub(r'^\s*\$\{\{(.*)\}\}\s*$', r'\1', condition, flags=re.DOTALL)
        condition = re.sub(r'^\s*!cancelled\(\)\s*&&', '', condition)
        for leg in _expand(job_name, 'schedule', route):
            if _truthy(_Expression(condition, {**_context('schedule', route), 'matrix': leg}).evaluate()):
                assert _identity(leg) in reduced, f'{job_name}: {step.get("name")!r} runs on {leg}, which a PR skips'


# --- Skipping a tested commit -----------------------------------------------------------------------------------------


def test_check_allows_every_skip_only_on_a_tested_commit():
    jobs = _mapping(_workflow()['jobs'])
    (step,) = [
        step for step in map(_mapping, _list(_job('check')['steps'])) if 'allowed-skips' in _mapping(step['with'])
    ]

    def allowed_skips(already_tested: str) -> set[str]:
        outputs = {**ROUTES['full'], 'content_only': 'false', 'docs_changed': 'false', 'already_tested': already_tested}
        context = {'github': {'ref_type': 'branch'}, 'needs': {'classify': {'outputs': outputs}}}
        return set(_text(_render(_mapping(step['with'])['allowed-skips'], context)).split(','))

    gated = {name for name, job in jobs.items() if 'outputs.already_tested' in str(_mapping(job).get('if', ''))}
    # These skip with `harness-integration-changes`, whose outputs are then empty.
    dependents = {name for name, job in jobs.items() if _mapping(job).get('needs') == ['harness-integration-changes']}
    # `docs-only` and `content-checks` run for changes only a pull request is classified as having.
    assert allowed_skips('true') == (gated - {'report-main-run'}) | dependents | {'docs-only', 'content-checks'}
    for job_name in gated:
        assert "needs.classify.outputs.already_tested != 'true'" in str(_job(job_name)['if'])
    assert not {'quality', 'workflow-checks', 'coverage', 'test', 'test-all-extras'} & allowed_skips('')
    assert not {'classify', 'test-durations-baseline'} & gated

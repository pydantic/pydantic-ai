"""Pull requests run a subset of the CI test matrix; the merge queue, `main` and tags run all of it.

A pull request that carries neither `ci:full` nor `douwebot` runs a fast tier of that subset: only the Python
3.13 legs, and none of the jobs in `FAST_SKIPPED_JOBS`. The `fast` matrix dimension and the jobs' `if` conditions
select it, and `check` allows exactly those skips.

Each test job's matrix carries a single-value `pull_request` dimension whose `exclude` entries drop the
legs a pull request skips. Those legs may only repeat what another leg already checks: a leg that collects
coverage, detects blocking calls or enforces the per-test budget has to run on the pull request too. For
coverage that is a correctness requirement, not a preference: if the merge queue collected coverage the pull
request did not, a `pragma: no cover` line only it reaches would fail `strict-no-cover` in the queue, and a
line only it covers would fail the pull request's gate.

These tests expand every matrix for both events from `ci.yml` itself and evaluate the job-level `env`
expressions per leg, so a new coverage leg on a skipped version fails here rather than in the merge queue.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter, ValidationError

WORKFLOW = Path(__file__).parents[1] / 'workflows' / 'ci.yml'

# Job-level env vars that put a check on specific legs; each such leg must run on a pull request.
LANE_VARS = (
    'COLLECT_COVERAGE',
    'BLOCKBUSTER_ENABLED',
    'PYTEST_TEST_BUDGET_SECONDS',
    'PYTEST_COLLECT_BUDGET_SECONDS',
    'TYPECHECK_EXAMPLES',
    'RENDER_LOCAL_RUNTIME',
    'DURABLE_EXEC_MANIFEST_FRESHNESS',
)
FAST_JOBS = ('test', 'test-all-extras', 'test-durable-exec')
# The jobs the fast tier skips outright, and so the ones `check`'s `allowed-skips` lists for it.
FAST_SKIPPED_JOBS = {
    'test-lowest-versions',
    'test-temporal-latest',
    'test-examples',
    'test-fastmcp-3',
    'test-harness-browser-use',
    'test-pax-clipboard',
    'test-windows-workspace',
    'test-pax-web',
    'harness-integration-changes',
    'harness-localstack-integration',
    'harness-mongodb-integration',
    'harness-postgres-integration',
    'harness-redis-integration',
    'harness-azure-durable-task-integration',
    'harness-kubernetes-integration',
    'harness-bubblewrap-integration',
    'coverage',
}
REDUCED_JOBS = ('test', 'test-all-extras', 'test-durable-exec', 'test-lowest-versions', 'test-examples')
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


def _workflow() -> dict[str, object]:
    loaded = _TOP_LEVEL.validate_python(yaml.safe_load(WORKFLOW.read_text(encoding='utf-8')))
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
        return template.format(*(_text(value) for value in values))
    if name == 'always':
        return True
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


def _context(event_name: str, route: str, tier: str = 'full') -> dict[str, object]:
    """The `github` and `needs` contexts a test job's expressions see for an event on a route.

    `classify` outputs the `full` tier for every event but a `pull_request` without `ci:full` or `douwebot`.
    """
    outputs = {**ROUTES[route], 'tier': tier if event_name == 'pull_request' else 'full'}
    return {'github': {'event_name': event_name}, 'needs': {'classify': {'outputs': outputs}}}


def _expand(job_name: str, event_name: str, route: str = 'full', tier: str = 'full') -> list[Leg]:
    """The legs of a job's matrix, following GitHub's product, then `exclude`, then `include` order."""
    context = _context(event_name, route, tier)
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
        {
            key: value if _maybe_mapping(value) is not None else _text(value)
            for key, value in leg.items()
            if key not in ('pull_request', 'fast')
        },
        sort_keys=True,
        default=str,
    )


def _lane_values(job_name: str, leg: Leg, route: str) -> dict[str, str]:
    env = _mapping(_job(job_name).get('env', {}))
    values: dict[str, str] = {}
    # A check either event enforces needs a leg the pull request keeps.
    for event_name in ('pull_request', 'merge_group'):
        context = {**_context(event_name, route), 'matrix': leg}
        for name in LANE_VARS:
            if name in env and (value := _text(_render(env[name], context))) not in ('', 'false'):
                values[name] = value
    return values


# --- Tests ------------------------------------------------------------------------------------------------------------


def test_ci_runs_on_the_merge_queue_without_cancelling_it():
    workflow = _workflow()
    triggers = _mapping(workflow['on'])
    assert _mapping(triggers['merge_group'])['types'] == ['checks_requested']

    cancel_in_progress = _mapping(workflow['concurrency'])['cancel-in-progress']
    for event_name, cancels in (('pull_request', True), ('merge_group', False), ('push', False)):
        assert _render(cancel_in_progress, {'github': {'event_name': event_name}}) is cancels


def test_merge_groups_stop_a_matrix_at_its_first_failed_leg():
    """A merge group's `cancel-after-` job acts once the whole matrix has finished, so its legs must fail fast."""
    jobs = _mapping(_workflow()['jobs'])
    matrix_jobs = [name for name in jobs if 'strategy' in _mapping(jobs[name])]
    assert matrix_jobs
    for name in matrix_jobs:
        fail_fast = _mapping(_mapping(jobs[name])['strategy'])['fail-fast']
        for event_name, stops in (('merge_group', True), ('pull_request', False), ('push', False)):
            assert _render(fail_fast, {'github': {'event_name': event_name}}) is stops, (name, event_name)


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('job_name', REDUCED_JOBS)
def test_pull_requests_run_a_subset_of_the_full_matrix(job_name: str, route: str):
    full = {_identity(leg) for leg in _expand(job_name, 'merge_group', route)}
    reduced = {_identity(leg) for leg in _expand(job_name, 'pull_request', route)}

    assert reduced < full
    assert {_identity(leg) for leg in _expand(job_name, 'push', route)} == full


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('job_name', REDUCED_JOBS)
def test_pull_requests_keep_every_leg_that_carries_a_check(job_name: str, route: str):
    reduced = {_identity(leg) for leg in _expand(job_name, 'pull_request', route)}
    for leg in _expand(job_name, 'merge_group', route):
        if lanes := _lane_values(job_name, leg, route):
            assert _identity(leg) in reduced, f'{job_name} {leg} sets {lanes} but a pull request skips it'


@pytest.mark.parametrize('job_name', ('test', 'test-examples'))
def test_pull_requests_test_the_oldest_and_newest_python(job_name: str):
    versions = sorted(
        {_text(leg['python-version']) for leg in _expand(job_name, 'merge_group')},
        key=lambda v: tuple(map(int, v.split('.'))),
    )
    reduced = {_text(leg['python-version']) for leg in _expand(job_name, 'pull_request')}

    assert {versions[0], versions[-1]} <= reduced


def _all_extras_splits(version: str, route: str) -> int:
    """The shards `test-all-extras` splits a Python version's tests into on a route."""
    if version == '3.11':
        return 3 if route == 'harness_only' else 4
    return 1 if route == 'harness_only' else 2


@pytest.mark.parametrize('event_name', ('pull_request', 'push', 'merge_group'))
@pytest.mark.parametrize('route', ('full', 'harness_only'))
def test_all_extras_shards_match_the_partition(event_name: str, route: str):
    job = _job('test-all-extras')
    env = _mapping(job['env'])
    versions: set[str] = {'3.11', '3.13', '3.14'}
    if event_name != 'pull_request':
        versions |= {'3.12', '3.15'}
    elif route == 'harness_only':
        # The `test` job runs no 3.15 cell for this route, so this leg is its only 3.15 run of `tests/harness`.
        versions.add('3.15')
    expected: set[tuple[str, int]] = {
        (version, shard) for version in versions for shard in range(1, _all_extras_splits(version, route) + 1)
    }
    legs = _expand('test-all-extras', event_name, route)
    assert len(legs) == len(expected)
    assert {(leg['python-version'], leg['shard']) for leg in legs} == expected
    assert job['timeout-minutes'] == 20
    for leg in legs:
        version = _text(leg['python-version'])
        splits = _all_extras_splits(version, route)
        context = {**_context(event_name, route), 'matrix': leg}
        assert _render(env['SPLITS'], context) == splits
        assert _render(env['SHARD'], context) == leg['shard']
        assert _render(job['name'], context) == f'test on {version} (all-extras, shard {leg["shard"]}/{splits})'
        assert _render(env['COLLECT_COVERAGE'], context) is (version in ('3.11', '3.14'))
        assert _render(env['TEST_PATHS'], context) == ('tests/harness tests/pax' if route == 'harness_only' else '')
        step_context = {**context, 'env': {'COLLECT_COVERAGE': _text(_render(env['COLLECT_COVERAGE'], context))}}
        for step in map(_mapping, _list(job['steps'])):
            if step.get('name') in ('combine coverage files', 'store coverage files'):
                assert _Expression(str(step['if']), step_context).evaluate() is (version in ('3.11', '3.14'))


def test_every_dependency_resolution_runs_on_a_pull_request():
    resolutions = {_text(leg['resolution']) for leg in _expand('test-durable-exec', 'pull_request')}
    assert resolutions == {'locked', 'lowest'}
    assert _expand('test-lowest-versions', 'pull_request')


@pytest.mark.parametrize('event_name', ('pull_request', 'merge_group'))
def test_durable_exec_runs_each_suite_in_its_own_leg(event_name: str):
    def suites(route: str) -> dict[tuple[str, str], set[str]]:
        legs: dict[tuple[str, str], set[str]] = {}
        for leg in _expand('test-durable-exec', event_name, route):
            legs.setdefault((_text(leg['python-version']), _text(leg['resolution'])), set()).add(_text(leg['suite']))
        return legs

    full = suites('full')
    assert all(legs == {'durable-exec', 'harness-temporal'} for legs in full.values())
    # A `pydantic-ai-harness`-only change keeps every harness leg, and of `tests/durable_exec` only the
    # 3.15 leg that runs the contract manifest freshness test.
    assert suites('harness_only') == {
        key: {'durable-exec', 'harness-temporal'} if key == ('3.15', 'locked') else {'harness-temporal'} for key in full
    }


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
        if not isinstance(condition, str) or not isinstance(run, str):
            continue
        if 'matrix.' not in condition or not any(command in run for command in PULL_REQUEST_STEP_COMMANDS):
            continue
        condition = re.sub(r'^\s*\$\{\{(.*)\}\}\s*$', r'\1', condition, flags=re.DOTALL)
        condition = re.sub(r'^\s*!cancelled\(\)\s*&&', '', condition)
        for leg in _expand(job_name, 'merge_group', route):
            if _truthy(_Expression(condition, {**_context('merge_group', route), 'matrix': leg}).evaluate()):
                assert _identity(leg) in reduced, f'{job_name}: {step.get("name")!r} runs on {leg}, which a PR skips'


# --- The fast tier ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('job_name', FAST_JOBS)
def test_only_the_fast_tier_sets_the_fast_dimension(job_name: str, route: str):
    """The `fast` dimension is `'false'` everywhere else, so the other tiers keep every leg they ran before."""
    for event_name, tier in (('pull_request', 'full'), ('merge_group', 'fast'), ('push', 'fast')):
        # Legs an `include` adds carry no `fast` value.
        assert {leg.get('fast', 'false') for leg in _expand(job_name, event_name, route, tier)} == {'false'}
    # `classify` outputs `full` for every event but a pull request, whatever tier is asked for.
    full = {_identity(leg) for leg in _expand(job_name, 'merge_group', route)}
    assert {_identity(leg) for leg in _expand(job_name, 'merge_group', route, 'fast')} == full
    assert {_identity(leg) for leg in _expand(job_name, 'push', route, 'fast')} == full
    assert {_identity(leg) for leg in _expand(job_name, 'pull_request', route, 'full')} < full


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('job_name', FAST_JOBS)
def test_fast_tier_runs_only_the_python_313_legs(job_name: str, route: str):
    fast = _expand(job_name, 'pull_request', route, 'fast')
    full = _expand(job_name, 'pull_request', route, 'full')

    assert fast
    assert {_text(leg['python-version']) for leg in fast} == {'3.13'}
    assert {_identity(leg) for leg in fast} == {_identity(leg) for leg in full if leg['python-version'] == '3.13'}
    assert {leg['fast'] for leg in fast} == {'true'}


def test_fast_tier_runs_the_installs_and_shards_that_enforce_the_budgets():
    assert {_text(_mapping(leg['install'])['name']) for leg in _expand('test', 'pull_request', 'full', 'fast')} == {
        'pydantic-ai-slim',
        'pydantic-evals',
        'pydantic-ai-harness',
        'pydantic-ai-pax',
        'standard',
    }
    assert {leg['shard'] for leg in _expand('test-all-extras', 'pull_request', 'full', 'fast')} == {1, 2}
    assert {
        (_text(leg['resolution']), _text(leg['suite']))
        for leg in _expand('test-durable-exec', 'pull_request', 'full', 'fast')
    } == {('locked', 'durable-exec'), ('locked', 'harness-temporal')}
    env = _mapping(_job('test-all-extras')['env'])
    leg = _expand('test-all-extras', 'pull_request', 'full', 'fast')[0]
    context = {**_context('pull_request', 'full', 'fast'), 'matrix': leg}
    assert _render(env['PYTEST_TEST_BUDGET_SECONDS'], context) == '8'


def test_fast_skipped_jobs_are_exactly_the_ones_gated_on_the_tier():
    jobs = _mapping(_workflow()['jobs'])
    gated = {
        name
        for name, job in jobs.items()
        if "needs.classify.outputs.tier == 'full'" in str(_mapping(job).get('if', ''))
    }
    # The jobs below `harness-integration-changes` skip with it: nothing it outputs is `'true'`.
    dependents = {name for name, job in jobs.items() if _mapping(job).get('needs') == ['harness-integration-changes']}
    assert dependents
    assert gated | dependents == FAST_SKIPPED_JOBS
    assert not gated & dependents
    assert 'harness-integration-changes' in gated
    assert _mapping(jobs['harness-integration-changes'])['needs'] == 'classify'

    # Nothing else's condition reads the tier, so the fast tier skips no other job.
    assert {name for name, job in jobs.items() if 'outputs.tier' in str(_mapping(job).get('if', ''))} == gated


@pytest.mark.parametrize('ref_type', ('branch', 'tag'))
@pytest.mark.parametrize('event_name', ('pull_request', 'merge_group', 'push'))
def test_integration_jobs_skip_when_their_classifier_is_skipped(event_name: str, ref_type: str):
    """With `harness-integration-changes` skipped, no integration job runs, except for a tag."""
    jobs = _mapping(_workflow()['jobs'])
    context: dict[str, object] = {
        'github': {
            'event_name': event_name,
            'ref_type': ref_type,
            'actor': 'someone',
            'event': {'pull_request': {'head': {'repo': {'full_name': 'pydantic/pydantic-ai'}}}},
            'repository': 'pydantic/pydantic-ai',
        },
        'needs': {'harness-integration-changes': {'outputs': {}, 'result': 'skipped'}},
    }
    for name, job in jobs.items():
        if _mapping(job).get('needs') == ['harness-integration-changes']:
            assert bool(_render(_mapping(job)['if'], context)) is (
                ref_type == 'tag' and name != 'harness-localstack-integration'
            )


ALLOWED_SKIPS_CONTEXTS = [
    {'content_only': 'true', 'docs_changed': 'true', 'clai2_only': 'false', 'harness_only': 'false'},
    {'content_only': 'true', 'docs_changed': 'false', 'clai2_only': 'false', 'harness_only': 'false'},
    {'content_only': 'false', 'docs_changed': 'false', 'clai2_only': 'true', 'harness_only': 'false'},
    {'content_only': 'false', 'docs_changed': 'true', 'clai2_only': 'false', 'harness_only': 'true'},
    {'content_only': 'false', 'docs_changed': 'false', 'clai2_only': 'false', 'harness_only': 'true'},
    {'content_only': 'false', 'docs_changed': 'false', 'clai2_only': 'false', 'harness_only': 'false'},
    {'content_only': 'false', 'docs_changed': 'true', 'clai2_only': 'false', 'harness_only': 'false'},
]


def _allowed_skips(event_name: str, ref_type: str, tier: str, outputs: Mapping[str, str]) -> set[str]:
    (step,) = [
        step for step in map(_mapping, _list(_job('check')['steps'])) if 'allowed-skips' in _mapping(step['with'])
    ]
    context = {
        'github': {'event_name': event_name, 'ref_type': ref_type},
        'needs': {'classify': {'outputs': {**outputs, 'tier': tier if event_name == 'pull_request' else 'full'}}},
    }
    return set(_text(_render(_mapping(step['with'])['allowed-skips'], context)).split(','))


@pytest.mark.parametrize('outputs', ALLOWED_SKIPS_CONTEXTS)
@pytest.mark.parametrize(
    ('event_name', 'ref_type'),
    (('pull_request', 'branch'), ('merge_group', 'branch'), ('push', 'branch'), ('push', 'tag')),
)
def test_check_allows_the_fast_tier_skips_only_on_the_fast_tier(
    event_name: str, ref_type: str, outputs: Mapping[str, str]
):
    full = _allowed_skips(event_name, ref_type, 'full', outputs)
    fast = _allowed_skips(event_name, ref_type, 'fast', outputs)

    assert FAST_SKIPPED_JOBS <= set(_list(_job('check')['needs']))
    # `classify` outputs the full tier for every event but a pull request, so only a pull request's list grows.
    assert fast == (full | FAST_SKIPPED_JOBS if event_name == 'pull_request' else full)

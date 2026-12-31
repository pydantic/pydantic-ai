"""Tests of `tests/assert_prewarm.py`. Not VCR tests: it rewrites local files and makes no requests."""

from __future__ import annotations

from typing import NoReturn

import pytest
from _pytest.assertion import rewrite

from tests import assert_prewarm

pytest_plugins = ['pytester']

FAILING_TEST = """
def test_it():
    value = 1
    assert value == 2
"""


def test_pytest_loads_a_prepared_file_without_rewriting_it(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch):
    """Fails if a pytest upgrade stops accepting what `rewrite_files` writes."""
    path = pytester.makepyfile(FAILING_TEST)

    assert assert_prewarm.rewrite_files([path]) == 1
    assert assert_prewarm.rewrite_files([path]) == 0

    def refuse(*args: object) -> NoReturn:
        raise AssertionError('pytest rewrote a prepared file')  # pragma: no cover

    monkeypatch.setattr(rewrite, '_rewrite_test', refuse)
    result = pytester.runpytest_inprocess('-p', 'no:pretty')

    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(['*assert 1 == 2'])


def test_a_file_that_warns_or_does_not_compile_is_left_to_pytest(pytester: pytest.Pytester):
    warns = pytester.makepyfile(test_warns='def test_it():\n    assert (False, "always true")\n')
    broken = pytester.makepyfile(test_broken='def test_it(:\n')

    assert assert_prewarm.rewrite_files([warns, broken]) == 0


def test_a_pyc_pytest_would_not_accept_is_an_error(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch):
    path = pytester.makepyfile(FAILING_TEST)

    def reject(*args: object) -> None:
        return None

    monkeypatch.setattr(rewrite, '_read_pyc', reject)

    with pytest.raises(RuntimeError, match='pytest does not accept'):
        assert_prewarm.rewrite_files([path])


@pytest.mark.subprocess(reason='the prewarm rewrites in separate interpreters')
def test_the_controller_prepares_what_will_be_collected(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('CI', 'true')
    pytester.makepyfile(test_one=FAILING_TEST, test_two=FAILING_TEST, test_ignored=FAILING_TEST, helper='')

    result = pytester.runpytest_inprocess(
        '-p', 'no:pretty', '-p', 'xdist', '-n', '2', '--ignore=test_ignored.py', plugins=[assert_prewarm]
    )

    result.assert_outcomes(failed=2)
    result.stdout.fnmatch_lines(['assert prewarm: rewrote 2 of 2 files in *s'])


@pytest.mark.subprocess(reason='the prewarm rewrites in separate interpreters')
def test_a_failure_is_logged_and_the_run_is_unchanged(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('CI', 'true')
    monkeypatch.setattr(assert_prewarm, '_SCRIPT', str(pytester.path / 'missing.py'))
    pytester.makepyfile(FAILING_TEST)

    result = pytester.runpytest_inprocess('-p', 'no:pretty', '-p', 'xdist', '-n', '2', plugins=[assert_prewarm])

    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(
        ['::warning::assert prewarm failed, so pytest rewrites as usual: RuntimeError: exit code 2:*', '*assert 1 == 2']
    )


@pytest.mark.subprocess(reason='`pytest-xdist` starts its workers in separate interpreters')
@pytest.mark.parametrize(('ci', 'assert_mode'), [('', 'rewrite'), ('true', 'plain')])
def test_it_runs_only_in_ci_with_rewriting_on(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, ci: str, assert_mode: str
):
    monkeypatch.setenv('CI', ci)
    pytester.makepyfile(FAILING_TEST)

    result = pytester.runpytest_inprocess(
        '-p', 'no:pretty', '-p', 'xdist', '-n', '2', f'--assert={assert_mode}', plugins=[assert_prewarm]
    )

    result.assert_outcomes(failed=1)
    result.stdout.no_fnmatch_line('*assert prewarm*')

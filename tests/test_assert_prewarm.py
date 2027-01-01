"""Tests of `tests/assert_prewarm.py`. Not VCR tests: it rewrites local files and makes no requests."""

from __future__ import annotations

import sys
from pathlib import Path
from types import CodeType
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
    # Left unprepared so the inner run always rewrites a file: without one, whether `refuse_prepared`
    # runs at all depends on which plugin modules the runner has already cached.
    unprepared = pytester.makepyfile(test_unprepared='def test_it():\n    assert True\n')

    assert assert_prewarm.rewrite_files([path]) == 1
    assert assert_prewarm.rewrite_files([path]) == 0

    rewrite_test = rewrite._rewrite_test  # pyright: ignore[reportPrivateUsage]
    rewritten: list[Path] = []

    def refuse_prepared(fn: Path, config: pytest.Config) -> tuple[bytes, CodeType]:
        # The inner run may also import plugin modules that pytest rewrites, such as Hypothesis's.
        assert fn != path, 'pytest rewrote a prepared file'
        rewritten.append(fn)
        return rewrite_test(fn, config)

    monkeypatch.setattr(rewrite, '_rewrite_test', refuse_prepared)
    result = pytester.runpytest_inprocess('-p', 'no:pretty')

    result.assert_outcomes(failed=1, passed=1)
    result.stdout.fnmatch_lines(['*assert 1 == 2'])
    assert unprepared in rewritten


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
    monkeypatch.setattr(sys, 'dont_write_bytecode', False)
    pytester.makepyfile(test_one=FAILING_TEST, test_two=FAILING_TEST, helper='')
    pytester.makepyfile(**{'sub/test_three': FAILING_TEST, 'sub/test_other_shard': FAILING_TEST})
    # The way `tests/conftest.py` leaves other shards' modules uncollected, in directories below it too.
    pytester.makeconftest(
        """
        def pytest_ignore_collect(collection_path):
            return collection_path.name == 'test_other_shard.py' or None
        """
    )

    result = pytester.runpytest_inprocess('-p', 'no:pretty', '-p', 'xdist', '-n', '2', plugins=[assert_prewarm])

    result.assert_outcomes(failed=3)
    # The `conftest.py` was already rewritten as the controller loaded it.
    result.stdout.fnmatch_lines(['assert prewarm: rewrote 3 of 4 files in *s'])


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


@pytest.mark.parametrize(
    ('ci', 'option', 'workers', 'dont_write_bytecode'),
    [
        ('', '--assert=rewrite', 2, False),
        ('true', '--assert=plain', 2, False),
        ('true', '--override-ini=enable_assertion_pass_hook=true', 2, False),
        ('true', '--assert=rewrite', 1, False),
        ('true', '--assert=rewrite', 2, True),
    ],
)
def test_when_it_does_not_run(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    ci: str,
    option: str,
    workers: int,
    dont_write_bytecode: bool,
):
    monkeypatch.setenv('CI', ci)
    config = pytester.parseconfig(option)
    monkeypatch.setattr(sys, 'dont_write_bytecode', dont_write_bytecode)

    def refuse() -> NoReturn:
        raise AssertionError('the prewarm started')  # pragma: no cover

    monkeypatch.setattr(assert_prewarm, 'perf_counter', refuse)

    assert_prewarm.pytest_xdist_setupnodes(config, specs=[object()] * workers)

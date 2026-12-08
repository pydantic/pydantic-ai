"""`tests/collection_guard.py` refuses a run whose file arguments make pytest collect one directory twice."""

from __future__ import annotations as _annotations

import pytest

pytest_plugins = ['pytester']


@pytest.fixture
def layout(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    """A subdirectory with an autouse `conftest.py` fixture, and a test file directly in its parent."""
    monkeypatch.setenv('PYTEST_DISABLE_PLUGIN_AUTOLOAD', '1')
    sub = pytester.mkdir('sub')
    (sub / 'conftest.py').write_text('import pytest\n\n\n@pytest.fixture(autouse=True)\ndef isolated():\n    pass\n')
    applied = "def test_it(request):\n    assert 'isolated' in request.fixturenames\n"
    (sub / 'test_a.py').write_text(applied)
    (sub / 'test_c.py').write_text(applied)
    pytester.makepyfile(test_b='def test_it():\n    pass\n')
    return pytester


@pytest.mark.parametrize(
    'selection',
    [
        pytest.param((), id='all'),
        # Only `sub/test_c.py` runs, under the second node: the one without `sub/conftest.py`.
        pytest.param(('-k', 'test_c'), id='first-node-deselected'),
    ],
)
def test_a_parent_file_between_a_directorys_files_refuses_the_run(layout: pytest.Pytester, selection: tuple[str, ...]):
    result = layout.runpytest_inprocess(
        '-p', 'tests.collection_guard', 'sub/test_a.py', 'test_b.py', 'sub/test_c.py', *selection
    )
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert (
        'pytest collected `sub` more than once, so some of its tests would run without its `conftest.py` fixtures'
        in result.stderr.str()
    )


def test_a_directorys_files_passed_together_run(layout: pytest.Pytester):
    result = layout.runpytest_inprocess('-p', 'tests.collection_guard', 'test_b.py', 'sub/test_a.py', 'sub/test_c.py')
    result.assert_outcomes(passed=3)

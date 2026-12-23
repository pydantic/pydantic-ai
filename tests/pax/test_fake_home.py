"""`fake_home()` hands tests the isolated home directory and refuses any other (#19854).

Not VCR tests: `fake_home()` is local test infrastructure and makes no model request.
"""

from pathlib import Path

import pytest

from tests.pax import home
from tests.pax.home import fake_home


def test_fake_home_is_the_isolated_home(tmp_path: Path) -> None:
    assert fake_home() == Path.home() == tmp_path / 'home'


def test_fake_home_refuses_a_home_outside_the_suites_temporary_directory(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path_factory.getbasetemp().parent / 'real-home'
    monkeypatch.setenv('HOME', str(real))
    with pytest.raises(RuntimeError, match=r'Refusing to use .* as the test home directory'):
        fake_home()


def test_fake_home_refuses_to_run_without_the_conftest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(home, 'isolated_root', None)
    with pytest.raises(RuntimeError, match='run this test with pytest'):
        fake_home()

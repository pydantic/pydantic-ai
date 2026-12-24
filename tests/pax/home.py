"""The home directory a test writes under, refused unless the suite isolated it."""

from pathlib import Path

isolated_root: Path | None = None
"""The pytest base temporary directory, set by `isolated_environment` in `tests/pax/conftest.py`."""


def fake_home() -> Path:
    """The test's home directory, after checking it is a temporary one the suite set up.

    The `tests/pax` conftest points `HOME` at a temporary directory for every test, so `Path.home()` is safe to write
    under only while that fixture runs. A test run without it, from a script, a debugger or a runner that skips the
    conftest, would write fixture files over the developer's real `~/.claude/CLAUDE.md` and the like. Tests build home
    paths from this function instead, so that run fails before it writes anything.
    """
    home = Path.home()
    if isolated_root is None or not home.resolve().is_relative_to(isolated_root.resolve()):
        raise RuntimeError(
            f'Refusing to use {home} as the test home directory: run this test with pytest, '
            'so `tests/pax/conftest.py` points `HOME` at a temporary directory.'
        )
    return home

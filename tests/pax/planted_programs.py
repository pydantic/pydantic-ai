"""Programs planted in the working directory and on `PATH`, for Windows lookup tests run on POSIX."""

import os
from pathlib import Path

import pytest


def plant_programs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> tuple[Path, Path]:
    """A `workspace` to work in and a `trusted` directory on `PATH`, each holding a file `name`.

    `PATH` also lists the current directory, as `''` and `'.'`, which a Windows lookup must skip. Returns
    `(workspace, trusted)`.
    """
    workspace, trusted = tmp_path / 'workspace', tmp_path / 'trusted'
    for directory in (workspace, trusted):
        directory.mkdir()
        (directory / name).touch()
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.', str(trusted))))
    return workspace, trusted

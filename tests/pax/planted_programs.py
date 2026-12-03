"""Programs planted in the working directory and on `PATH`, for Windows lookup tests run on POSIX."""

import os
from collections.abc import Callable
from pathlib import Path

import pytest


def plant_programs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, body: Callable[[Path], str]
) -> tuple[Path, Path]:
    """A `workspace` to work in and a `trusted` directory on `PATH`, each holding a shell script `name` that runs `body`.

    `body` gets the script's directory. `PATH` also lists the current directory, as `''` and `'.'`, which a Windows
    lookup must skip. Returns `(workspace, trusted)`.
    """
    workspace, trusted = tmp_path / 'workspace', tmp_path / 'trusted'
    for directory in (workspace, trusted):
        directory.mkdir()
        program = directory / name
        program.write_text(f'#!/bin/sh\n{body(directory)}\n', encoding='utf-8')
        program.chmod(0o755)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.', str(trusted))))
    return workspace, trusted

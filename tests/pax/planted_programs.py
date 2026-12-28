"""Programs planted in the working directory and on `PATH`, for Windows lookup tests run on POSIX."""

import os
import sys
import webbrowser
from pathlib import Path
from types import SimpleNamespace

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


def which_in_working_directory(program: str) -> str | None:
    """`shutil.which` on a Windows machine whose only programs are the `.exe` files in the working directory."""
    file = f'{program}.exe'
    return file if Path(file).is_file() else None


def simulate_windows_webbrowser(monkeypatch: pytest.MonkeyPatch, default: type[webbrowser.BaseBrowser]) -> None:
    """Make `webbrowser` register its browsers as on Windows, where `default` is Windows' default browser.

    The only other browsers it finds are the `.exe` files in the working directory.
    """
    monkeypatch.setattr(webbrowser, '_tryorder', None)
    monkeypatch.setattr(webbrowser, '_browsers', {})
    monkeypatch.setattr(webbrowser, 'sys', SimpleNamespace(platform='win32', audit=sys.audit))
    monkeypatch.setattr(webbrowser, 'shutil', SimpleNamespace(which=which_in_working_directory))
    monkeypatch.setattr(webbrowser, 'WindowsDefault', default, raising=False)

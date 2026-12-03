"""Windows executable selection, exercised with real filesystem entries on each platform."""

import os
from functools import partial
from pathlib import Path

import pytest

from pydantic_ai_pax.plugins import git
from pydantic_ai_pax.runtime.processes import native_executable

from .test_plugin_loader import Harness


def test_public_git_executable_returns_a_native_path(native_cli: Path) -> None:
    assert git.git_executable(windows=True) == str(native_cli / 'git.exe')


async def test_missing_windows_git_reports_install_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.', str(workspace))))
    monkeypatch.setattr(git, 'native_executable', partial(native_executable, windows=True))
    harness = Harness(tmp_path)
    with pytest.raises(ValueError, match='Git is required'):
        await harness.loader.command(['add', 'https://example.invalid/plugin.git'])
    assert harness.store.plugins() == []
    assert not (harness.store.plugins_dir / '_git' / 'plugin').exists()


@pytest.mark.skipif(os.name == 'nt', reason='uses POSIX executable script fixtures')
async def test_clone_uses_the_resolved_windows_executable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / 'workspace'
    trusted = tmp_path / 'trusted'
    for directory, message in ((workspace, 'hijacked'), (trusted, 'trusted')):
        directory.mkdir()
        executable = directory / 'git.exe'
        executable.write_text(f"#!/bin/sh\nprintf '%s' '{message}' >&2\n")
        executable.chmod(0o755)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('PATH', os.pathsep.join((str(workspace), str(trusted))))
    monkeypatch.setattr(git, 'native_executable', partial(native_executable, windows=True))
    destination = tmp_path / 'checkout'
    destination.mkdir()
    assert await git.clone_repository('https://example.invalid/plugin.git', destination) == (0, b'trusted')

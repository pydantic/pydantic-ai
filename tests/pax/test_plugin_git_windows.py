"""`/plugins add` with the Windows Git lookup, exercised with real filesystem entries on each platform."""

import os
from pathlib import Path

import pytest

from pydantic_ai_pax.plugins import git
from pydantic_ai_pax.runtime.processes import git_executable

from .test_plugin_loader import Harness


async def test_missing_windows_git_never_falls_back_to_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'git.exe').write_text('untrusted')
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.', str(workspace))))
    monkeypatch.setattr(git, 'git_executable', lambda: git_executable(windows=True))
    harness = Harness(tmp_path)
    with pytest.raises(ValueError, match='Git is required'):
        await harness.loader.command(['add', 'https://example.invalid/plugin.git'])
    assert harness.store.plugins() == []
    assert not (harness.store.plugins_dir / '_git' / 'plugin').exists()
    assert (workspace / 'git.exe').read_text() == 'untrusted'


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
    monkeypatch.setattr(git, 'git_executable', lambda: git_executable(windows=True))
    destination = tmp_path / 'checkout'
    destination.mkdir()
    assert await git.clone_repository('https://example.invalid/plugin.git', destination) == (0, b'trusted')

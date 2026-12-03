"""Automatic Pax Git calls do not execute repository-configured helper programs or hooks."""

import io
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import anyio
import pytest
from anyio import to_thread

from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_pax.builtin_plugins.sandbox.seed import seed, snapshot
from pydantic_ai_pax.builtin_plugins.web.changes import session_changes
from pydantic_ai_pax.builtin_plugins.web.files import list_paths
from pydantic_ai_pax.runtime import git_actions
from pydantic_ai_pax.runtime.git_actions import GitError, draft_commit_message, draft_pull_request, git_status
from pydantic_ai_pax.runtime.git_command import git_command
from pydantic_ai_pax.runtime.worktrees import Worktree, offer_worktree_cleanup

_POSIX_ONLY = pytest.mark.skipif(sys.platform == 'win32', reason='the probe hooks and helpers are POSIX shell scripts')


@pytest.fixture(autouse=True)
def isolated_git_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep user, system, and CI Git config out of test repositories."""
    config = tmp_path / 'global.gitconfig'
    config.touch()
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', str(config))
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    monkeypatch.delenv('GIT_CONFIG_COUNT', raising=False)
    monkeypatch.delenv('GIT_CONFIG_PARAMETERS', raising=False)


def _git(repo: Path, *args: str, input: str | None = None) -> str:
    result = subprocess.run(
        ['git', '-c', 'core.fsmonitor=false', '-c', f'core.hooksPath={os.devnull}', '-C', str(repo), *args],
        input=input,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _make_probe(directory: Path, name: str, marker: Path) -> Path:
    script = directory / name
    script.write_text(f'#!/bin/sh\necho "{name} $*" >> "{marker}"\nexit 0\n', encoding='utf-8')
    script.chmod(0o755)
    return script


def _make_repo(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A repository on `main` with one committed file, one modified file, and one untracked file."""
    repo = tmp_path / 'repo'
    repo.mkdir()
    _git(repo, 'init', '--quiet', '-b', 'main')
    _git(repo, 'config', 'user.name', 'Test')
    _git(repo, 'config', 'user.email', 'test@example.com')
    (repo / 'tracked.txt').write_text('one\n', encoding='utf-8')
    _git(repo, 'add', 'tracked.txt')
    _git(repo, 'commit', '--quiet', '-m', 'Initial')
    (repo / 'tracked.txt').write_text('two\n', encoding='utf-8')
    (repo / 'untracked.txt').write_text('new\n', encoding='utf-8')
    marker = tmp_path / 'ran.log'
    probe = _make_probe(tmp_path, 'probe.sh', marker)
    return repo, marker, probe


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_git_command_argv() -> None:
    assert git_command('status') == [
        'git',
        '-c',
        'core.fsmonitor=false',
        '-c',
        'log.showSignature=false',
        '-c',
        f'core.hooksPath={os.devnull}',
        'status',
    ]
    assert git_command('commit', hooks=True) == [
        'git',
        '-c',
        'core.fsmonitor=false',
        '-c',
        'log.showSignature=false',
        'commit',
    ]


async def test_timeout_label_skips_config_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A timed-out `git_command(...)` reports `git <subcommand>`, not a `-c` value."""

    async def fail_timeout(*args: object, **kwargs: object) -> object:
        raise TimeoutError

    monkeypatch.setattr(anyio, 'run_process', fail_timeout)
    with pytest.raises(GitError, match=r'^git status did not finish within 5 seconds\.$'):
        await git_actions._run(  # pyright: ignore[reportPrivateUsage]
            tmp_path, *git_command('--literal-pathspecs', 'status'), timeout=5
        )


@_POSIX_ONLY
async def test_core_fsmonitor_does_not_run_on_automatic_git_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, marker, probe = _make_repo(tmp_path)
    _git(repo, 'config', 'core.fsmonitor', str(probe))

    status = await git_status(repo)
    assert status is not None
    assert not marker.exists(), f'git_status triggered core.fsmonitor: {marker.read_text()}'

    for scope in ('uncommitted', 'branch', 'session'):
        messages = [ModelRequest(parts=[UserPromptPart('hi', timestamp=datetime(2020, 1, 1, tzinfo=UTC))])]
        await session_changes(messages, repo, scope=scope)
        assert not marker.exists(), f'session_changes({scope!r}) triggered core.fsmonitor: {marker.read_text()}'

    paths = await list_paths(repo)
    assert 'tracked.txt' in paths
    assert not marker.exists(), f'list_paths triggered core.fsmonitor: {marker.read_text()}'

    taken = await to_thread.run_sync(snapshot, repo)
    assert taken.changed
    assert not marker.exists(), f'sandbox snapshot triggered core.fsmonitor: {marker.read_text()}'

    head = _git(repo, 'rev-parse', 'HEAD')
    _git(repo, 'checkout', '--quiet', '--', 'tracked.txt')
    (repo / 'untracked.txt').unlink()
    monkeypatch.setattr(sys, 'stdin', _FakeTTY())
    await to_thread.run_sync(
        lambda: offer_worktree_cleanup(worktree=Worktree(path=repo, branch='main', head=head, created=False))
    )
    assert not marker.exists(), f'offer_worktree_cleanup triggered core.fsmonitor: {marker.read_text()}'


@_POSIX_ONLY
@pytest.mark.parametrize('via_config', [False, True], ids=['default_hooks_dir', 'core_hooks_path'])
async def test_repo_hooks_do_not_run_on_automatic_git_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, via_config: bool
) -> None:
    repo, marker, _ = _make_repo(tmp_path)
    if via_config:
        hooks_dir = tmp_path / 'hooks'
        hooks_dir.mkdir()
        _git(repo, 'config', 'core.hooksPath', str(hooks_dir))
    else:
        hooks_dir = repo / '.git' / 'hooks'
    for hook_name in ('post-index-change', 'reference-transaction'):
        _make_probe(hooks_dir, hook_name, marker)

    taken = await to_thread.run_sync(snapshot, repo)
    assert taken.changed
    assert not marker.exists(), f'sandbox snapshot triggered hooks: {marker.read_text()}'

    sandbox_dir = tmp_path / 'sandbox'
    sandbox_dir.mkdir()
    sandbox_gitconfig = tmp_path / 'sandbox.gitconfig'
    sandbox_gitconfig.touch()
    backend = LocalWorkspaceBackend(
        sandbox_dir,
        env={'GIT_CONFIG_GLOBAL': str(sandbox_gitconfig), 'GIT_CONFIG_NOSYSTEM': '1'},
    )
    await seed(backend, taken)
    assert not marker.exists(), f'sandbox seed triggered hooks: {marker.read_text()}'

    await session_changes([], repo, scope='uncommitted')
    assert not marker.exists(), f'session_changes(uncommitted) triggered hooks: {marker.read_text()}'

    head = _git(repo, 'rev-parse', 'HEAD')
    _git(repo, 'checkout', '--quiet', '--', 'tracked.txt')
    (repo / 'untracked.txt').unlink()
    stat = (repo / 'tracked.txt').stat()
    os.utime(repo / 'tracked.txt', (stat.st_atime - 10, stat.st_mtime - 10))
    monkeypatch.setattr(sys, 'stdin', _FakeTTY())
    await to_thread.run_sync(
        lambda: offer_worktree_cleanup(worktree=Worktree(path=repo, branch='main', head=head, created=False))
    )
    assert not marker.exists(), f'offer_worktree_cleanup triggered hooks: {marker.read_text()}'


@_POSIX_ONLY
async def test_diff_textconv_does_not_run(tmp_path: Path) -> None:
    repo, marker, probe = _make_repo(tmp_path)
    (repo / '.gitattributes').write_text('*.txt diff=evil\n', encoding='utf-8')
    _git(repo, 'config', 'diff.evil.textconv', str(probe))

    await session_changes([], repo, scope='uncommitted')
    assert not marker.exists(), f'session_changes(uncommitted) triggered textconv: {marker.read_text()}'

    await session_changes([], repo, scope='branch')
    assert not marker.exists(), f'session_changes(branch) triggered textconv: {marker.read_text()}'

    async def text_model() -> TestModel:
        return TestModel(custom_output_text='Update tracked.txt')

    await draft_commit_message(repo, model=text_model)
    assert not marker.exists(), f'draft_commit_message triggered textconv: {marker.read_text()}'

    # Commit on a feature branch ahead of `origin/main` so `draft_pull_request` runs `git diff origin/main...HEAD`.
    _git(repo, 'update-ref', 'refs/remotes/origin/main', 'HEAD')
    _git(repo, 'checkout', '--quiet', '-b', 'feature')
    _git(repo, 'add', 'tracked.txt', '.gitattributes')
    _git(repo, 'commit', '--quiet', '-m', 'Change tracked')

    async def structured_model() -> TestModel:
        return TestModel()

    await draft_pull_request(repo, model=structured_model)
    assert not marker.exists(), f'draft_pull_request triggered textconv: {marker.read_text()}'


@_POSIX_ONLY
async def test_log_show_signature_does_not_run_gpg(tmp_path: Path) -> None:
    repo, marker, probe = _make_repo(tmp_path)
    raw = _git(repo, 'cat-file', 'commit', 'HEAD')
    header, _, body = raw.partition('\n\n')
    signed = f'{header}\ngpgsig -----BEGIN PGP SIGNATURE-----\n fake\n -----END PGP SIGNATURE-----\n\n{body}\n'
    oid = _git(repo, 'hash-object', '-t', 'commit', '-w', '--stdin', input=signed)
    _git(repo, 'update-ref', 'HEAD', oid)
    _git(repo, 'config', 'log.showSignature', 'true')
    _git(repo, 'config', 'gpg.program', str(probe))

    async def structured_model() -> TestModel:
        return TestModel()

    await draft_pull_request(repo, model=structured_model)
    assert not marker.exists(), f'draft_pull_request triggered gpg.program: {marker.read_text()}'

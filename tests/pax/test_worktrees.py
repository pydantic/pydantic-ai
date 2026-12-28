"""Launch the installed CLI against real repositories without provider requests."""

import asyncio
import os
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from pydantic_ai import models
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_pax.runtime.git_command import git_options
from pydantic_ai_pax.runtime.worktrees import (
    Worktree,
    clone_or_fetch,
    current_worktree,
    holds_work,
    is_linked_worktree,
    new_worktree,
    offer_worktree_cleanup,
    open_worktree,
    remove_worktree,
    repository_root,
)
from tests.pax.cli_runner import CliResult, CliRunner


def git(directory: Path, *args: str) -> str:
    return subprocess.run(
        ['git', '-C', str(directory), *args], check=True, capture_output=True, text=True, timeout=15
    ).stdout.strip()


@dataclass
class Launcher:
    run_cli: CliRunner

    def __call__(self, directory: Path, *args: str, prompt: str = '/exit\n') -> CliResult:
        return self.run_cli('--database', 'config.db', '--model', 'test', *args, cwd=directory, input=prompt)


@pytest.fixture
def launch(run_cli: CliRunner) -> Launcher:
    return Launcher(run_cli)


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    repo = tmp_path / 'source repo'
    repo.mkdir()
    git(repo, 'init')
    git(repo, 'config', 'user.name', 'Pax Test')
    git(repo, 'config', 'user.email', 'clai@example.com')
    (repo / '.clai').mkdir()
    (repo / '.clai/settings.json').write_text('{"shell_lines": 7}')
    (repo / 'tracked.txt').write_text('committed')
    git(repo, 'add', '.')
    git(repo, 'commit', '-m', 'Initial workspace')
    return repo


@pytest.mark.parametrize(
    'args',
    [['--worktree', 'feature'], ['-w', 'feature'], ['--worktree=feature'], ['-wfeature'], ['--worktree'], ['-w']],
)
def test_launches_in_new_worktree(repository: Path, launch: Launcher, args: list[str]) -> None:
    original_head = git(repository, 'rev-parse', 'HEAD')
    original_branch = git(repository, 'symbolic-ref', 'HEAD')
    (repository / 'tracked.txt').write_text('uncommitted')
    (repository / '.clai/settings.json').write_text('{"shell_lines": 9}')
    (repository / 'untracked.txt').write_text('keep this')
    nested = repository / 'nested'
    nested.mkdir()
    plugins = nested / 'plugins'
    plugins.mkdir()
    (plugins / 'cwd_probe.py').write_text(
        'from pathlib import Path\n'
        'from pydantic_ai_pax.plugins import Plugin\n'
        'class Workspace(Plugin):\n'
        '    def get_capabilities(self):\n'
        '        Path("plugin-workspace.txt").write_text(str(Path.cwd()))\n'
        '        return []\n'
    )

    result = launch(nested, *args, prompt='/set display.shell_lines\n/exit\n')

    assert result.returncode == 0, result.stderr
    worktrees = list((repository / '.worktrees').iterdir())
    assert len(worktrees) == 1
    workspace = worktrees[0]
    assert (
        workspace.name.startswith('worktree-')
        if len(args) == 1 and args[0] in ('-w', '--worktree')
        else workspace.name == 'feature'
    )
    notice = f'Worktree: {workspace} (branch: pax-{workspace.name}). Kept unless removal is confirmed on exit.'
    banner, _, after = result.stdout.partition(notice)
    assert after, result.stdout
    assert banner.strip(), 'the notice comes below the logo, not on the first line'
    assert after.lstrip('\n').startswith('/new starts a session')
    assert git(workspace, 'branch', '--show-current') == f'pax-{workspace.name}'
    assert git(workspace, 'rev-parse', 'HEAD') == original_head
    assert (workspace / 'tracked.txt').read_text() == 'committed'
    assert not (workspace / 'untracked.txt').exists()
    assert 'Project settings:' in result.stdout
    assert '\n7\n' in result.stdout
    assert (workspace / 'plugin-workspace.txt').read_text() == str(workspace)
    assert (nested / 'config.db').exists()
    assert not (workspace / 'config.db').exists()
    assert git(repository, 'symbolic-ref', 'HEAD') == original_branch
    assert (repository / 'tracked.txt').read_text() == 'uncommitted'
    assert (repository / 'untracked.txt').read_text() == 'keep this'
    assert '.worktrees' not in git(repository, 'status', '--porcelain')
    assert not (repository / '.gitignore').exists()


def test_launch_from_linked_worktree(repository: Path, launch: Launcher) -> None:
    linked = repository.parent / 'linked'
    git(repository, 'worktree', 'add', '-b', 'linked', str(linked))
    (linked / 'linked.txt').write_text('linked commit')
    git(linked, 'add', 'linked.txt')
    git(linked, 'commit', '-m', 'Advance linked checkout')
    result = launch(linked, '-w', 'child')
    assert result.returncode == 0, result.stderr
    child = linked / '.worktrees/child'
    assert git(child, 'rev-parse', 'HEAD') == git(linked, 'rev-parse', 'HEAD')
    assert (child / 'linked.txt').read_text() == 'linked commit'
    assert '.worktrees' not in git(linked, 'status', '--porcelain')


@pytest.mark.parametrize('existing', [None, b'keep-me', b'keep-me\n/.worktrees/\n'])
def test_local_exclude_preserves_rules_without_duplicates(
    repository: Path, launch: Launcher, existing: bytes | None
) -> None:
    exclude = repository / '.git/info/exclude'
    if existing is None:
        exclude.unlink()
        exclude.parent.rmdir()
    else:
        exclude.write_bytes(existing)
    result = launch(repository, '-w', 'ignored')
    assert result.returncode == 0, result.stderr
    contents = exclude.read_bytes()
    assert contents.startswith(existing or b'')
    assert contents.splitlines().count(b'/.worktrees/') == 1
    assert git(repository, 'check-ignore', '.worktrees/ignored') == '.worktrees/ignored'


def test_unwritable_exclude_is_a_parser_error(repository: Path, launch: Launcher) -> None:
    exclude = repository / '.git/info/exclude'
    exclude.unlink()
    exclude.mkdir()
    result = launch(repository, '-w', 'ignored')
    assert result.returncode == 2
    assert 'error: Cannot create worktree:' in result.stderr
    assert 'Traceback' not in result.stderr
    assert not (repository / '.worktrees').exists()


def test_session_belongs_to_worktree_and_can_be_resumed(repository: Path, launch: Launcher) -> None:
    result = launch(
        repository,
        '-w',
        'saved',
        prompt='/plugins disable coder\n/plugins disable ask_user\n/set sessions.naming false\nhello\n/exit\n',
    )
    assert result.returncode == 0, result.stderr
    workspace = repository / '.worktrees/saved'
    store = SqliteSessionStore(database=repository / 'sessions.db')
    summaries = asyncio.run(store.listing())
    assert len(summaries) == 1
    assert summaries[0].workspace == str(workspace)
    resumed = launch(workspace, '--database', str(repository / 'config.db'), '--resume', summaries[0].id)
    assert resumed.returncode == 0, resumed.stderr
    assert 'Resumed' in resumed.stdout


def test_startup_error_keeps_created_worktree(repository: Path, launch: Launcher) -> None:
    result = launch(repository, '-w', 'retained', '--request-limit', '0')
    assert result.returncode == 2
    workspace = repository / '.worktrees/retained'
    assert f'Worktree kept at {workspace} (branch: pax-retained).' in result.stderr
    assert (workspace / 'tracked.txt').read_text() == 'committed'
    assert git(workspace, 'branch', '--show-current') == 'pax-retained'


def test_headless_worktree_notice_stays_off_stdout(
    repository: Path, launch: Launcher, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The default `TestModel` calls every default tool, which the notice does not depend on; answer directly instead.
    model = TestModel(call_tools=[], custom_output_text='answered')

    def infer_cheap_model(*args: object, **kwargs: object) -> TestModel:
        return model

    monkeypatch.setattr(models, 'infer_model', infer_cheap_model)
    result = launch(repository, '-w', 'headless', '-p', 'hello', prompt='')
    workspace = repository / '.worktrees/headless'
    notice = f'Worktree: {workspace} (branch: pax-headless). Kept unless removal is confirmed on exit.'
    assert result.returncode == 0, result.stderr
    assert notice in result.stderr
    assert result.stdout == 'answered\n'


def test_named_worktree_is_reopened(repository: Path, launch: Launcher) -> None:
    assert launch(repository, '-w', 'feature').returncode == 0
    workspace = repository / '.worktrees/feature'
    (workspace / 'draft.txt').write_text('in progress')
    result = launch(repository, '-w', 'feature')
    assert result.returncode == 0, result.stderr
    assert f'Reopened worktree: {workspace} (branch: pax-feature).' in result.stdout
    assert (workspace / 'draft.txt').read_text() == 'in progress'


@pytest.mark.parametrize('state', ['outside', 'unborn', 'path', 'missing-git'])
def test_git_errors_leave_existing_work_untouched(
    repository: Path, launch: Launcher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    directory = repository
    workspace = repository / '.worktrees/feature'
    exclude = repository / '.git/info/exclude'
    original_excludes = exclude.read_bytes()
    if state == 'outside':
        directory = tmp_path
    elif state == 'unborn':
        directory = tmp_path / 'empty'
        directory.mkdir()
        git(directory, 'init')
    elif state == 'path':
        workspace.mkdir(parents=True)
        (workspace / 'keep.txt').write_text('keep this')
    original_branches = git(repository, 'branch', '--format=%(refname)')
    if state == 'missing-git':
        monkeypatch.setenv('PATH', '')
    result = launch(directory, '-w', 'feature')
    assert result.returncode == 2
    assert 'error: Cannot ' in result.stderr
    assert 'Traceback' not in result.stderr
    assert 'Worktree:' not in result.stdout
    assert (repository / 'tracked.txt').read_text() == 'committed'
    assert exclude.read_bytes() == original_excludes
    if state != 'missing-git':
        assert git(repository, 'branch', '--format=%(refname)') == original_branches
    if state == 'path':
        assert (workspace / 'keep.txt').read_text() == 'keep this'
    else:
        assert not workspace.exists()


def test_failed_checkout_removes_new_branch_and_allows_retry(repository: Path, launch: Launcher) -> None:
    (repository / '.gitattributes').write_text('tracked.txt filter=fail\n')
    git(repository, 'add', '.gitattributes')
    git(repository, 'commit', '-m', 'Configure checkout filter')
    git(repository, 'config', 'filter.fail.smudge', 'false')
    git(repository, 'config', 'filter.fail.required', 'true')
    result = launch(repository, '-w', 'retry')
    assert result.returncode == 2
    assert 'smudge filter fail failed' in result.stderr
    assert 'pax-retry' not in git(repository, 'branch', '--format=%(refname)')
    assert not (repository / '.worktrees/retry').exists()
    git(repository, 'config', 'filter.fail.smudge', 'cat')
    assert launch(repository, '-w', 'retry').returncode == 0


def test_checkout_hook_failure_preserves_work_and_reports_cleanup_failure(repository: Path, launch: Launcher) -> None:
    hook = repository / '.git/hooks/post-checkout'
    hook.write_text('#!/bin/sh\nexit 1\n')
    hook.chmod(0o755)
    result = launch(repository, '-w', 'retained')
    workspace = repository / '.worktrees/retained'
    assert result.returncode == 2
    assert f'Cannot create worktree at {workspace}' in result.stderr
    assert 'Branch pax-retained could not be removed' in result.stderr
    assert (workspace / 'tracked.txt').read_text() == 'committed'
    assert git(workspace, 'branch', '--show-current') == 'pax-retained'


def test_exclude_write_failure_reports_retained_worktree(repository: Path, launch: Launcher) -> None:
    hook = repository / '.git/hooks/post-checkout'
    hook.write_text('#!/bin/sh\nexclude=$(git rev-parse --git-path info/exclude)\nrm "$exclude"\nmkdir "$exclude"\n')
    hook.chmod(0o755)
    result = launch(repository, '-w', 'retained')
    workspace = repository / '.worktrees/retained'
    assert result.returncode == 2
    assert f'Worktree kept at {workspace}, but could not update Git excludes' in result.stderr
    assert (workspace / 'tracked.txt').read_text() == 'committed'
    assert git(workspace, 'branch', '--show-current') == 'pax-retained'


@pytest.mark.parametrize(
    'name', ['../escape', '/absolute', 'nested/name', 'back\\slash', '..', '-b', 'bad name', 'bad.name']
)
def test_invalid_names_are_parser_errors(repository: Path, launch: Launcher, name: str) -> None:
    result = launch(repository, f'--worktree={name}')
    assert result.returncode == 2
    assert 'error: Worktree names' in result.stderr
    assert 'Traceback' not in result.stderr
    assert not (repository / '.worktrees').exists()


@pytest.mark.parametrize(
    'args', [['--resume'], ['--resume=session'], ['--agent=mod:agent'], ['config', 'show'], ['plugins', 'list']]
)
def test_worktree_rejects_incompatible_commands(repository: Path, launch: Launcher, args: list[str]) -> None:
    result = launch(repository, '--worktree=feature', *args)
    assert result.returncode == 2
    assert 'cannot be combined' in result.stderr
    assert not (repository / '.worktrees').exists()
    assert not (repository / 'config.db').exists()


@pytest.mark.parametrize('name', ['', 'feature'])
def test_existing_pax_branch_does_not_block_worktrees(
    repository: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Git refs are paths: with a `pax` branch, a `pax/...` branch could never be created."""
    git(repository, 'branch', 'pax')
    monkeypatch.chdir(repository)
    worktree = open_worktree(name=name)
    assert worktree.created
    assert worktree.branch == f'pax-{worktree.path.name}'
    assert git(worktree.path, 'branch', '--show-current') == worktree.branch


def test_the_pax_branch_wins_over_a_former_clai_one(repository: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With both, the `pax-NAME` branch is checked out, not a `clai-NAME` one from before; local Git only, no model request."""
    git(repository, 'branch', 'pax-feature')
    git(repository, 'branch', 'clai-feature')
    monkeypatch.chdir(repository)
    assert open_worktree(name='feature').branch == 'pax-feature'


@pytest.mark.parametrize('branch', ['pax-feature', 'clai-feature'])
def test_existing_branch_is_checked_out(repository: Path, monkeypatch: pytest.MonkeyPatch, branch: str) -> None:
    git(repository, 'branch', branch)
    kept = git(repository, 'rev-parse', branch)
    git(repository, 'commit', '--allow-empty', '-m', 'Advance main')
    monkeypatch.chdir(repository)
    worktree = open_worktree(name='feature')
    assert worktree == Worktree(
        path=repository / '.worktrees/feature', branch=branch, head=kept, created=True, new_branch=False
    )
    assert git(worktree.path, 'rev-parse', 'HEAD') == kept


def test_existing_branch_checked_out_elsewhere_is_kept(repository: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    git(repository, 'worktree', 'add', '-b', 'pax-feature', str(repository.parent / 'elsewhere'))
    monkeypatch.chdir(repository)
    with pytest.raises(ValueError, match="'pax-feature' is already used by worktree"):
        open_worktree(name='feature')
    assert git(repository, 'branch', '--list', 'pax-feature')
    assert not (repository / '.worktrees/feature').exists()


def test_hand_deleted_worktree_is_checked_out_again(repository: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`rm -rf .worktrees/NAME` leaves Git's registration behind; the branch and its commits come back."""
    monkeypatch.chdir(repository)
    first = open_worktree(name='feature')
    (first.path / 'work.txt').write_text('committed')
    git(first.path, 'add', 'work.txt')
    git(first.path, 'commit', '-m', 'Work')
    work = git(first.path, 'rev-parse', 'HEAD')
    shutil.rmtree(first.path)
    assert open_worktree(name='feature') == replace(first, head=work, new_branch=False)
    assert (first.path / 'work.txt').read_text() == 'committed'


def test_symlink_loop_is_a_clean_error(repository: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loop = repository / '.worktrees/loop'
    loop.parent.mkdir()
    loop.symlink_to(loop)
    monkeypatch.chdir(repository)
    with pytest.raises(ValueError, match='Cannot create worktree'):
        open_worktree(name='loop')
    assert not git(repository, 'branch', '--list', 'pax-loop')


def test_git_made_worktree_is_reopened_and_excluded(repository: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A detached checkout from plain `git worktree add` is reused, and stops showing in `git status`."""
    path = repository / '.worktrees/loose'
    git(repository, 'worktree', 'add', '--detach', str(path))
    assert '.worktrees' in git(repository, 'status', '--porcelain')
    monkeypatch.chdir(repository)
    head = git(repository, 'rev-parse', 'HEAD')
    assert open_worktree(name='loose') == Worktree(path=path, branch='detached HEAD', head=head, created=False)
    assert '.worktrees' not in git(repository, 'status', '--porcelain')


@pytest.fixture
def pax_calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The arguments of each Git call Pax makes from here on; the calls still run."""
    calls: list[list[str]] = []
    run = subprocess.run

    def record(
        args: list[str],
        *,
        check: bool,
        capture_output: bool = False,
        text: bool = False,
        encoding: str | None = None,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if env is not None:  # The helper above passes no environment.
            calls.append(args[1:])
        return run(
            args, check=check, capture_output=capture_output, text=text, encoding=encoding, env=env, timeout=timeout
        )

    monkeypatch.setattr(subprocess, 'run', record)
    return calls


def after_shared_options(calls: list[list[str]]) -> list[list[str]]:
    """What follows the shared options in each call, once every call is known to start with them."""
    shared = list(git_options(hooks=True))
    for args in calls:
        assert args[: len(shared)] == shared, args
    return [args[len(shared) :] for args in calls]


def commands_with_hooks_on(calls: list[list[str]]) -> list[list[str]]:
    """The commands of calls that pass the shared options and no further `-c`."""
    commands = after_shared_options(calls)
    assert all(command[0] != '-c' for command in commands), commands
    return commands


def marking_hook(repository: Path, *, status: int = 0) -> Path:
    """Give `repository` a `post-checkout` hook that writes the returned file, then exits with `status`."""
    marker = repository.parent / 'post-checkout-ran'
    hook = repository / '.git/hooks/post-checkout'
    hook.write_text(f'#!/bin/sh\ntouch "{marker.as_posix()}"\nexit {status}\n')
    hook.chmod(0o755)
    return marker


def test_open_worktree_passes_git_options_and_runs_the_checkout_hook(
    repository: Path, pax_calls: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = marking_hook(repository)
    monkeypatch.chdir(repository)

    worktree = open_worktree(name='task')

    assert marker.exists()
    commands = commands_with_hooks_on(pax_calls)
    assert ['branch', 'pax-task', 'HEAD'] in commands
    assert ['worktree', 'add', '--', str(worktree.path), 'pax-task'] in commands

    pax_calls.clear()
    assert not open_worktree(name='task').created
    assert commands_with_hooks_on(pax_calls)


def test_new_worktree_passes_git_options_and_runs_the_checkout_hook(
    repository: Path, pax_calls: list[list[str]]
) -> None:
    marker = marking_hook(repository)

    worktree = new_worktree(repo=repository, branch='feature', base='')

    assert marker.exists()
    head = git(repository, 'rev-parse', 'HEAD')
    add = ['-C', str(repository), 'worktree', 'add', '--no-track', '-b', 'feature', '--', str(worktree.path), head]
    assert add in commands_with_hooks_on(pax_calls)


def test_failed_checkout_tries_to_delete_the_branch(
    repository: Path, pax_calls: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    marking_hook(repository, status=1)
    monkeypatch.chdir(repository)

    with pytest.raises(ValueError, match='Cannot create worktree'):
        open_worktree(name='task')

    assert commands_with_hooks_on(pax_calls)[-1] == ['branch', '-d', '--', 'pax-task']


def test_repository_lookups_and_clones_pass_git_options(
    repository: Path, pax_calls: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(repository)
    clone = repository.parent / 'clone'

    assert repository_root(repository) == repository
    assert current_worktree() is None
    clone_or_fetch(url=repository.as_uri(), path=clone)
    clone_or_fetch(url=repository.as_uri(), path=clone)
    assert not holds_work(clone)

    assert len(commands_with_hooks_on(pax_calls)) == 6


def test_exit_checks_pass_each_shared_option_once_with_hooks_off(
    repository: Path, pax_calls: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    worktree = Worktree(
        path=repository,
        branch='main',
        head=git(repository, 'rev-parse', 'HEAD'),
        created=False,
        remove_if_pushed=True,
    )
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)

    offer_worktree_cleanup(worktree=worktree)

    root = str(repository)
    assert pax_calls == [
        [*git_options(), *command]
        for command in (
            ['--no-optional-locks', '-C', root, 'status', '--porcelain'],
            ['-C', root, 'rev-parse', 'HEAD'],
            ['-C', root, 'rev-list', '--max-count=1', 'HEAD', '--not', '--remotes'],
        )
    ]


def test_linked_worktrees_of_a_bare_repository_are_listed_and_removed(
    repository: Path, pax_calls: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    bare = repository.parent / 'bare.git'
    git(repository, 'clone', '--bare', str(repository), str(bare))
    at_exit, removed = repository.parent / 'at exit', repository.parent / 'removed'
    git(bare, 'worktree', 'add', '-b', 'at-exit', str(at_exit))
    git(bare, 'worktree', 'add', '-b', 'removed', str(removed))
    head = git(at_exit, 'rev-parse', 'HEAD')
    monkeypatch.setattr('sys.stdin.isatty', lambda: True)

    assert is_linked_worktree(path=at_exit)
    monkeypatch.chdir(at_exit)
    offer_worktree_cleanup(
        worktree=Worktree(
            path=at_exit, branch='at-exit', head=head, created=True, new_branch=True, remove_if_unchanged=True
        )
    )
    # Run from inside the checkout being removed, so deleting its branch must not depend on that folder.
    monkeypatch.chdir(removed)
    remove_worktree(path=removed, branch='removed')

    assert not at_exit.exists() and not removed.exists()
    assert git(bare, 'branch', '--list', 'at-exit', 'removed') == ''
    after_shared_options(pax_calls)
    on_repository = [args[args.index('--git-dir') + 1 :] for args in pax_calls if '--git-dir' in args]
    assert [(args[0], args[1]) for args in on_repository] == [
        (str(bare), command) for command in ('worktree', 'worktree', 'branch', 'worktree', 'branch')
    ]

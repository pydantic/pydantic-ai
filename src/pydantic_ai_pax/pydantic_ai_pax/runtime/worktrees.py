"""Git worktrees for isolated CLI workspaces."""

import asyncio
import os
import re
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.git_command import git_options, without_api_keys
from pydantic_ai_pax.runtime.processes import git_executable
from pydantic_ai_pax.ui.menus.worktree_cleanup import ask_removal
from pydantic_ai_pax.ui.stderr_relay import terminal_stderr


@dataclass(frozen=True, kw_only=True)
class Worktree:
    """The linked checkout Pax starts in, as it was at launch."""

    path: Path
    branch: str
    head: str
    """The commit checked out at launch; a different one on exit counts as a change."""
    created: bool
    """Whether this launch added the checkout."""
    new_branch: bool = False
    """Whether this launch also created `branch`, so exit deletes it with an unchanged checkout."""
    remove_if_unchanged: bool = False
    """Whether an interactive exit removes the checkout without asking when nothing changed."""
    remove_if_pushed: bool = False
    """Whether an interactive exit removes the checkout without asking when it is clean with no unpushed commits."""

    @property
    def notice(self) -> str:
        """The launch line naming the checkout and its branch."""
        opened = 'Worktree' if self.created else 'Reopened worktree'
        if self.remove_if_unchanged:
            on_exit = f'Removed on exit if unchanged{", or if clean and pushed" if self.remove_if_pushed else ""}.'
        elif self.remove_if_pushed:
            on_exit = 'Removed on exit if clean and pushed, otherwise kept unless removal is confirmed.'
        else:
            on_exit = 'Kept unless removal is confirmed on exit.'
        return f'{opened}: {self.path} (branch: {self.branch}). {on_exit}'


def open_worktree(*, name: str) -> Worktree:
    """Reopen `.worktrees/NAME`, or check it out on `pax-NAME`, reusing that branch (or a former `clai-NAME`) if it exists."""
    name = name or _generated_name()
    if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name) is None:
        raise ValueError('Worktree names must start with a letter or digit and contain only letters, digits, - or _.')
    try:
        root = Path(_git('rev-parse', '--show-toplevel'))
        exclude = Path(_git('rev-parse', '--git-path', 'info/exclude'))
        contents = exclude.read_bytes() if exclude.exists() else b''
        path = root / '.worktrees' / name
        registered = os.path.realpath(path) in _registered_worktrees()
        if registered and path.exists():
            branch = _git('-C', str(path), 'branch', '--show-current') or 'detached HEAD'
            worktree = Worktree(
                path=path, branch=branch, head=_git('-C', str(path), 'rev-parse', 'HEAD'), created=False
            )
        elif path.exists():
            raise ValueError(f'Cannot create worktree: {path} exists but is not a Git worktree. Pick another name.')
        else:
            if registered:
                _git('worktree', 'prune')  # The checkout was deleted by hand; Git still lists it until pruned.
            worktree = _check_out(path=path, name=name)
        # Also when reopening: a worktree made with plain `git worktree add` has no exclude entry yet.
        _exclude_worktrees(exclude, contents, kept=path)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f'Cannot create worktree: {exc.stderr.strip()}') from exc
    except OSError as exc:
        raise ValueError(f'Cannot create worktree: {exc}') from exc
    return worktree


def _exclude_worktrees(exclude: Path, contents: bytes, *, kept: Path) -> None:
    """Add `/.worktrees/` to the repository's Git excludes, so its checkouts never show as untracked files."""
    if b'/.worktrees/' in contents.splitlines():
        return
    try:
        exclude.parent.mkdir(parents=True, exist_ok=True)
        with exclude.open('ab') as file:
            file.write(b'\n/.worktrees/\n')
    except OSError as exc:
        raise ValueError(f'Worktree kept at {kept}, but could not update Git excludes: {exc}') from exc


def add_worktree(*, repo: Path, path: Path, branch: str, base: str) -> Worktree:
    """Check out a new `branch` from `base` at `path`, a linked worktree of `repo`; `ValueError` when Git refuses.

    The branch tracks nothing, so a push names its own upstream. A checkout in `repo`'s own
    `.worktrees/`, where `pax --worktree` puts them, is added to Git's excludes as that does.
    """
    try:
        _git('-C', str(repo), 'worktree', 'add', '--no-track', '-b', branch, '--', str(path), base)
        head = _git('-C', str(path), 'rev-parse', 'HEAD')
        if path.parent == repo / '.worktrees':
            exclude = repo / _git('-C', str(repo), 'rev-parse', '--git-path', 'info/exclude')
            _exclude_worktrees(exclude, exclude.read_bytes() if exclude.exists() else b'', kept=path)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f'Cannot create worktree: {exc.stderr.strip()}') from exc
    except OSError as exc:
        raise ValueError(f'Cannot create worktree: {exc}') from exc
    return Worktree(path=path, branch=branch, head=head, created=True, new_branch=True)


def new_worktree(*, repo: Path, branch: str, base: str) -> Worktree:
    """Check out a new `branch` from `base` in `.worktrees/` of the checkout `repo` is in, where `pax --worktree` puts them.

    The folder is the branch with anything but letters, digits, `.`, `-`, and `_` turned into `-`. Without
    a branch, the name is generated and the branch is `pax-NAME`, as with `--worktree` without NAME; without
    a base, it is the checkout's `HEAD`. Raises `ValueError` outside Git, or when the folder exists or Git refuses.
    """
    root = repository_root(repo)
    if branch:
        try:
            _git('-C', str(root), 'check-ref-format', '--branch', branch)
        except subprocess.CalledProcessError as exc:
            raise ValueError(f'Cannot create worktree: {exc.stderr.strip()}') from exc
        try:
            _git('-C', str(root), 'show-ref', '--verify', '--quiet', f'refs/heads/{branch}')
        except subprocess.CalledProcessError:
            pass
        else:
            raise ValueError(f'Cannot create worktree: branch {branch} already exists. Pick another name.')
        folder = re.sub(r'[^A-Za-z0-9._-]+', '-', branch)
    else:
        folder = _generated_name()
        branch = f'pax-{folder}'
    path = root / '.worktrees' / folder
    if path.exists():
        raise ValueError(f'Cannot create worktree: {path} already exists. Pick another name.')
    return add_worktree(repo=root, path=path, branch=branch, base=commit_of(repo=root, ref=base, remote=False))


def _generated_name() -> str:
    return f'worktree-{uuid4().hex[:8]}'


def repository_root(path: Path) -> Path:
    """The top of the Git checkout `path` is in; `ValueError` outside one."""
    try:
        return Path(_git('-C', str(path), 'rev-parse', '--show-toplevel')).resolve()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f'{path} is not in a Git repository.') from exc


def clone_or_fetch(*, url: str, path: Path) -> None:
    """Clone `url` into `path`, or fetch `origin` there when an earlier clone is in place; `ValueError` when Git fails."""
    try:
        if (path / '.git').exists():
            _git('-C', str(path), 'fetch', '--quiet', '--prune', 'origin')
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            _git('clone', '--quiet', '--', url, str(path))
    except subprocess.CalledProcessError as exc:
        raise ValueError(f'Cannot fetch {url}: {exc.stderr.strip()}') from exc
    except OSError as exc:
        raise ValueError(f'Cannot fetch {url}: {exc}') from exc


def commit_of(*, repo: Path, ref: str, remote: bool) -> str:
    """The commit `ref` names in `repo`, preferring the `origin` branch in a clone; empty `ref` means its `HEAD`.

    A clone's `HEAD` is `origin`'s default branch as of the last fetch. Raises `ValueError` when it names nothing.
    """
    if remote:
        names = [f'origin/{ref}', ref] if ref else ['origin/HEAD']
    else:
        names = [ref or 'HEAD']
    for name in names:
        try:
            return _git('-C', str(repo), 'rev-parse', '--verify', '--quiet', '--end-of-options', f'{name}^{{commit}}')
        except (OSError, subprocess.CalledProcessError):
            continue
    raise ValueError(f'{ref or "HEAD"} is not a branch, tag, or commit in {repo}.')


def remove_worktree(*, path: Path, branch: str | None = None) -> None:
    """Remove the linked worktree at `path` and its uncommitted changes, then `branch` if given; `ValueError` if Git refuses."""
    try:
        repo = _common_repository(_common_directory(path=path))
        _git(*repo, 'worktree', 'remove', '--force', '--', str(path))
        if branch is not None:
            _git(*repo, 'branch', '-D', '--', branch)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f'Cannot remove worktree {path}: {exc.stderr.strip()}') from exc
    except OSError as exc:
        raise ValueError(f'Cannot remove worktree {path}: {exc}') from exc


def is_linked_worktree(*, path: Path) -> bool:
    """Whether `git worktree list` shows `path` as a linked worktree, on any branch or none."""
    try:
        common = _common_directory(path=path)
        listing = _git(*_common_repository(common), 'worktree', 'list', '--porcelain')
    except (OSError, subprocess.CalledProcessError):
        return False
    target = os.path.realpath(path)
    # The first entry is the repository's own checkout, which is not a linked worktree. A NUL-delimited listing
    # would need Git 2.36 or newer, so a folder name with a newline never matches.
    return any(
        os.path.realpath(line.removeprefix('worktree ')) == target
        for entry in listing.split('\n\n')[1:]
        for line in entry.splitlines()
        if line.startswith('worktree ')
    )


def holds_work(repo: Path) -> bool:
    """Whether `repo` has linked worktrees, or commits only its own refs reach; `True` when Git fails."""
    try:
        return '\nworktree ' in _git('-C', str(repo), 'worktree', 'list', '--porcelain') or bool(
            _git('-C', str(repo), 'rev-list', '-n1', '--all', 'HEAD', '--not', '--remotes')
        )
    except (OSError, subprocess.CalledProcessError):
        return True


def _check_out(*, path: Path, name: str) -> Worktree:
    """Add the checkout on `pax-NAME`, or an existing `clai-NAME` from before, creating `pax-NAME` from `HEAD` if neither exists."""
    # Flat on purpose: Git refs are paths, so a nested `pax/NAME` cannot coexist with a user's `pax` branch.
    branch = next((b for b in (f'pax-{name}', f'clai-{name}') if _git('branch', '--list', b)), f'pax-{name}')
    new_branch = not _git('branch', '--list', branch)
    if new_branch:
        _git('branch', branch, 'HEAD')
    try:
        _git('worktree', 'add', '--', str(path), branch)
    except (OSError, subprocess.CalledProcessError) as exc:
        if not new_branch:
            raise
        try:
            _git('branch', '-d', '--', branch)
        except (OSError, subprocess.CalledProcessError) as cleanup:
            raise ValueError(
                f'Cannot create worktree at {path}: {exc}. Branch {branch} could not be removed: {cleanup}'
            ) from cleanup
        raise
    head = _git('-C', str(path), 'rev-parse', 'HEAD')
    return Worktree(path=path, branch=branch, head=head, created=True, new_branch=new_branch)


def _registered_worktrees() -> set[str]:
    # `realpath`, not `Path.resolve`: it never raises, even on a symlink loop planted at `.worktrees/NAME`.
    listing = _git('worktree', 'list', '--porcelain').splitlines()
    return {os.path.realpath(line.removeprefix('worktree ')) for line in listing if line.startswith('worktree ')}


def current_worktree() -> Worktree | None:
    """The linked worktree the working directory is in, or `None` in a main checkout or outside Git."""
    try:
        # One Git call on every interactive launch; `--abbrev-ref HEAD` prints the branch, or `HEAD` when detached.
        root, common, git_dir, head, branch = _git(
            'rev-parse', '--show-toplevel', '--git-common-dir', '--absolute-git-dir', 'HEAD', '--abbrev-ref', 'HEAD'
        ).splitlines()
    except (OSError, subprocess.CalledProcessError):
        return None
    if Path(git_dir).resolve() == Path(common).resolve():
        return None
    branch = 'detached HEAD' if branch == 'HEAD' else branch
    return Worktree(path=Path(root).resolve(), branch=branch, head=head, created=False)


def offer_worktree_cleanup(
    *,
    worktree: Worktree | None,
    read_remove_commands: Callable[[], Mapping[str, Sequence[str]]] | None = None,
    store: SettingsStore | None = None,
) -> None:
    """After interactive shutdown, remove a checkout with nothing to lose, or offer to remove a changed one.

    Nothing to lose is an unchanged checkout marked `remove_if_unchanged`, or a clean one marked
    `remove_if_pushed` whose commits are all on a remote-tracking branch and that a readable saved
    choice does not keep. Uncommitted or untracked files, or a commit other than the one at launch,
    count as changes. Other unchanged checkouts are kept without asking. By default, a confirmed
    removal keeps the branch and dirty files. A registered command owns explicitly confirmed removal
    for its repository only. `read_remove_commands` reads configuration only when a changed checkout
    needs a prompt.
    """
    if worktree is None or not sys.stdin.isatty():
        return
    root = str(worktree.path)
    try:
        clean = not _git('--no-optional-locks', '-C', root, 'status', '--porcelain', hooks=False)
        unchanged = clean and _git('-C', root, 'rev-parse', 'HEAD', hooks=False) == worktree.head
        removable = (
            clean
            and worktree.remove_if_pushed
            and not _git('-C', root, 'rev-list', '--max-count=1', 'HEAD', '--not', '--remotes', hooks=False)
        )
    except (OSError, subprocess.CalledProcessError):
        return
    if unchanged and worktree.remove_if_unchanged:
        _remove(worktree, keep_branch=False)
        return
    if unchanged and not removable:
        return
    kept = kept_checkout(worktree.path, store=store)
    if kept:
        print(f'Worktree kept at {root}.')
    elif removable and kept is False:
        _remove(worktree, keep_branch=True)
    elif not unchanged:
        _offer_changed_worktree_cleanup(worktree=worktree, read_remove_commands=read_remove_commands, store=store)


def _offer_changed_worktree_cleanup(
    *,
    worktree: Worktree,
    read_remove_commands: Callable[[], Mapping[str, Sequence[str]]] | None,
    store: SettingsStore | None,
) -> None:
    """Confirm changed-checkout removal, saving a choice to keep this checkout without asking again."""
    root = str(worktree.path)
    try:
        remove_commands: Mapping[str, Sequence[str]] = (
            read_remove_commands() if read_remove_commands is not None else {}
        )
    except (OSError, ValueError) as exc:
        print(f'Cannot read removal commands for {root}; using Git cleanup: {exc}', file=sys.stderr)
        remove_commands = {}
    custom: tuple[Path, list[str]] | None = None
    if remove_commands:
        try:
            common = _common_directory(path=worktree.path)
            registered = remove_commands.get(str(common))
            if registered is not None:
                custom = _prepare_removal_command(path=worktree.path, common=common, command=registered)
        except (OSError, subprocess.CalledProcessError, UnicodeDecodeError) as exc:
            print(f'Worktree kept at {root}: cannot prepare removal command: {exc}', file=sys.stderr)
            return
    details = f'{root}\nThe branch will be kept. Git refuses to remove uncommitted files.'
    if custom is not None:
        details = f'{root}\nRegistered removal command: {custom[1]!r}\nIt may delete the branch and uncommitted files.'
    try:
        answer = asyncio.run(ask_removal(details))
    except (EOFError, KeyboardInterrupt):
        answer = 'keep'
        print()
    if answer == 'never':
        _keep_checkout(worktree.path, store=store)
    if answer != 'remove':
        print(f'Worktree kept at {root}.')
        return
    if custom is not None:
        _remove_with_command(path=worktree.path, repo=custom[0], command=custom[1])
    else:
        _remove(worktree, keep_branch=True)


def _checkout_identity(path: Path) -> str:
    # Git recreates this file for a new checkout, even if it reuses the path and branch.
    identity = (path / '.git').stat()
    return f'{identity.st_dev}:{identity.st_ino}:{identity.st_mtime_ns}'


def kept_checkout(path: Path, *, store: SettingsStore | None) -> bool | None:
    """Whether a saved choice keeps the checkout, or `None` when it cannot be read.

    An unreadable preference removes nothing without asking, and still lets the user choose whether to
    remove a changed checkout.
    """
    if store is None:
        return False
    try:
        return store.kept_worktree(path) == _checkout_identity(path)
    except (OSError, sqlite3.Error) as exc:
        print(f'Cannot read worktree cleanup preference for {path}: {exc}', file=sys.stderr)
        return None


def _keep_checkout(path: Path, *, store: SettingsStore | None) -> None:
    """A failed save keeps the checkout for this exit and reports that it could not remember the choice."""
    if store is None:
        return
    try:
        store.keep_worktree(path, checkout=_checkout_identity(path))
    except (OSError, sqlite3.Error) as exc:
        print(f'Cannot save worktree cleanup preference for {path}: {exc}', file=sys.stderr)


def _remove_with_command(*, path: Path, repo: Path, command: list[str]) -> None:
    """Let a user-confirmed command own removal, with the restored terminal and no Git fallback."""
    original = Path.cwd()
    try:
        os.chdir(repo)
        subprocess.run(command, check=True, stderr=terminal_stderr())
    except (OSError, subprocess.CalledProcessError, KeyboardInterrupt) as exc:
        detail = 'interrupted' if isinstance(exc, KeyboardInterrupt) else str(exc)
        print(f'Worktree removal command {command!r} failed for {path}: {detail}', file=sys.stderr)
    else:
        if path.exists():
            print(
                f'Worktree removal command {command!r} completed without removing the worktree at {path}.',
                file=sys.stderr,
            )
        else:
            print(f'Removed worktree {path}.')
    finally:
        if original.exists():
            os.chdir(original)


def _remove(worktree: Worktree, *, keep_branch: bool) -> None:
    """Remove the checkout without `--force`, and report a refusal.

    With `keep_branch`, report the removal too. Without it, also delete a branch this launch created.
    """
    root = str(worktree.path)
    original = Path.cwd()
    try:
        common = _common_directory(path=worktree.path)
        # Run outside the checkout so successful removal leaves a valid working directory.
        os.chdir(common.parent)
        _git(*_common_repository(common), 'worktree', 'remove', '--', root)
    except (OSError, subprocess.CalledProcessError) as exc:
        os.chdir(original)
        detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        print(f'Worktree kept at {root}: {detail}', file=sys.stderr)
        return
    if keep_branch:
        print(f'Removed worktree {root}. Branch kept.')
    elif worktree.new_branch:
        try:
            # `-d`, not `-D`: Git keeps a branch that is not merged into the main checkout's `HEAD`.
            _git(*_common_repository(common), 'branch', '-d', '--', worktree.branch)
        except (OSError, subprocess.CalledProcessError):
            pass  # A kept branch loses nothing; it is `git branch -d` away.


def _common_directory(*, path: Path) -> Path:
    """Anchor Git's potentially relative common directory to the checkout that reported it."""
    return (path / _git('-C', str(path), 'rev-parse', '--git-common-dir')).resolve()


def _common_repository(common: Path) -> tuple[str, ...]:
    """Git options that run a command on the common directory `common`, from inside it."""
    # `--git-dir` names the repository; `-C` keeps the command running after its checkout is removed.
    return '-C', str(common), '--git-dir', str(common)


def _prepare_removal_command(*, path: Path, common: Path, command: Sequence[str]) -> tuple[Path, list[str]]:
    """Derive the main Git location and substitute whole-token command arguments."""
    # A NUL-delimited worktree listing would require Git 2.36 or newer.
    bare = _git(*_common_repository(common), 'rev-parse', '--is-bare-repository') == 'true'
    repo = common if bare or common.name != '.git' else common.parent
    values = {
        '{path}': str(path),
        '{branch}': _git('-C', str(path), 'branch', '--show-current'),
        '{repo}': str(repo),
    }
    return repo, [values.get(arg, arg) for arg in command]


def _git(*args: str, hooks: bool = True) -> str:
    """Run Git with Pax's shared options, leaving the repository's hooks on unless `hooks` is false."""
    return subprocess.run(
        [git_executable(), *git_options(hooks=hooks), *args],
        check=True,
        capture_output=True,
        env=without_api_keys(os.environ),
        text=True,
        # Git for Windows emits UTF-8; POSIX Git preserves path/ref bytes for Python's locale decoder.
        encoding='utf-8' if sys.platform == 'win32' else None,
    ).stdout.removesuffix('\n')

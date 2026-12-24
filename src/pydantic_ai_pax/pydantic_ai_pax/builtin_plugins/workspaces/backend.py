"""What every kind of workspace implements, and the `local-worktree` backend: a Git worktree on this machine."""

import hashlib
import re
import secrets
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import unquote

from anyio import to_thread

from pydantic_ai_pax.builtin_plugins.workspaces.kinds import WorktreeKind
from pydantic_ai_pax.builtin_plugins.workspaces.registry import Workspace
from pydantic_ai_pax.config.private_files import file_lock
from pydantic_ai_pax.plugins.git import remove_checkout
from pydantic_ai_pax.runtime.worktrees import (
    add_worktree,
    clone_or_fetch,
    commit_of,
    holds_work,
    is_linked_worktree,
    remove_worktree,
    repository_root,
)

_SCP_URL = re.compile(r'\A[\w.-]+@[\w.-]+:')
"""Git's scp-like syntax, `git@github.com:owner/repo.git`."""


def is_url(repo: str) -> bool:
    """Whether `repo` is a URL to clone rather than a local path."""
    return '://' in repo or _SCP_URL.match(repo) is not None


def repo_slug(repo: str) -> str:
    """The repository's name in lowercase letters, digits, and hyphens, from the last part of its path or URL."""
    name = re.split(r'[/:\\]', repo.rstrip('/\\'))[-1].removesuffix('.git')
    return re.sub(r'[^a-z0-9]+', '-', unquote(name).lower()).strip('-')[:32] or 'repo'


@dataclass(frozen=True, kw_only=True)
class Checkout:
    """Where a new workspace's files are."""

    path: Path
    root: Path
    """The folder its checkout was made in."""
    branch: str


class Backend(Protocol):
    """What a kind of workspace does: make the files, and remove them again.

    The local Git worktree is the first. Its sessions run in this Pax, in the checkout, as any other does.
    """

    async def create(self, *, workspace_id: str, kind: WorktreeKind, repo: str, ref: str) -> Checkout:
        """Make the workspace's files: `repo` checked out from `ref` on a new branch; `ValueError` when that fails."""
        ...

    async def destroy(self, workspace: Workspace, *, branch: bool = False) -> None:
        """Remove the workspace's files, and its branch with `branch`; `ValueError` when they are not where they go."""
        ...


@dataclass(kw_only=True)
class LocalWorktrees:
    """`local-worktree`: a linked Git worktree of a local repository, or of a clone Pax keeps under `clones`."""

    clones: Path

    async def create(self, *, workspace_id: str, kind: WorktreeKind, repo: str, ref: str) -> Checkout:
        remote = is_url(repo)
        if remote:
            source = self._clone(repo)
        else:
            source = await to_thread.run_sync(repository_root, Path(repo).expanduser().resolve())
        root = Path(kind.root).expanduser() if kind.root else source / '.worktrees'
        path = root / workspace_id
        branch = f'{kind.branch_prefix}{workspace_id}'

        def check_out() -> None:
            with _clone_lock(source) if remote else nullcontext():
                if remote:
                    clone_or_fetch(url=repo, path=source)
                commit = commit_of(repo=source, ref=ref, remote=remote)
                if path.exists():
                    raise ValueError(f'{path} already exists.')
                root.mkdir(parents=True, exist_ok=True)
                add_worktree(repo=source, path=path, branch=branch, base=commit)

        await to_thread.run_sync(check_out)
        return Checkout(path=path.resolve(), root=root.resolve(), branch=branch)

    async def destroy(self, workspace: Workspace, *, branch: bool = False) -> None:
        """Also delete the clone a remote repository's workspace was made from, once it holds no worktree or unpushed work."""
        path, root = workspace.path.resolve(), workspace.root.resolve()
        if path.parent != root or path.name != workspace.id:
            raise ValueError(f'Refusing to remove {path}: it is not the folder of workspace {workspace.id} in {root}.')
        clone = self._clone(workspace.repo) if is_url(workspace.repo) else None

        def remove() -> None:
            if path.exists():
                # `git worktree remove` already refuses an unlisted folder and the repository's own checkout. Checking
                # first keeps the refusal to this one message, before `remove_worktree` runs `_common_directory`, which
                # fails with a different Git error depending on where the folder is.
                if not is_linked_worktree(path=path):
                    raise ValueError(f'Refusing to remove {path}: Git does not list it as a worktree.')
                remove_worktree(path=path, branch=workspace.branch if branch else None)
            if clone is not None:
                with suppress(ValueError):  # Another Pax is using the clone, so it stays.
                    _prune(clone)

        await to_thread.run_sync(remove)

    def _clone(self, repo: str) -> Path:
        return self.clones / f'{repo_slug(repo)}-{hashlib.sha256(repo.encode()).hexdigest()[:10]}'


def _prune(clone: Path) -> None:
    """Delete `clone` if it holds no work: moved aside first, so a deletion cut short never leaves a broken clone."""
    with _clone_lock(clone, timeout=0):
        if not clone.exists() or holds_work(clone):
            return
        doomed = clone.with_name(f'{clone.name}.deleting-{secrets.token_hex(4)}')
        try:
            clone.rename(doomed)  # Fails while a file in it is open on Windows; the clone then stays as it is.
        except OSError:
            return
    with suppress(OSError):
        remove_checkout(doomed)


@contextmanager
def _clone_lock(clone: Path, *, timeout: float = 20) -> Generator[None]:
    """Keep other Pax processes from adding a worktree to `clone` or deleting it; `ValueError` when it stays busy."""
    try:
        # Beside the clones, not among them, and kept: a process may be waiting on it when the clone goes.
        with file_lock(clone.parent / '.locks' / f'{clone.name}.lock', timeout=timeout):
            yield
    except sqlite3.OperationalError:
        raise ValueError(f'Another Pax is using {clone}. Try again.') from None

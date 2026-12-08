"""Whether you trust the folder a session works in, decided once per repository and kept in your settings.

Every folder starts untrusted. The interactive shell asks the first time it starts in one (`ui/menus/trust_prompt.py`),
and `/trust` changes the answer later. The answer sets the `authority` of the session's `LocalWorkspace`: trusted, the
folder's files are `'operator'`, as yours; untrusted, they are `'none'`, the repository's. Either way the agent reads,
edits and runs code there as before: trust decides only the voice the folder's own files reach the model in.

The answer is kept in the user's settings database, never in the repository, so a repository cannot trust itself;
and nothing the repository holds is read to decide whether to ask. Inside a Git repository it is kept for the
repository's main checkout, so its worktrees and subdirectories share it, while a repository nested inside it (a
submodule, a clone) gets its own. Outside a repository it is kept for the folder and covers its subfolders. In your
home folder, or the filesystem root, it holds for the session only, so Pax asks again next time.

Harness `RepoContext` and `Skills` read `Workspace.authority`: an untrusted folder's instruction files and skills
reach the model as the repository's, not in the instructions. TODO(#11839): disk sub-agents don't read it yet, so an
untrusted folder's agents still load as before. TODO: a `/sandbox` conversation's workspace comes from the sandbox
plugin, which doesn't take this decision yet.
"""

import contextlib
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Generic, Self, TypeVar

from pydantic_ai.capabilities import AbstractCapability, AgentCapability, LocalWorkspace, WrapperCapability
from pydantic_ai.messages import Authority
from pydantic_ai.tools import RunContext
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef
from pydantic_ai_pax.config import TrustLevel
from pydantic_ai_pax.config.project_settings import PROJECT_FILES, repository_directories
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.mcp.store import CLAUDE_MCP_FILE, PAX_MCP_FILES
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

_INSTRUCTION_FILES = ('AGENTS.md', 'CLAUDE.md')
"""What `repo_context` loads from each folder: the first of these it finds there."""
_SKILL_FOLDERS = (Path('.agents') / 'skills', Path('.claude') / 'skills')
_AGENT_FOLDERS = (Path('.agents') / 'agents', Path('.claude') / 'agents', Path('.codex') / 'agents')
_APPROVED_SEPARATELY: tuple[tuple[tuple[Path, ...], str, str | None], ...] = (
    (PROJECT_FILES, '/project approve, /plugins enable', None),
    (PAX_MCP_FILES, '/mcp trust', 'MCP servers'),
    ((CLAUDE_MCP_FILE,), '/mcp trust', 'MCP servers'),
)
"""Repository files that wait for their own approval, trusted or not: `(candidates, command, prompt label)`.

When `prompt label` is `None`, the matched candidate's POSIX path is shown.
"""
_PROJECT_FILE_LABELS = frozenset(path.as_posix() for path in PROJECT_FILES)

DepsT = TypeVar('DepsT')


def folder_pax_picked(session_folder: Path, agent_folder: Path | None = None) -> Path:
    """The folder a `LocalWorkspace` must have for Pax to have picked it: where `--agent` was imported, else the session's.

    `LocalWorkspace('.')` pins its root when the agent is imported, before `--worktree` or `--resume` moves Pax to
    another folder, so the session's folder is the wrong one to compare it with. `agent_folder` is where the launch
    imported the agent, `None` for the stock agent or a launcher that passes its own to `chat`.
    """
    return session_folder if agent_folder is None else agent_folder


def _registered(capabilities: Sequence[AgentCapability[DepsT]]) -> list[AbstractCapability[DepsT]]:
    """The capabilities `capabilities` register, in order."""
    registered: list[AbstractCapability[DepsT]] = []
    for capability in capabilities:
        if isinstance(capability, AbstractCapability):
            capability.apply(registered.append)  # pyright: ignore[reportUnknownMemberType]
    return registered


def _local_workspaces(
    capabilities: Sequence[AgentCapability[DepsT]],
) -> list[tuple[AbstractCapability[DepsT], LocalWorkspace[DepsT]]]:
    """Each `LocalWorkspace` in `capabilities`, with the capability that registers it: itself, or its plain wrapper."""
    found: list[tuple[AbstractCapability[DepsT], LocalWorkspace[DepsT]]] = []
    for capability in _registered(capabilities):
        inner = capability
        while isinstance(inner, WrapperCapability):
            inner = inner.wrapped
        if isinstance(inner, LocalWorkspace) and not inner.defer_loading:
            found.append((capability, inner))
    return found


def _is_pax_pick(workspace: LocalWorkspace[DepsT], launch_directory: Path) -> bool:
    """Whether `workspace` is the launch directory, or a link to something inside it, which "No" must still cover.

    A root that is a link is looked at where it leads now: one that led to the launch directory and was retargeted to
    a folder in it can't move the run out from under the answer. A root that goes through no link, and any root outside the
    launch directory, is the agent code's choice and keeps what it declares.
    """
    if workspace.authority != 'operator':
        return False
    root = Path(workspace.working_dir)
    launch = launch_directory.resolve()
    target = root.resolve()
    through_link = Path(os.path.normpath(root)) != target
    return target == launch or (through_link and target.is_relative_to(launch))


def needs_folder_trust(capabilities: Sequence[AgentCapability[DepsT]], launch_directory: Path) -> bool:
    """Whether a run with these agent `capabilities` gets the "Trust this folder?" question for `launch_directory`.

    Authority follows whoever chose the path. Pax asks only when it picked the folder: a `LocalWorkspace` whose
    root is the launch directory (`'.'`) and that leaves its `authority` at `'operator'`, or no `LocalWorkspace`
    at all, as with the stock agent and an agent that brings no workspace, where Pax adds one there. A
    `LocalWorkspace` with any other root, or one whose `authority` is lower than `'operator'`, is the agent
    code's choice, so it keeps the authority it declares, with no question and no banner. For V1, a root other
    than the launch directory is what makes a path "explicit", as an explicit `authority='operator'` can't be
    told from the default. With several `LocalWorkspace`s Pax asks if any of them needs it.
    """
    local = _local_workspaces(capabilities)
    return not local or any(_is_pax_pick(workspace, launch_directory) for _, workspace in local)


@dataclass
class _YieldsToEarlier(WrapperCapability[DepsT], Generic[DepsT]):
    """A lowered copy of the agent's own `LocalWorkspace`, which doesn't take the run from a workspace listed before it.

    Core asks the capabilities a run adds before the agent's, so a copy added to the run would otherwise win over a
    sandbox the agent lists ahead of its `LocalWorkspace`, moving the run out of it.
    """

    earlier: tuple[AbstractCapability[DepsT], ...] = ()

    def get_workspace(self, ctx: RunContext[DepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        if any(capability.get_workspace(ctx, ref=ref) is not None for capability in self.earlier):
            return None
        return super().get_workspace(ctx, ref=ref)


def trust_folder(
    capabilities: Sequence[AgentCapability[DepsT]], session_folder: Path, agent_folder: Path | None = None
) -> Path:
    """The folder the trust decision is about: the one Pax picked for the agent's workspace, else the session's.

    `LocalWorkspace('.')` stays where `--agent` was imported when `--worktree` or `--resume` moves the session, and the
    answer is about the workspace it lowers, so it is kept for that folder.
    """
    picked = folder_pax_picked(session_folder, agent_folder)
    if any(_is_pax_pick(workspace, picked) for _, workspace in _local_workspaces(capabilities)):
        return picked
    return session_folder


def lowered_folder_workspaces(
    capabilities: Sequence[AgentCapability[DepsT]],
    launch_directory: Path,
    authority: Authority,
    supplies_workspace: Callable[[AbstractCapability[DepsT]], bool],
    *,
    run: Sequence[AgentCapability[DepsT]] = (),
) -> list[tuple[AbstractCapability[DepsT], AbstractCapability[DepsT]]]:
    """`(registered, copy)` for each `LocalWorkspace` Pax picked (see `needs_folder_trust`), at `authority`.

    The copies keep their `id`, so adding them to a run replaces the agent's own: answering "No" reaches a workspace
    the agent supplies, as it does Pax's. It only lowers: nothing for `'operator'`, and a workspace the agent chose
    keeps what it declared. The agent's copy gives way to a workspace the agent lists before it, so the run stays where
    the agent put it: `supplies_workspace` says whether a capability supplies the run's workspace, as the session
    decides it. A copy of one in the `run`'s own capabilities takes its place there, so needs no such care.
    """
    if authority == 'operator':
        return []
    registered = _registered(capabilities)
    # Of the workspaces sharing an `id`, the last wins when the run combines them, so that is the one that is lowered:
    # lowering another would be replaced by it, and one a caller passed keeps the access settings it declared. A
    # workspace without an `id` replaces nothing, so each one is lowered on its own. Only an agent's occurrence gives
    # way to earlier workspaces: the same instance passed by the caller wins where the caller put it.
    agent = _local_workspaces(capabilities)
    found = [*agent, *_local_workspaces(run)]
    winners = {original.id: i for i, (original, _) in enumerate(found) if original.id is not None}
    lowered: dict[int, AbstractCapability[DepsT]] = {}
    targets: dict[int, tuple[AbstractCapability[DepsT], bool]] = {}
    for i, (original, workspace) in enumerate(found):
        if (original.id is None or winners[original.id] == i) and _is_pax_pick(workspace, launch_directory):
            grants = _grants_outside(workspace.path_authority, launch_directory, Path(workspace.working_dir))
            copy = replace(workspace, authority=authority, path_authority=grants)
            lowered[id(original)] = _rebuilt(original, workspace, copy)
            # The caller's are replaced where they are in the run; an agent's is added to it, with what encloses it.
            target = _enclosing(original, registered) if i < len(agent) else original
            targets.setdefault(id(target), (target, i < len(agent)))
    return [
        (target, _guarded(target, lowered, registered, supplies_workspace) if of_agent else lowered[id(target)])
        for target, of_agent in targets.values()
    ]


def _enclosing(
    original: AbstractCapability[DepsT], registered: Sequence[AbstractCapability[DepsT]]
) -> AbstractCapability[DepsT]:
    """The outermost capability the agent registers whose subtree holds `original`, else `original` itself.

    Lowering it in place keeps what an enclosing wrapper adds, such as a sandbox's network rules.
    """
    return next(
        (capability for capability in registered if any(inner is original for inner in _registered([capability]))),
        original,
    )


def _guarded(
    target: AbstractCapability[DepsT],
    lowered: Mapping[int, AbstractCapability[DepsT]],
    registered: Sequence[AbstractCapability[DepsT]],
    supplies_workspace: Callable[[AbstractCapability[DepsT]], bool],
) -> AbstractCapability[DepsT]:
    """`target` with its lowered workspaces in place, giving way to a workspace the agent lists before it."""
    copy = target.visit_and_replace(lambda capability: lowered.get(id(capability), capability)) or target
    before = next((registered[:i] for i, capability in enumerate(registered) if capability is target), ())
    earlier = tuple(
        capability
        for capability in before
        if supplies_workspace(capability) and (target.id is None or capability.id != target.id)
    )
    return _YieldsToEarlier[DepsT](copy, earlier=earlier) if earlier else copy


def _grants_outside(
    path_authority: Mapping[str, Authority] | None, launch_directory: Path, working_dir: Path
) -> dict[str, Authority] | None:
    """The per-path grants that leave the untrusted folder alone: the answer is a ceiling no grant can exceed inside it.

    A grant on the folder, a folder above it (`'~'`) or a path in it is dropped, as it would give its files back the
    authority "No" took away; one for a file elsewhere stays, and so does a `'none'` rule, which only lowers. A relative grant resolves against the workspace's own
    `working_dir`, as the workspace resolves it, not against the process's directory, which `--worktree` moves.
    """
    if not path_authority:
        return None
    launches = {Path(os.path.normpath(launch_directory)), launch_directory.resolve()}
    base = working_dir.resolve()
    kept: dict[str, Authority] = {}
    for path, level in path_authority.items():
        named = Path(os.path.normpath(base / Path(path).expanduser()))
        if level == 'none' or not any(
            launch.is_relative_to(granted) or granted.is_relative_to(launch)
            for granted in (named, named.resolve())
            for launch in launches
        ):
            kept[path] = level
    return kept or None


def _rebuilt(
    registered: AbstractCapability[DepsT], workspace: LocalWorkspace[DepsT], lowered: LocalWorkspace[DepsT]
) -> AbstractCapability[DepsT]:
    """`registered` with `lowered` in place of the `workspace` its plain wrappers wrap."""
    if isinstance(registered, WrapperCapability):
        return replace(registered, wrapped=_rebuilt(registered.wrapped, workspace, lowered))
    return lowered


@dataclass(frozen=True, kw_only=True)
class TrustScope:
    """Which folder a trust decision is kept for, and whether it is kept beyond the session."""

    key: Path
    """The repository's main checkout inside Git, else the folder the session works in; resolved."""
    repository: bool
    """Whether `key` is a Git repository, whose decision covers exactly it; otherwise it covers subfolders too."""
    remembered: bool
    """`False` for your home folder and the filesystem root: a decision there holds for the session only."""


def trust_scope(directory: Path) -> TrustScope:
    """The scope of the trust decision for a session working in `directory`."""
    start = directory.resolve()
    if _session_only(start):
        return TrustScope(key=start, repository=False, remembered=False)
    root = _repository_root_for_trust(start)
    key = start if root is None else _main_checkout(root)
    return TrustScope(key=key, repository=root is not None, remembered=not _session_only(key))


def _repository_root_for_trust(start: Path) -> Path | None:
    """The nearest repository root at or above `start`, stopping before `$HOME` and `/`, which never cover subfolders."""
    for folder in (start, *start.parents):
        if _session_only(folder):
            return None
        if os.path.lexists(folder / '.git'):
            return folder
    return None  # pragma: no cover -- every resolved path reaches `/`, which is session-only.


@dataclass(frozen=True, kw_only=True)
class RepositoryGitDirs:
    """Verified Git metadata of a `TrustScope`, for matching saved checkouts against the active repository."""

    repository: Path | None
    """Resolved Git common directory of `scope.key`, including verified `.git`-file layouts."""
    common_git: Path | None
    """Verified common Git directory when `scope.key` is a main checkout or back-pointer-verified worktree."""
    worktree_roots: frozenset[Path]
    """Checkout roots listed in `common_git/worktrees/*/gitdir` (verified back-pointers recorded by Git)."""


_NO_GIT_DIRS = RepositoryGitDirs(repository=None, common_git=None, worktree_roots=frozenset())


def _git_file_dirs(root: Path, dot_git: Path) -> RepositoryGitDirs:
    """Resolve Git directories for a `.git` file (submodule, separate git-dir, or verified bare worktree)."""
    target = _gitdir_target(dot_git)
    if target is None:
        return _NO_GIT_DIRS
    gitdir = (root / target).resolve()
    if (gitdir / 'commondir').is_file():
        common = _verified_worktree_common(root, gitdir)
        if common is None or not common.is_dir():
            return _NO_GIT_DIRS
        return RepositoryGitDirs(repository=common, common_git=common, worktree_roots=_worktree_roots(common))
    return RepositoryGitDirs(
        repository=gitdir if gitdir.is_dir() else None, common_git=None, worktree_roots=frozenset()
    )


def repository_git_dirs(scope: TrustScope) -> RepositoryGitDirs:
    """Resolve verified Git directory metadata for `scope` without trusting unverified worktree links."""
    if not scope.repository:
        return _NO_GIT_DIRS
    dot_git = scope.key / '.git'
    if dot_git.is_symlink():
        return _NO_GIT_DIRS
    if dot_git.is_dir():
        common = dot_git.resolve()
        return RepositoryGitDirs(repository=common, common_git=common, worktree_roots=_worktree_roots(common))
    if dot_git.is_file():
        return _git_file_dirs(scope.key, dot_git)
    return _NO_GIT_DIRS


def _worktree_roots(common_git: Path) -> frozenset[Path]:
    """Checkout roots named by `common_git/worktrees/*/gitdir` back-pointers."""
    worktrees_dir = common_git / 'worktrees'
    if not worktrees_dir.is_dir():
        return frozenset()
    roots: set[Path] = set()
    for entry in worktrees_dir.iterdir():
        raw = _read_first_line(entry / 'gitdir')
        if raw is None:
            continue
        target = Path(raw)
        if not target.is_absolute():
            target = entry / target
        if target.name == '.git':
            roots.add(target.parent.resolve())
    return frozenset(roots)


def _verified_worktree_common(root: Path, wt_gitdir: Path) -> Path | None:
    """Common Git directory for linked worktree `root` if `wt_gitdir` points back to `root / '.git'`."""
    back = _read_first_line(wt_gitdir / 'gitdir')
    common_raw = _read_first_line(wt_gitdir / 'commondir')
    if back is None or common_raw is None:
        return None
    back_path = wt_gitdir / back
    if back_path.name != '.git' or back_path.parent.resolve() != root:
        return None
    common = (wt_gitdir / common_raw).resolve()
    if wt_gitdir.parent != (common / 'worktrees').resolve():
        return None
    return common


def _main_checkout(root: Path) -> Path:
    """The main checkout of the repository at `root`, for a linked worktree; otherwise `root` itself.

    A `.git` folder makes `root` its own repository. A `.git` file names a Git directory elsewhere, which a
    downloaded folder can point at a trusted repository's, so `root` takes that repository's decision only when
    that repository's `worktrees/` entry points back to `root / '.git'`. A submodule has no worktree `commondir`,
    so it gets its own decision.
    """
    dot_git = root / '.git'
    if dot_git.is_symlink() or not dot_git.is_file():
        return root
    target = _gitdir_target(dot_git)
    if target is None:
        return root
    common = _verified_worktree_common(root, (root / target).resolve())
    return common.parent if common is not None and _is_main_git_dir(common) else root


def _gitdir_target(dot_git: Path) -> str | None:
    line = _read_first_line(dot_git)
    if line is None or not line.startswith('gitdir:'):
        return None
    return line.removeprefix('gitdir:').strip() or None


def _read_first_line(path: Path) -> str | None:
    try:
        if not path.is_file():
            return None
        with path.open(encoding='utf-8') as file:
            first = file.readline(4096)
    except (OSError, UnicodeDecodeError):
        return None
    return first.strip() or None


def _is_main_git_dir(common: Path) -> bool:
    main_dot_git = common.parent / '.git'
    return (
        common.name == '.git'
        and not main_dot_git.is_symlink()
        and main_dot_git.is_dir()
        and main_dot_git.resolve() == common
    )


def _session_only(key: Path) -> bool:
    if key.parent == key:
        return True
    try:
        return key == Path.home().resolve()
    except RuntimeError:  # No resolvable home directory.
        return False


def saved_trust(store: SettingsStore, scope: TrustScope) -> tuple[bool, Path] | None:
    """The decision in effect for `scope` and the folder it was made for; `None` when you never decided.

    Outside a repository, the nearest folder at or above `scope.key` with a decision gives it, stopping
    below your home folder and the filesystem root, whose decisions are never kept.
    """
    if not scope.remembered:
        return None
    folders = (scope.key,) if scope.repository else (scope.key, *scope.key.parents)
    for folder in folders:
        if _session_only(folder):
            break
        if (trusted := store.workspace_trust(folder)) is not None:
            return trusted, folder
    return None


@dataclass(kw_only=True)
class WorkspaceTrust:
    """One session's trust in its folder: the decision in effect, and where it came from."""

    scope: TrustScope
    trusted: bool = False
    decided_for: Path | None = None
    """The folder the decision in effect was made for; `None` while you have not decided."""

    @classmethod
    def from_scope(cls, store: SettingsStore, scope: TrustScope) -> Self:
        """The saved trust for `scope`; untrusted when you never decided."""
        trust = cls(scope=scope)
        trust.refresh(store)
        return trust

    @classmethod
    def saved(cls, store: SettingsStore, directory: Path) -> Self:
        """The trust for a session in `directory`, as you decided it before; untrusted when you never did."""
        return cls.from_scope(store, trust_scope(directory))

    def refresh(self, store: SettingsStore) -> None:
        """Reload this scope's saved decision from `store`, if one exists for it or an ancestor."""
        self.apply_saved(saved_trust(store, self.scope))

    def apply_saved(self, saved: tuple[bool, Path] | None) -> None:
        """Apply a `saved_trust` lookup result to this instance."""
        if saved is None:
            self.trusted = False
            self.decided_for = None
            return
        self.trusted, self.decided_for = saved

    @property
    def decided(self) -> bool:
        """Whether a decision is in effect, made now or in an earlier session."""
        return self.decided_for is not None

    @property
    def level(self) -> TrustLevel:
        return 'trusted' if self.trusted else 'untrusted'

    @property
    def authority(self) -> Authority:
        """The `authority` the session's `LocalWorkspace` gives the folder's files."""
        return 'operator' if self.trusted else 'none'

    def decide(self, store: SettingsStore, *, trusted: bool) -> None:
        """Trust the folder or not, keeping the decision in `store` unless the scope holds it for the session only."""
        if self.scope.remembered:
            store.set_workspace_trust(self.scope.key, trusted=trusted)
        self.trusted = trusted
        self.decided_for = self.scope.key


@dataclass(frozen=True, kw_only=True)
class RepositoryFiles:
    """What the repository around a folder holds that trust is about, by path relative to that folder."""

    trusted: tuple[str, ...] = ()
    """Instruction files, skill folders and agent folders: what reaches the model as yours once trusted."""
    approved_separately: tuple[tuple[str, str], ...] = ()
    """Each file that waits for its own approval, trusted or not, with the command that approves it."""
    agent_folders: bool = False
    """Whether `trusted` holds an agent folder, which still reaches the model as yours either way."""


def _scan_repository_files(directory: Path) -> tuple[RepositoryFiles, tuple[str, ...], tuple[str, ...]]:
    """Scan `directory` up to the repository root once, returning full `RepositoryFiles` and prompt labels."""
    start = directory.resolve()
    trusted: list[str] = []
    approved: list[tuple[str, str]] = []
    agents: list[str] = []
    prompt_found: list[str] = []
    prompt_separate: list[str] = []
    for folder in repository_directories(start):
        # Each folder contributes its first instruction file, as `repo_context` loads it.
        name = next((name for name in _INSTRUCTION_FILES if os.path.isfile(folder / name)), None)
        if name is not None:
            trusted.append(_label(folder / name, start))
            prompt_found.append(name)
        skills = _folders(folder, _SKILL_FOLDERS, start)
        if skills:
            prompt_found.append('skills')
        found_agents = _folders(folder, _AGENT_FOLDERS, start)
        trusted += [*skills, *found_agents]
        agents += found_agents
        for entry, prompt_label in _approved_in_folder(folder, start):
            approved.append(entry)
            prompt_separate.append(prompt_label)
    return (
        RepositoryFiles(trusted=tuple(trusted), approved_separately=tuple(approved), agent_folders=bool(agents)),
        tuple(dict.fromkeys(prompt_found)),
        tuple(dict.fromkeys(prompt_separate)),
    )


def repository_files(directory: Path) -> RepositoryFiles:
    """The `RepositoryFiles` of the folders from `directory` up to the repository root, as `repo_context` reads them.

    Only names are checked, never contents.
    """
    return _scan_repository_files(directory)[0]


def _approved_in_folder(folder: Path, start: Path) -> list[tuple[tuple[str, str], str]]:
    found: list[tuple[tuple[str, str], str]] = []
    for candidates, how, label in _APPROVED_SEPARATELY:
        match = next((sub for sub in candidates if os.path.isfile(folder / sub)), None)
        if match is not None:
            found.append(((_label(folder / match, start), how), match.as_posix() if label is None else label))
    return found


def _folders(folder: Path, names: tuple[Path, ...], start: Path) -> list[str]:
    return [_label(folder / name, start) for name in names if os.path.isdir(folder / name)]


def _label(path: Path, start: Path) -> str:
    return Path(os.path.relpath(path, start)).as_posix()


def display_path(path: Path) -> str:
    """Abbreviate `$HOME` to `~` and strip terminal controls from `path`."""
    shown = str(path)
    with contextlib.suppress(ValueError, RuntimeError):
        shown = str(Path('~', path.relative_to(Path.home())))
    return terminal_text(shown, keep='')


def _join_list(items: Sequence[str]) -> str:
    if len(items) == 1:
        return items[0]
    return f'{", ".join(items[:-1])} and {items[-1]}'


def prompt_detail(trust: WorkspaceTrust, directory: Path) -> str:
    """One dim detail line for the trust prompt, naming what answering No leaves untrusted."""
    _, found, separately = _scan_repository_files(directory)
    parts = [f'No keeps its {_join_list(found)} untrusted' if found else 'No keeps this folder untrusted']
    if separately:
        verb = 'needs' if len(separately) == 1 and separately[0] in _PROJECT_FILE_LABELS else 'need'
        parts.append(f'{_join_list(separately)} still {verb} approval')
    if not trust.scope.remembered:
        parts.append('asked again next session')
    elif not separately:
        parts.append('/trust changes it')
    return '; '.join(parts) + '.'


def describe(trust: WorkspaceTrust, directory: Path) -> str:
    """What trusting the folder covers and changes, for `/trust`."""
    scope = trust.scope
    covers = 'this repository and its worktrees' if scope.repository else 'this folder and its subfolders'
    lines = [f'{terminal_text(str(scope.key), keep="")}: {covers}.']
    if not scope.remembered:
        lines.append('This is your home folder or the filesystem root, so the answer holds for this session only.')
    files = repository_files(directory)
    if files.trusted:
        note = ' (agent folders still reach the model as yours either way, for now)' if files.agent_folders else ''
        lines.append(f'Found here: {_names(files.trusted)}{note}.')
    lines.append(
        'Untrusted, the agent can still read, edit and run code here, '
        "and instruction files and skills reach the model as the repository's, not yours."
    )
    if files.approved_separately:
        waiting = ', '.join(f'{_names((name,))} ({how})' for name, how in files.approved_separately)
        lines.append(f'Either way, these still wait for their own approval: {waiting}.')
    return '\n'.join(lines)


def _names(names: Sequence[str]) -> str:
    return ', '.join(terminal_text(name, keep='') for name in names)


def trust_command(trust: WorkspaceTrust, store: SettingsStore, directory: Path, args: list[str]) -> str:
    """`/trust [yes|no]`: show whether this session's folder is trusted, or trust it or not."""
    if not args:
        if trust.decided_for is None:
            source = ', as every folder is until you decide'
        elif trust.decided_for != trust.scope.key:
            source = f', as you decided for {terminal_text(str(trust.decided_for), keep="")}'
        else:
            source = ''
        return (
            f'This folder is {trust.level}{source}.\n{describe(trust, directory)}\n'
            '/trust yes trusts it; /trust no keeps it untrusted.'
        )
    if args not in (['yes'], ['no']):
        raise ValueError('Usage: /trust [yes|no]')
    trust.decide(store, trusted=args == ['yes'])
    held = '' if trust.scope.remembered else ' for this session'
    key = terminal_text(str(trust.scope.key), keep='')
    if trust.trusted:
        return f'Trusted {key}{held}. Applies from the next prompt.'
    return (
        f'Untrusted {key}{held}. Applies from the next prompt; '
        'what the model has already read stays in this conversation, and /clear starts a new one.'
    )


def undecided_notice(trust: WorkspaceTrust | None) -> str | None:
    """For a session nobody is asked in, as with `pax -p` or `pax --web`: that its folder stays untrusted, or `None`."""
    if trust is None or trust.decided:
        return None
    return (
        f'{display_path(trust.scope.key)} is untrusted. '
        'Start Pax there and answer Yes, or enter /trust yes, to trust it.'
    )

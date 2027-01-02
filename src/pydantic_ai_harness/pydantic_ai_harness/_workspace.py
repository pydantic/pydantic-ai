"""Private helpers for capabilities adopting the run sandbox."""

import errno
import hashlib
import posixpath
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NoReturn

import anyio.to_thread

from pydantic_ai.capabilities import (
    AbstractCapability,
    LocalWorkspace,
    WindowsWorkspace,
    WrapperCapability,
)
from pydantic_ai.exceptions import ToolFailed, UserError
from pydantic_ai.messages import Authority, ModelMessage, ModelResponse
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    FileEntry,
    LocalWorkspaceBackend,
    SupportsCommands,
    SupportsRealpath,
    UnavailableWorkspace,
    WindowsWorkspaceBackend,
    Workspace,
    WorkspaceBackend,
    WorkspaceError,
    WorkspacePaths,
    WorkspaceReadOnlyError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
    WrapperWorkspace,
)
from pydantic_ai.workspaces._authority_paths import authority_layer, is_within
from pydantic_ai.workspaces.unavailable import NO_WORKSPACE
from pydantic_ai.workspaces.windows import make_directory_private
from pydantic_ai.workspaces.workspace import workspace_layers
from pydantic_ai_harness._private_dir import restrict_private_dir
from pydantic_ai_harness.bubblewrap_sandbox._workspace import BubblewrapWorkspace

READ_ONLY_FAILURE = 'The workspace is read-only; the change was refused.'
"""What the model sees when a tool's mutation reaches a read-only workspace."""


def workspace_path(path: Path) -> str:
    """Return the sandbox spelling of a configured path; `~` is not expanded."""
    if path.parts and path.parts[0].startswith('~'):
        raise UserError(
            f'Workspace paths do not expand `~`: {path!s}. '
            'Use an absolute path inside the sandbox or a path relative to its working directory.'
        )
    return path.as_posix()


def raise_tool_failure(error: WorkspaceError) -> NoReturn:
    """Report a deliberate workspace failure to the model as a failed tool call.

    A retry cannot fix a read-only workspace, an expired deadline, or a backend that refused the
    operation, so these become `ToolFailed` rather than `ModelRetry`. `WorkspaceUnavailableError`
    means the environment is gone and is re-raised to end the run.

    Callers catch `WorkspaceError` before any `PermissionError` or `OSError` handler:
    `WorkspaceReadOnlyError` is also a `PermissionError` and `WorkspaceTimeoutError` is also a
    `TimeoutError`, so a broader handler placed first would give them the wrong treatment.
    """
    if isinstance(error, WorkspaceUnavailableError):
        raise error
    if isinstance(error, WorkspaceReadOnlyError):
        raise ToolFailed(READ_ONLY_FAILURE) from error
    if isinstance(error, WorkspaceTimeoutError):
        raise ToolFailed(str(error) or 'The workspace operation timed out.') from error
    raise ToolFailed(str(error) or f'The workspace operation failed ({type(error).__name__}).') from error


async def stat_or_none(workspace: Workspace, path: str) -> FileEntry | None:
    """The entry at `path`, or `None` when nothing is there."""
    try:
        return await workspace.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None


def supports_commands(workspace: Workspace) -> bool:
    """Whether `workspace.run` can succeed: a workspace is attached, its innermost backend executes commands, and no policy refuses them."""
    if not workspace.attached or workspace.read_only:
        return False
    return isinstance(innermost_backend(workspace), SupportsCommands)


def innermost_backend(workspace: Workspace) -> WorkspaceBackend:
    """The backend at the bottom of `workspace`'s facades and wrappers.

    Wrappers are unwrapped through `wrapped`, not `backend`: a durable workspace refuses
    `backend` in workflow code, where tool registration runs.
    """
    current: WorkspaceBackend = workspace
    while isinstance(current, Workspace):
        current = current.wrapped if isinstance(current, WrapperWorkspace) else current.backend
    return current


def confines_commands(workspace: Workspace) -> bool:
    """Whether a layer of `workspace` runs its commands in a sandbox on the backend's host, like `BubblewrapWorkspace`.

    Such a workspace reports its backend's ref, `local` over this machine, but code the agent process imports
    runs outside the sandbox.
    """
    return any(issubclass(layer, BubblewrapWorkspace) for layer in workspace_layers(workspace))


def is_unattached(workspace: Workspace) -> bool:
    """Whether `workspace` is core's placeholder for a run with no workspace.

    Unlike an `UnavailableWorkspace` passed on purpose, it is not a choice, so it gets a setup hint.
    """
    return innermost_backend(workspace) is NO_WORKSPACE


_LOCAL_CAPABILITIES = {'local': 'LocalWorkspace', 'windows': 'WindowsWorkspace'}
"""The capability for a host workspace's ref provider, which takes the ref's directory."""

HOST_PROVIDERS = frozenset(_LOCAL_CAPABILITIES)
"""The workspace providers that name this machine: `LocalWorkspace`'s and `WindowsWorkspace`'s."""

_PROVIDER_CAPABILITIES = {
    'agent37': 'Agent37Sandbox()',
    'modal': 'ModalSandbox()',
    'e2b': 'E2BSandbox()',
    'render': 'RenderSandbox()',
    'sprites': 'SpritesSandbox()',
    'daytona': 'DaytonaSandbox()',
    'boxd': 'BoxdSandbox()',
    'bedrock-agentcore': 'BedrockAgentCoreSandbox()',
    'azure-container-apps': 'AzureContainerAppsSandbox()',
    'kubernetes': 'KubernetesSandbox(warm_pool=...)',
    'opensandbox': 'OpenSandbox()',
}
"""The capability that provides each first-party provider's workspaces, to name in an error."""


def _history_ref(messages: Sequence[ModelMessage]) -> WorkspaceRef | None:
    """The workspace the message history continues in: the last response's ref, as core reads it."""
    response = next((message for message in reversed(messages) if isinstance(message, ModelResponse)), None)
    return None if response is None else response.workspace_ref


def require_workspace(workspace: Workspace, owner: str, messages: Sequence[ModelMessage]) -> None:
    """Raise `UserError` when the run has no workspace, naming `owner` and how to attach one.

    Called from `before_run`, so a missing workspace fails the run at its start rather than on
    the first tool call. When `messages` continue in a workspace, the error names it, since
    attaching another workspace would not reach the files the conversation worked on.
    """
    backend = innermost_backend(workspace)
    # A deliberate refusal carries the caller's reason; an unattached run gets the setup hint.
    if isinstance(backend, UnavailableWorkspace) and not is_unattached(workspace):
        raise UserError(f'`{owner}` cannot use this workspace: {backend.reason}')
    if not workspace.attached and (ref := _history_ref(messages)) is not None:
        if (local := _LOCAL_CAPABILITIES.get(ref.provider)) is not None:
            example = f' (such as `{local}({ref.id!r})`)'
        elif (capability := _PROVIDER_CAPABILITIES.get(ref.provider)) is not None:
            example = f' (such as `{capability}`)'
        else:
            example = ''
        raise UserError(
            f'`{owner}` needs a workspace. The message history continues in workspace '
            f'`{ref.provider}:{ref.id}`; attach the capability that provides `{ref.provider}` workspaces'
            f'{example} to continue there, or pass `workspace=` to the run.'
        )
    if not workspace.attached:
        local = 'WindowsWorkspace' if sys.platform == 'win32' else 'LocalWorkspace'
        raise UserError(
            f'`{owner}` needs a workspace, but none is attached to this run. '
            f"Add `{local}('.')` (this machine; `from pydantic_ai.capabilities import {local}`, "
            f'or `- {local}: .` in an agent spec) or a sandbox capability such as `ModalSandbox()` '
            "to the agent's capabilities, or pass `workspace=` to the run. "
            'See https://pydantic.dev/docs/ai/workspace/'
        )


@dataclass
class RequireWorkspace(AbstractCapability[AgentDepsT]):
    """Fails a run without a workspace at its start, naming `owner`.

    A member of a combined capability, placed first: a combined capability's hooks are flattened
    into the agent's, so this runs before any bundled capability's own check and the message names
    the harness the developer added.
    """

    _telemetry_internal = True

    owner: str

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        require_workspace(ctx.workspace, self.owner, ctx.messages)


def _host_workspace(working_dir: str | Path) -> LocalWorkspace[AgentDepsT]:
    """This machine's workspace capability at `working_dir`."""
    if sys.platform == 'win32':
        return WindowsWorkspace[AgentDepsT](working_dir, id=None)
    return LocalWorkspace[AgentDepsT](working_dir, id=None)


@dataclass
class WorkingDirWorkspace(AbstractCapability[AgentDepsT]):
    """This machine's workspace at the `working_dir` given to `owner`, which fails a run that has another workspace.

    A delegated run may also use a directory inside `working_dir`, as `SubAgents`' `working_directory` selects.

    Placed before `owner` in a combined capability, like `RequireWorkspace`. It has no `id`, so it neither replaces
    nor is replaced by another workspace capability, and capabilities given the same directory share it.
    """

    owner: str
    working_dir: str | Path
    _workspace: LocalWorkspace[AgentDepsT] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._workspace = _host_workspace(self.working_dir)
        self.working_dir = self._workspace.working_dir

    def get_workspace(self, ctx: RunContext[AgentDepsT], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        return self._workspace.get_workspace(ctx, ref=ref)

    async def before_run(self, ctx: RunContext[AgentDepsT]) -> None:
        require_workspace(ctx.workspace, self.owner, ctx.messages)
        if (other := self._other_workspace(ctx)) is not None:
            raise UserError(
                f'`{self.owner}(working_dir={str(self.working_dir)!r})` brings its own workspace, so the run '
                f'cannot also use {other}. Pass the directory once: drop `working_dir`, or the other workspace.'
            )

    def _other_workspace(self, ctx: RunContext[AgentDepsT]) -> str | None:
        """Name what else supplies the run a workspace, whichever of them was selected, or `None`."""
        leaves: list[AbstractCapability[AgentDepsT]] = []
        assert ctx.root_capability is not None, 'A run always has its root capability.'
        ctx.root_capability.apply(leaves.append)
        for leaf in leaves:
            if isinstance(leaf, WrapperCapability) and (leaf := _single_wrapped(leaf)) is None:
                continue
            if isinstance(leaf, WorkingDirWorkspace):
                if leaf.working_dir != self.working_dir:
                    return f'`{leaf.owner}(working_dir={str(leaf.working_dir)!r})`'
            elif leaf.get_workspace(ctx, ref=None) is not None:
                return f'`{type(leaf).__name__}`'
        own = self._workspace.get_workspace(ctx, ref=None)
        assert own is not None  # a local workspace always has a backend
        if not self._takes(ctx.workspace.ref, own.ref):
            return f'the workspace passed with `workspace=` ({ctx.workspace.ref!r})'
        return None

    @staticmethod
    def _takes(ref: WorkspaceRef | None, own: WorkspaceRef | None) -> bool:
        """Whether a run may use `ref`: its own workspace or, delegated, a directory inside it (`working_directory`)."""
        from pydantic_ai_harness.sub_agents._toolset import delegation_depth  # imports this module

        return ref == own or (
            delegation_depth() > 1
            and ref is not None
            and own is not None
            and ref.provider == own.provider
            and Path(ref.id).is_relative_to(own.id)
        )


def _single_wrapped(wrapper: WrapperCapability[AgentDepsT]) -> AbstractCapability[AgentDepsT] | None:
    """The single capability `wrapper` wraps, which `apply` doesn't visit; `None` for a group, whose parts it visits."""
    inner: AbstractCapability[AgentDepsT] = wrapper
    while isinstance(inner, WrapperCapability):
        inner = inner.wrapped
    parts: list[AbstractCapability[AgentDepsT]] = []
    inner.apply(parts.append)
    return inner if len(parts) == 1 and parts[0] is inner else None


def working_dir_workspace(
    owner: str, working_dir: str | Path | None
) -> tuple[WorkingDirWorkspace[AgentDepsT] | None, str | Path | None]:
    """The `WorkingDirWorkspace` for `owner`'s `working_dir` (or `None`), and the directory it pins, for copies."""
    if working_dir is None:
        return None, None
    workspace = WorkingDirWorkspace[AgentDepsT](owner, working_dir)
    return workspace, workspace.working_dir


def secondary_workspace(value: WorkspaceBackend | None, owner: str) -> Workspace | None:
    """Validate a capability's own `workspace=` argument, for storage or resources kept outside the run's workspace.

    It takes a backend (or a `Workspace` facade), never a workspace capability: the capability
    supplies a run's workspace, not one to read from on the side.
    """
    if value is None:
        return None
    if isinstance(value, AbstractCapability):
        raise TypeError(
            f'`{owner}(workspace=...)` takes a workspace backend, not the `{type(value).__name__}` capability. '
            "Pass a backend such as `LocalWorkspaceBackend('/app')`."
        )
    return value if isinstance(value, Workspace) else Workspace(value)


def in_working_dir(path: str) -> bool:
    """Whether a configured workspace path stays inside the working directory.

    `FileSystem`'s root contains the working directory, so the run's file tools can reach such a path.
    """
    normalized = posixpath.normpath(path)
    return not posixpath.isabs(normalized) and normalized.split('/', 1)[0] != '..'


def is_inside_dir(paths: WorkspacePaths, path: str, directory: str) -> bool:
    """Whether `path` is strictly inside `directory` under `paths` semantics."""
    norm_path = paths.normcase(paths.normpath(path))
    norm_dir = paths.normcase(paths.normpath(directory))
    return norm_path != norm_dir and is_within(norm_path, norm_dir, sep=paths.sep)


def resolves_symlinks(workspace: Workspace) -> bool:
    """Whether `workspace.realpath` follows symlinks, rather than only normalizing the path as text."""
    return isinstance(innermost_backend(workspace), (SupportsRealpath, SupportsCommands))


async def resolve_contained(workspace: Workspace, directory: str, path: str) -> str | None:
    """Where `path`, relative to `directory`, leads with every symlink followed, or `None` when that is outside it.

    Only a check on a workspace that `resolves_symlinks`.
    """
    root = await workspace.realpath(directory)
    # Joined, not normalized: `link/..` climbs from the link's target, as it would in a shell.
    target = await workspace.realpath(workspace.paths.join(directory, path))
    # A resolution that stopped at its symlink limit still holds a link, so resolving it again moves it.
    if not is_inside_dir(workspace.paths, target, root) or await workspace.realpath(target) != target:
        return None
    return target


METADATA_DIR = '.pydantic-ai-harness'
"""The directory, below a workspace's working directory, that holds files harness capabilities keep for themselves."""


async def metadata_dir(workspace: Workspace, name: str, *, temp_fallback: bool = False) -> str:
    """Return `<working_dir>/.pydantic-ai-harness/<name>`, creating it.

    `.pydantic-ai-harness` gets a `.gitignore` holding `*` whenever it has none, including a
    directory that already existed, so none of it shows up in `git status`. Only filesystem operations are used, so a workspace that
    cannot run commands works too. A path in the way raises `WorkspaceError`: it is no tool
    argument's fault, so a retry cannot fix it. So does a symlink in place of either directory, or a
    dangling `.gitignore`: it could lead outside the working directory.

    With `temp_fallback`, a working directory the workspace user cannot write to on a POSIX workspace
    (a root-owned `/app` in a container that runs as `nobody`, or a read-only mount) gets the directory from
    `_temp_metadata_dir` instead. That runs a command, so only callers that already need commands
    pass it; the directory is outside the working directory, so `FileSystem` tools cannot read it.
    """
    join = workspace.paths.join
    working_dir = await workspace.working_dir()
    root = join(working_dir, METADATA_DIR)
    directory = join(root, name)
    gitignore = join(root, '.gitignore')
    real_root = join(await workspace.realpath(working_dir), METADATA_DIR)
    if await workspace.realpath(directory) != join(real_root, name):
        raise WorkspaceError(f'`{METADATA_DIR}/{name}` in the workspace is a symlink, so it is not used.')
    try:
        await workspace.make_dir(directory)
        if not await workspace.exists(gitignore):
            # A dangling symlink reads as missing; writing it would create its target.
            if await workspace.realpath(gitignore) != join(real_root, '.gitignore'):
                raise WorkspaceError(f'`{METADATA_DIR}/.gitignore` in the workspace is a symlink, so it is not used.')
            await workspace.write_text(gitignore, '*\n')
    except WorkspaceError:
        raise
    except OSError as error:
        # The temp directory is found with a POSIX shell script.
        posix = workspace.platform == 'posix'
        if temp_fallback and posix and (isinstance(error, PermissionError) or error.errno == errno.EROFS):
            return await _temp_metadata_dir(workspace, real_root, name, error)
        raise WorkspaceError(f'Cannot create `{METADATA_DIR}/{name}` in the workspace: {error.strerror}') from error
    return directory


async def restrict_metadata_dir(workspace: Workspace, file: Sequence[str] = ()) -> None:
    """On a `LocalWorkspaceBackend` or `WindowsWorkspaceBackend`, keep other accounts out of `.pydantic-ai-harness`.

    On POSIX it is made owner-only (`0700`). With `file`, the parts of a path below it, also create that file `0600`
    when it does not exist, before its bytes are written; no file's mode is changed afterwards. On Windows,
    `make_directory_private` gives only the owner, SYSTEM and Administrators access to it and to each directory on the
    way to `file`, which the file inherits: being able to reach a directory there doesn't depend on its parents' ACLs.
    Refuses a directory that another user owns, with `PermissionError`. Other backends, and filesystems without ACLs on
    Windows, are left alone. This is host I/O the workspace's filesystem operations cannot express, so call it only from
    code a durable engine runs as a unit, such as a `durable_operation`, never from workflow code. A wrapper such as a
    sandbox does not confine it, which is why it follows no symlink and writes no data.
    """
    backend = workspace.backend
    if not isinstance(backend, (LocalWorkspaceBackend, WindowsWorkspaceBackend)):
        return
    directory = Path(await workspace.working_dir()) / METADATA_DIR

    def restrict() -> None:
        # Deleted while a store still has it cached: create it again, owner-only from the start.
        directory.mkdir(mode=0o700, exist_ok=True)
        if isinstance(backend, WindowsWorkspaceBackend):
            private = directory
            make_directory_private(private)
            for part in file[:-1]:
                private /= part
                private.mkdir(exist_ok=True)
                make_directory_private(private)
        else:
            restrict_private_dir(directory, 'Harness metadata directory', 'use it', file)

    await anyio.to_thread.run_sync(restrict)


_TEMP_METADATA_DIR_SCRIPT = """umask 077
dir="${{TMPDIR:-/tmp}}/{prefix}-$(id -u)-{tag}"
sub="$dir"/{name}
mkdir -p "$dir" && [ ! -L "$dir" ] && [ -O "$dir" ] && mkdir -p "$sub" && [ ! -L "$sub" ] && [ -O "$sub" ] && printf '%s' "$sub"
"""


async def _temp_metadata_dir(workspace: Workspace, real_root: str, name: str, error: OSError) -> str:
    """Create `<name>` in a directory under the workspace user's temp directory, private to that user.

    The directory is named after the user ID and the working directory, so each run in the same
    workspace finds the same files. Another user on a shared `/tmp` could create that name first, so
    each directory is checked to be no symlink and owned by the workspace user before anything is
    created inside it; `umask 077` keeps a directory created here private.
    """
    tag = hashlib.sha256(real_root.encode()).hexdigest()[:12]
    script = _TEMP_METADATA_DIR_SCRIPT.format(prefix=METADATA_DIR, tag=tag, name=shlex.quote(name))
    result = await workspace.run(script, shell=True)
    if result.exit_code != 0:
        raise WorkspaceError(
            f'Cannot create `{METADATA_DIR}/{name}` in the workspace ({error.strerror}) '
            'or a private directory for it in the temp directory.'
        ) from error
    return result.stdout


def authority_workspace(
    backend: WorkspaceBackend | None, authority: Authority | Mapping[str, Authority]
) -> WorkspaceBackend | None:
    """`backend` in an `AuthorityWorkspace` when a workspace capability's `authority` asks for one."""
    if backend is None or authority_layer(authority) == ('operator', {}):
        return backend
    workspace = backend if isinstance(backend, Workspace) else Workspace(backend)
    return AuthorityWorkspace(workspace, authority=authority)

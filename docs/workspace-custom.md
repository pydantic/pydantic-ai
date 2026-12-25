# Custom Workspaces

Choose a workspace per user or tenant, add your own policy to one, mark who wrote its files, or connect an
environment Pydantic AI doesn't [support yet](workspace.md#supported-workspaces). Start with [Workspaces](workspace.md) if you
haven't used one.

## Supplying a workspace from a capability

Implement [`get_workspace`][pydantic_ai.capabilities.AbstractCapability.get_workspace] on your own
capability. This one gives each user their own directory, named by the user ID the run gets as `deps`:

```python {title="per_user_workspace.py"}
from dataclasses import dataclass
from pathlib import Path

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.workspaces import LocalWorkspaceBackend, WorkspaceBackend, WorkspaceRef


@dataclass
class UserDirectory(AbstractCapability[str]):
    base_dir: Path

    def get_workspace(self, ctx: RunContext[str], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        if not ctx.deps.isalnum():  # keeps an ID like '../other-user' from leaving base_dir
            raise ValueError(f'Invalid user ID: {ctx.deps!r}')
        backend = LocalWorkspaceBackend(self.base_dir / ctx.deps)
        if ref is not None and ref != backend.ref:
            return None  # not this user's directory
        return backend
```

A backend is the object that talks to one environment, here a directory. `LocalWorkspaceBackend` never
creates its directory, and raises `WorkspaceUnavailableError` until it exists, so create each user's
directory when you create the user. Like `LocalWorkspace`, it separates where users start, not what they can
reach.

`get_workspace` receives the run's `ref`, the [reference to an earlier
environment](workspace.md#continuing-in-the-same-workspace) taken from `workspace=` or the message history:

- With `ref=None`, return the backend for a new environment.
- With a `ref` you recognize, return a backend that attaches to it. Return `None` for any other.
- Refs can come from stored or untrusted history, so validate the id before using it as a path or
  identifier.
- To apply a policy, return a `Workspace` around the backend, such as `ReadOnlyWorkspace(Workspace(backend))`.
- `get_workspace` can be called more than once per run, so do no I/O there. Connect on the backend's first
  operation instead.
- A capability that supplies a workspace can't use `defer_loading=True`, because the workspace is chosen
  when the run starts.
- A [capability function](capabilities/custom.md#dynamically-building-a-capability) can return a
  workspace capability, say to choose a sandbox from `deps`. When no other capability supplies the
  workspace, the run calls the function before `for_run`, so `for_run` can use the workspace it supplies.

A capability that needs a workspace can fail at run start, naming what to attach, instead of on the first
tool call. [`ctx.workspace.attached`][pydantic_ai.workspaces.Workspace.attached] is `False` when nothing
supplied one:

```python
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError


class ProjectNotes(AbstractCapability):
    async def before_run(self, ctx: RunContext) -> None:
        if not ctx.workspace.attached:
            raise UserError("`ProjectNotes` needs a workspace. Attach one, such as `LocalWorkspace('.')`.")
```

## Wrapping a workspace {#wrapping-a-workspace}

Subclass [`WrapperWorkspace`][pydantic_ai.workspaces.WrapperWorkspace], override the operations you want to
change, and call `self.wrapped` for the rest. This one refuses changes outside the working directory,
following symlinks, and refuses commands:

```python
import posixpath

from pydantic_ai.workspaces import WorkspaceReadOnlyError, WrapperWorkspace


class RootedWrites(WrapperWorkspace):
    async def _check(self, path: str) -> None:
        root = await self.wrapped.realpath(await self.working_dir())
        target = await self.wrapped.realpath(await self.resolve(path))
        if posixpath.commonpath((root, target)) != root:
            raise WorkspaceReadOnlyError('outside the allowed root')

    async def write_bytes(self, path: str, data: bytes) -> None:
        await self._check(path)
        await self.wrapped.write_bytes(path, data)

    async def make_dir(self, path: str) -> None:
        await self._check(path)
        await self.wrapped.make_dir(path)

    async def remove(self, path: str) -> None:
        await self._check(path)
        await self.wrapped.remove(path)

    async def run(self, command, **kwargs):
        raise WorkspaceReadOnlyError('commands bypass file policy')
```

- `run()` bypasses file-method policies, and so do shell and grep tools built on it, unless the wrapper
  refuses or rewrites commands too. A `run()` override takes and forwards `cwd`.
- A wrapper that overrides `read_bytes`, `write_bytes`, `make_dir`, `remove` or `resolve` gets
  [`move`][pydantic_ai.workspaces.Workspace.move] and [`copy`][pydantic_ai.workspaces.Workspace.copy] built
  from its own file methods, so `RootedWrites` also checks every path a move or copy writes, creates or
  removes. A symlink at `dst` then raises `FileExistsError` rather than being removed before a write that
  might be refused. Override `move` and `copy` too to keep the backend's own, which can be atomic. If a
  wrapper inside it puts its policy only in its own `move` or `copy`, the outer `move` or `copy` raises
  `UserError` instead of bypassing that policy.
- The check and the write are separate calls, so a symlink swapped in between is not caught. Use a sandbox
  for untrusted commands, not path checks.
- `ctx.workspace.backend` reaches the provider's own API and bypasses every wrapper, `read_only` included.
- In an instrumented run, a call to an operation the wrapper overrides is one
  [workspace span](logfire.md#workspace-spans), and the calls the override makes add none.

### Showing a step as its own span {#showing-a-step}

A call's span covers everything the override does. When some calls do extra work, such as setup before the
first command, wrap it in [`workspace_span`][pydantic_ai.workspaces.workspace_span] so the trace shows how long
it took, as a child of the call's span:

```python
from pydantic_ai.workspaces import WorkspaceError, WrapperWorkspace, workspace_span


class WithDependencies(WrapperWorkspace):
    installed = False

    async def run(self, command, **kwargs):
        if not self.installed:
            with workspace_span('dependencies install'):
                if (await self.wrapped.run(['uv', 'sync'])).exit_code != 0:
                    raise WorkspaceError('dependency install failed')
            self.installed = True
        return await self.wrapped.run(command, **kwargs)
```

The first command's trace then reads:

```text
workspace run                   12.4s
└── dependencies install        12.1s
```

- The span records its name, its duration and, if the block raises, the error type. The error message is
  recorded only when the run records content.
- The name is recorded even with `include_content=False`, so keep paths, commands and ids out of it. Name the
  wrapper and the step, such as `'dependencies install'`, and use the same name every time the step runs.
- Inside a call, the workspace calls the block makes add no spans, like the call's other calls.
- Outside an instrumented run, it records nothing.
- A backend can use it too, around work of its own inside a call.

## Marking who wrote the files {#workspace-authority}

The model treats your instructions, as the operator of the application, differently from what a user types
or from data it reads. Some capabilities put workspace files into the prompt, so a file written by someone
else could speak to the model as you. A workspace's `authority` says who wrote its files:

- `'operator'`, the default, for files you control.
- `'user'` for the user's own files, such as uploads.
- `'none'` for files nobody on your side wrote, such as a cloned third-party repository.

This agent works on a cloned repository:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

agent = Agent('{{ anthropic:medium }}', capabilities=[LocalWorkspace('./checkout', authority='none')])
```

Tools work as before. The setting only changes how capabilities put a file's text into the prompt. Such a
capability sends the text with no more [authority][pydantic_ai.messages.Authority] than
[`ctx.workspace.authority_of(path)`][pydantic_ai.workspaces.Workspace.authority_of] gives that file, and
Pydantic AI shows it to the model by level:

- `'operator'`: in the application's voice.
- `'user'`: in the user's turn.
- `'none'`: as framed data.

To do the same in your own capability, send the text in a
[capability part](capabilities/custom.md#capability-parts) whose source is
[`await WorkspaceSource.from_workspace(workspace, path)`][pydantic_ai.messages.WorkspaceSource.from_workspace].
Pass `label=` to show the model a shorter path, such as a file name without a private directory: the authority still
comes from `path`. When your capability knows a file is less trusted than the workspace says, such as a file inside
a nested clone of a third-party repository, call
[`source.lowered('none')`][pydantic_ai.messages.WorkspaceSource.lowered] for a copy at the lower of the two levels,
without asking the workspace again. It never raises a source's authority.

- What a tool returns, such as a file `read_file` read, is tool output whatever the authority.
- Built-in capabilities that load workspace files into instructions check `authority` as they adopt it. In
  Pydantic AI Harness, [`RepoContext`](harness/repo-context.md#trust) sends instruction files below `'operator'`
  as something other than instructions, [`Memory`](harness/memory.md) attributes a snapshot read from such a file
  to its author, [`Skills`](harness/skills.md) offers such skills through `list_skills` instead of the catalog, and
  [`SubAgents`](harness/subagents.md) skips such disk definitions.
- Harness workspaces such as [`E2BSandbox`](harness/e2b-sandbox.md),
  [`DockerContainer`](harness/docker-container.md) and [`SSHWorkspace`](harness/ssh-workspace.md) take the
  same `authority`, a level or a mapping of paths to levels. Their paths are on the sandbox, container or host,
  so `~` isn't expanded.
- Authority doesn't limit what the agent can do. Use
  [tool approval](deferred-tools.md#human-in-the-loop-tool-approval) or a sandbox for that.
- It's checked when a file is read. Text already in a conversation keeps its level, so start a new
  conversation after lowering it.
- For one run, pass `workspace=AuthorityWorkspace(workspace, authority=...)`. Under
  [durable execution](workspace.md#durable-execution), set it on the capability instead.
- Wrappers only lower authority. With several, the lowest wins.

### Authority by path {#path-authority}

`authority` can also map paths to levels, for a workspace with several authors, such as the operator's instruction
files next to a cloned third-party repository. `'.'` is the working directory; left out, it's `'operator'`, so
`authority='none'` is short for `authority={'.': 'none'}`:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        LocalWorkspace(
            './checkout',
            authority={'.': 'none', '~/.config/my-app': 'operator', 'docs/upload': 'user'},
        )
    ],
)
```

- The most specific path wins, so a file beats its directory: `{'vendor': 'none', 'vendor/AGENTS.md': 'operator'}`
  keeps one file of a vendored tree at `'operator'`.
- A path above its directory trusts whatever is at that path. In a directory someone else controls, such as a
  cloned repository, they choose that file's contents: name a file there only if you check what it holds.
- Relative paths resolve against the working directory.
- `LocalWorkspace` expands `~`. `AuthorityWorkspace` refuses paths starting with `~`.
- A file outside the working directory is at `'none'`, unless a mapping entry contains it. Naming a directory
  outside it brings it into the workspace, such as
  `AuthorityWorkspace(workspace, authority={'/var/lib/my-app/authored': 'operator'})` for one of your own.
- With several wrappers, each entry is a ceiling: a file gets the lowest level any wrapper gives it, and a path an
  outer wrapper brings in gets no more than an inner wrapper's `'.'`.
- A symlinked file gets the lower of the levels where its path is written and where it leads.
- Paths also match ignoring case and Unicode normalization, keeping the lower level, so `Vendor/` can't escape a
  lower `vendor/`, nor a decomposed `données/` (as macOS may write it) a lower composed one.

[`lowest_authority_under(workspace, directory)`][pydantic_ai.workspaces.lowest_authority_under] gives the lowest
level of any path at or under a directory, for a capability that reads a whole directory at one level, such as a
delegate rooted there. It's the directory's own level, lowered by every mapping entry at or under it. Links under
the directory that no entry names aren't followed, so name a linked tree in the mapping, or don't rely on this for
one.

## Writing a backend

A backend talks to one environment. [`Workspace`][pydantic_ai.workspaces.Workspace] wraps it to give tools the
`ctx.workspace` methods. A [`WorkspaceBackend`][pydantic_ai.workspaces.WorkspaceBackend] implements `ref`
and `working_dir`, plus [`SupportsCommands`][pydantic_ai.workspaces.SupportsCommands],
[`SupportsFilesystem`][pydantic_ai.workspaces.SupportsFilesystem], or both:

- **Commands only:** file operations run as shell commands. They work everywhere a POSIX shell does, and are
  slower than a provider's file API.
- **Filesystem only:** file tools work and `ctx.workspace.run` raises `UserError`. If the storage can hold
  symlinks, also implement `SupportsRealpath`, as [Resolving symlinks](#resolving-symlinks) explains.
- **Both:** they must reach the same environment.

A backend for a cloud sandbox has this shape (`sandbox_sdk` stands in for the provider's SDK):

```python {title="my_sandbox.py" test="skip - fragment: sandbox_sdk stands for your sandbox provider SDK" lint="skip"}
from collections.abc import Mapping

import anyio
import sandbox_sdk

from pydantic_ai.workspaces import (
    CommandResult,
    SupportsCommands,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceRef,
    WorkspaceUnavailableError,
)


class MySandbox(WorkspaceBackend, SupportsCommands):
    def __init__(self, ref: WorkspaceRef | None = None):
        self._ref = ref
        self._sandbox: sandbox_sdk.Sandbox | None = None
        self._lock = anyio.Lock()

    @property
    def ref(self) -> WorkspaceRef | None:
        return self._ref

    async def _connect(self) -> sandbox_sdk.Sandbox:
        async with self._lock:  # concurrent first operations share one sandbox
            if self._sandbox is None:
                if self._ref is None:
                    self._sandbox = await sandbox_sdk.Sandbox.create()
                    self._ref = WorkspaceRef(provider='my-sandbox', id=self._sandbox.id)
                else:
                    try:
                        self._sandbox = await sandbox_sdk.Sandbox.connect(self._ref.id)
                    except sandbox_sdk.NotFound as error:
                        raise WorkspaceUnavailableError(f'sandbox {self._ref.id!r} no longer exists') from error
            return self._sandbox

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        sandbox = await self._connect()
        result = await sandbox.exec(command, shell=shell, env=env, timeout=timeout)
        return CommandResult(exit_code=result.exit_code, stdout=result.stdout, stderr=result.stderr)

    async def working_dir(self) -> str:
        return (await self._connect()).working_dir
```

Supply it from a capability's [`get_workspace`](#supplying-a-workspace-from-a-capability). A backend must:

- Do no I/O in its constructor. The first operation creates the environment, or attaches to the one `ref` names.
- Keep `ref` `None` until the environment exists, then set it and never change it. Set it as soon as the
  create call returns, before setup that can fail, so a failed setup still leaves a ref to clean up.
- Create one environment when first operations run concurrently. `Workspace` holds no lock, so the backend
  owns its get-or-create lock.
- Keep the ref when the caller is cancelled during creation. The example above skips this. The harness
  sandboxes show one way.
- Raise `WorkspaceUnavailableError` for a `ref` whose environment is gone, and never create a replacement.
- Never destroy the environment when a run ends, and never stop a process a command detached into its own
  session. [`Shell`](harness/shell.md) background jobs rely on that.
- Return a non-zero exit as a result: 127 for a program that isn't found, 126 for one that isn't executable.
  Raise the builtin file error for a bad path and `WorkspaceTimeoutError` for a timeout. Let the provider
  SDK's transient errors propagate, so a durable engine can retry them.

A backend whose shell and paths aren't POSIX says so with
[`SupportsPlatform`][pydantic_ai.workspaces.SupportsPlatform].

A backend whose provider can move or copy files itself can also implement
[`SupportsMove`][pydantic_ai.workspaces.SupportsMove] and [`SupportsCopy`][pydantic_ai.workspaces.SupportsCopy].
Both are optional: without them, `Workspace.move` and `Workspace.copy` read, write and remove files through the
backend's file methods. `Workspace` checks the paths before calling either, so a backend only moves or copies.

### Resolving symlinks

A path check, such as "only under `/app`", needs to know where a path really leads: with a link
`/app/data -> /secrets`, `/app/data/key` looks inside but opens `/secrets/key`.
[`Workspace.realpath`][pydantic_ai.workspaces.Workspace.realpath] answers that. File methods open
[`resolve(path)`][pydantic_ai.workspaces.Workspace.resolve], which collapses `..` as text, so check
`realpath(await ws.resolve(path))`, as [`RootedWrites`](#wrapping-a-workspace) does.

- `LocalWorkspaceBackend` and `WindowsWorkspaceBackend` use
  [`host_realpath`][pydantic_ai.workspaces.host_realpath], which on Windows stops at a link to a network share
  rather than connect to it. Code resolving host paths synchronously can call it too.
- A backend with commands but no [`SupportsRealpath`][pydantic_ai.workspaces.SupportsRealpath] follows links
  with `readlink`. If the image has no `readlink`, it raises `WorkspaceError`.
- A backend with neither only normalizes the text. That is exact for storage without symlinks, such as an
  object store. Where symlinks exist, path checks such as `FileSystem`'s `root_dir` can be led outside.

### Checking a backend

Subclass [`WorkspaceBackendSuite`][pydantic_ai.workspaces.conformance.WorkspaceBackendSuite] in your pytest
suite and provide its `backend` fixture. Each test checks one rule of the contract above:

```python {lint="skip"}
import pytest
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai.workspaces.conformance import WorkspaceBackendSuite


class TestMyBackend(WorkspaceBackendSuite):
    @pytest.fixture(scope='class')
    @classmethod
    def backend(cls, tmp_path_factory: pytest.TempPathFactory) -> LocalWorkspaceBackend:
        return LocalWorkspaceBackend(working_dir=tmp_path_factory.mktemp('ws'))
```

- The suite needs the anyio pytest plugin, which runs each rule on asyncio and, when installed, Trio. For an
  asyncio-only SDK, override `anyio_backend` to return `'asyncio'`, class-scoped when `backend` is.
- A class-scoped `backend` starts one environment for the whole suite instead of one per rule.
- Optional fixtures turn on more rules:
    - `fresh_backend`: concurrent first use.
    - `attach_backend`, a factory that builds a backend for a ref as your `get_workspace` does: reattaching
      and durable execution.
    - `destroy_environment` and `destructive_backend`: a destroyed environment.
- Rules whose fixtures are missing are skipped, so run pytest with `-rs` to see what went unchecked.
- Four boolean fixtures, `True` by default, declare a known limit. Return `False` only for a limit you also
  document for users:
    - `can_detect_exit_with_inherited_output_pipes`: the provider reports a command's exit only after every
      process holding its output has exited.
    - `filesystem_honors_shell_permissions`: the provider's file API bypasses the command user's permissions.
    - `has_real_posix_shell` and `enforces_parent_file_errors`: for in-memory test doubles only.
- For a `'windows'` platform, the suite checks commands in PowerShell.

The suite's class, fixtures and rule names are stable in 2.x. Minor releases can add or tighten rules, so
pin `pydantic-ai` if a new rule failing your CI is a problem.

# Workspaces

Attach a workspace capability to the agent and use `ctx.workspace` in tools:

```python
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import LocalWorkspace

agent = Agent('openai:gpt-5.2', capabilities=[LocalWorkspace('~/project')])


@agent.tool
async def execute(ctx: RunContext[None], command: list[str]) -> str:
    result = await ctx.workspace.run(command, timeout=30)
    return result.stdout
```

`LocalWorkspace(working_dir, *, read_only=False, authority='operator', env=None)` runs host subprocesses and provides no
isolation: `working_dir` is only the default directory and the base for relative paths, not a jail
or a security boundary. Use it only for trusted work. `working_dir` is required; a relative path
such as `'.'` resolves against the current directory at construction, and a leading `~` is
expanded; the caller owns that directory. Commands inherit only `PATH`,
`HOME`, and the locale variables `LANG`, `LC_ALL`, and `LC_CTYPE` from the agent process, with `env` and then the per-call `env` layered on top. Never pass `os.environ` wholesale: it hands the
model's commands every secret in the process, LLM API keys included. `read_only=True` wraps it in `ReadOnlyWorkspace`,
and `authority='user'` or `'none'` (or a mapping of paths to levels) in `AuthorityWorkspace`, for files the operator didn't write (a user's upload, a cloned repo). Two
`LocalWorkspace`s share the default id `local_workspace` and combine into the last one (none of
the earlier one's settings carry over); give one a distinct `id` to keep both.
Its ref is `WorkspaceRef(provider='local', id=<absolute working_dir>)` from construction (the
directory is not checked then; the first operation raises `WorkspaceUnavailableError` if it is
missing), and the capability
claims only that exact ref: a foreign ref, or a local ref for another directory, gets `None`, so message history
cannot redirect the agent to another host directory (pass `workspace='new'` to start over in the
configured one). For a single run, pass the backend instead:
`agent.run(..., workspace=LocalWorkspaceBackend('.'))`, or
`workspace=ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend('.')))` for a read-only run (outside
durable execution; see below).
`LocalWorkspace` needs POSIX. On Windows, use `WindowsWorkspace(working_dir, ...)`, with the same parameters
and the same lack of isolation. Commands run in PowerShell and inherit only the variables Windows tools need
to start (`PATH`, `PATHEXT`, `SYSTEMROOT`, `TEMP`, `USERPROFILE`, `APPDATA` and the like) plus `env`. Paths
are Windows paths: `ctx.workspace.platform` is `'windows'`, and `ctx.workspace.paths` (`ntpath`) joins them.
Its ref is `WorkspaceRef(provider='windows', id=<absolute working_dir>)`, and it claims only that exact ref,
as `LocalWorkspace` does. For a single run, pass `workspace=WindowsWorkspaceBackend('.')`.
Without an attached workspace, operations raise `WorkspaceUnavailableError`; a capability that needs one checks
`ctx.workspace.attached` in `before_run` and raises a `UserError` naming what to attach. `Workspace` offers the same run
and file methods for every backend; `WrapperWorkspace` is the base for policy wrappers (override
operations, delegate the rest to `self.wrapped`), `ReadOnlyWorkspace` blocks commands and changes,
and `workspace.read_only` lets a tool provider leave write tools out. `AuthorityWorkspace` changes no operation:
`workspace.authority` (`'operator' | 'user' | 'none'`, the lowest of any wrappers) is the authority of its files.
Set it with `AuthorityWorkspace`: overriding `authority` on another wrapper changes neither `authority_of` nor what outer layers report.
`authority={path: level}` (on the wrapper or `LocalWorkspace`) sets it per directory or file, with `'.'` for the
working directory (`'operator'` when left out): the most specific path wins, so a file beats its directory, relative paths resolve against the working directory, and a path outside it is at `'none'` unless
listed. `await workspace.authority_of(path)` gives one file's level, following symlinks and taking the lower of the
link's and the target's level. A capability that puts file text it reads from the workspace in instructions asks
`authority_of` per file when it reads it, keeps that level with the text, and sends the text with no more authority
(the harness `RepoContext` and `Skills` do; `Memory` attributes a snapshot from such a file to its author,
`CapabilityCreation` refuses such a directory, and `SubAgents` skips such a disk agent definition). It is not access
control: tools still reach every path, and a file read with a tool is tool output whatever its level. To disable
workspace access for a run on purpose, pass `workspace=UnavailableWorkspace(reason=...)`: its operations raise
`WorkspaceUnavailableError` with that reason, which a tool can catch as a `WorkspaceError`.

`run(..., cwd=path)` starts one command in another existing directory (relative to the working directory)
on any backend, by changing into it through `sh`; a missing one raises `FileNotFoundError`.

`await workspace.read_file(path)` returns a file as `BinaryContent` (a `BinaryImage` for images), with the media type
taken from the extension as in `BinaryContent.from_path` (`application/octet-stream` when unknown). It reads the whole
file with no size limit; check `stat(path).size` first to refuse large ones. To get a file the agent made out after the
run, call it on `result.workspace`. With only a stored ref, for example in a download endpoint, wrap `backend(ref)` of the
capability that created the sandbox (`DockerContainer`, `E2BSandbox` and the other harness sandboxes that create their
own environment; wrappers such as `BubblewrappedWorkspace` have none), configured the same way (its `working_dir` and
`env` carry over), in `Workspace(...)`: the backend attaches on first use, without starting a run. Serve only paths the app chose: `read_file` doesn't confine a path to the working
directory (absolute paths and `..` reach any file the environment can read), so check a path from the client with
`await workspace.in_working_dir(path)` first. That keeps the read inside the working directory, but the client still
picks which file there it gets, so keep nothing in the working directory the user shouldn't have.

To let the model pick the files the user gets, instruct it "To give the user a file, link it as
[name](sandbox:/absolute/path)." and add `file_links(part.content)` (from `pydantic_ai.workspaces`) to each reply
`TextPart`'s `citations`. It is a pure function returning one `Citation` per link outside code, with a
`FileCitationSource` whose `location.path` is the absolute path in the workspace of `result.response.workspace_ref`,
and an anchor on the link so a UI can swap in its own download URL. The citations then travel with message history
and UI adapters like web citations. Read one with `await workspace.read_file(source)`, which reads only inside the
working directory and raises `PermissionError` otherwise. It doesn't check that the model linked the file: history a
client sends back can name any file in the working directory, such as a `.env` or spilled tool output. To serve only
the files the model linked, look the citation up in history the server stored, never in client-sent history, and read
it from the workspace of the `workspace_ref` the server kept.

`move(src, dst)` and `copy(src, dst)` take `dst` as the new path (never a directory to put `src` in), replace a file
there and raise `IsADirectoryError` for a directory there (`NotADirectoryError` for a file there when `src` is a directory).
They use the backend's optional `SupportsMove` / `SupportsCopy` (the local backend's `os.replace` is atomic within one
filesystem, and its copy is renamed into place; a backend with only `SupportsCopy` moves by copying and removing `src`),
else read/write/remove through its file methods (never a shell command), which isn't atomic, copies what a symlink leads to,
and refuses a directory symlink inside a tree before writing anything. A `WrapperWorkspace` subclass that overrides
`read_bytes`, `write_bytes`, `make_dir`, `remove` or `resolve` gets `move` and `copy` built from those overrides, so its
policy holds; if a wrapper inside it overrides only `move` or `copy`, the built one raises `UserError` instead of bypassing it.

Pydantic AI Harness's `ComputerUse` gives the model a `computer` tool that drives the screen of the run's workspace.
The workspace's backend must have a screen, as the harness's sandbox desktops do. The protocols a screen implements
are in `pydantic_ai_harness.computer_use`. `LocalWorkspace` has no screen.

`resolve()` is textual; `realpath()` asks the environment to resolve symlinks in the existing
components (native through `SupportsRealpath`, `readlink` in the shell otherwise). With neither, it
only normalizes the text, so a path check built on it cannot see through symlinks.

Outside a durable container, an explicit backend passed through `workspace=` is used directly, and
a `Workspace` facade or wrapper (`ReadOnlyWorkspace(...)`, `result.workspace`, `ctx.workspace`) is
kept as-is (inside one, see below). An explicit
`WorkspaceRef` is offered to configured capabilities, and raises if none recognizes it.
`workspace='new'` ignores any ref in message history and asks capabilities with `ref=None` for a
fresh workspace, raising if none supplies one. With `workspace=None`, capabilities receive the
latest `ModelResponse.workspace_ref` from message history; a latest `None` suppresses older ones. History
supplies identity, not provider configuration. Precedence is: explicit `workspace=`, then the
history ref, then a fresh workspace from the capability. An agent may have several workspace
capabilities, like `resolve_model_id`: they are asked in order and the first that returns a
workspace wins (capabilities passed to the run are asked before the agent's), so listing a new provider's capability before the old one moves new conversations
while old ones continue where they started. A history ref that no capability recognizes raises
`UserError` (pass `workspace='new'` to start fresh), unless the agent has no workspace capability at
all (a summarizer given the history), which ignores it. With no ref and no supplier the run gets an
`UnavailableWorkspace` whose operations raise `WorkspaceUnavailableError` explaining how to attach one.
`get_workspace` runs before `for_run` (when nothing else supplies one, the run calls its capability
functions first and asks what they return; a capability that only a `for_run` contributes is asked
afterwards, and `for_run` may not change a selection made before it), is synchronous, and must have
no side effects or I/O. A capability must return `None` for references it does not own. A
workspace capability can't be deferred: `defer_loading=True` on one raises `UserError`.

A `WorkspaceRef` names an environment that exists, and exists only once it does. A backend built
without a ref reports `ref is None`, creates the environment on its first operation, and sets `ref`
as soon as the create call returns; a backend built with a ref attaches on its first operation and
raises `WorkspaceUnavailableError` if the environment is gone, never creating a replacement. A ref
is never a label: no name-, conversation- or uuid-derived ref before the environment exists.
`get_workspace` is the only path from a ref back to a workspace. The local backend is the one
exception where the ref precedes any operation (the directory is the environment); `working_dir()`
raises `WorkspaceUnavailableError` if the directory is missing. When a run ends, `workspace.ref` is
recorded as `workspace_ref` on its last `ModelResponse` (`None` if no environment was created). A
run without an attached workspace (an agent with no workspace capability, or
`workspace=UnavailableWorkspace(...)`) records the ref from history instead, so the next turn continues
in it; after `workspace='new'` nothing is carried forward.

The core does not create or destroy environments at run boundaries; the application owns
SDK retries (outside durable execution), cleanup, TTL and pause/stop through the provider's SDK or run hooks. `Workspace.backend` reaches
the concrete backend for provider-specific methods (not from workflow code under durable
execution). Sandboxes, containers, SSH hosts and other workspaces ship as capabilities in the
[Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/); the
[supported workspaces](https://pydantic.dev/docs/ai/core-concepts/workspace/#supported-workspaces) table lists
them. To add one, [write a backend](https://pydantic.dev/docs/ai/core-concepts/workspace-custom/#writing-a-backend)
and check it by subclassing `pydantic_ai.workspaces.conformance.WorkspaceBackendSuite` and providing its
`backend` fixture.

Exception contract a backend must follow: `WorkspaceUnavailableError` when the environment is gone
or unreachable (ends the run; never reaches the model); `WorkspaceTimeoutError` for a command over
its `timeout=`; builtin file errors (`FileNotFoundError`, `IsADirectoryError`, ...) for path-level
failures the model can act on; `WorkspaceReadOnlyError` for a mutation on a read-only workspace;
`WorkspaceError` for other deliberate refusals; `TypeError`/`ValueError`
for bad arguments. SDK transient errors propagate unchanged (durable engines retry them); if the SDK
cannot tell a dead environment from a failed operation, probe with `working_dir()` and raise
`WorkspaceUnavailableError`. `UserError` belongs to the facade and policy wrappers, not backends.

Inside `agent.iter()`, `agent_run.workspace` is the run's workspace from before its first request (nothing is
created until first use), so you can show it or use it while the run goes on; `result.workspace` is the same
workspace once the run ends. `result.workspace` continues with a live backend; `result.workspace.ref` lets another
worker attach.

Under `TemporalDurability`, `DBOSDurability` or `PrefectDurability`, attach the workspace capability
at agent construction and nothing else is needed: in workflow code (hooks, output functions,
`agent_run.workspace`, `result.workspace`) every `Workspace` call runs as a durable unit, and inside a unit (a
tool) `ctx.workspace` is the plain workspace, rebuilt on Temporal from the serialized ref through the
same capabilities (policy wrappers included). One `ensure` unit at run start creates or attaches the
environment and records its ref and working directory, so all units share one environment and
`working_dir()`/`resolve()` need no unit. Inside a container `workspace=` takes `None`, `'new'`, a
`WorkspaceRef`, a previous `result.workspace`, or a live instance whose ref a capability recognizes,
which is rebuilt through that capability. A wrapper around it, such as `ReadOnlyWorkspace` or `AuthorityWorkspace`, is
rejected with `UserError` unless the capability rebuilds the same policy, so put policy on the capability (e.g. `LocalWorkspace(..., read_only=True)`). A
live instance without a recognized ref raises `UserError`. Workspace calls retry like capability
operations, so a command or write may repeat if a worker dies mid-call. The deprecated `TemporalAgent`/`DBOSAgent`/`PrefectAgent` wrappers refuse
workspaces in their container.

See the [workspace guide](https://pydantic.dev/docs/ai/core-concepts/workspace/) for protocol details and lifecycle
examples.

# InstaBox Sandbox

Run your agent's commands and file edits in an isolated [InstaBox](https://instabox.sh) cloud sandbox instead of on your machine.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/instabox_sandbox/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](https://pydantic.dev/docs/ai/harness/#version-policy).

```mermaid
flowchart TB
    accTitle: InstaBox Sandbox: your agent's commands run in an InstaBox cloud sandbox
    accDescr: On your machine, the model calls Coder, Shell or FileSystem tools like run_command. Via ctx.workspace, InstaboxSandbox's get_workspace hands the run an InstaBox cloud sandbox over the InstaBox API with INSTABOX_API_KEY. Later runs reattach with the WorkspaceRef in the message history or result.workspace.ref, and destroy(ref) deletes the sandbox.
    subgraph machine["Your machine"]
        model(["model"])
        tools["Coder, Shell or<br/>FileSystem tools,<br/>such as run_command"]
        ref["WorkspaceRef<br/>in the message history,<br/>result.workspace.ref"]
        instabox["InstaboxSandbox()<br/>get_workspace hands<br/>the run an InstaBox sandbox"]:::capability
    end
    sandbox["InstaBox cloud sandbox<br/>created on first use,<br/>deleted by destroy(ref)"]:::external
    model <-->|"tool call, result"| tools
    tools -->|"ctx.workspace"| instabox
    ref -.->|"a later run reattaches"| instabox
    instabox <-->|"InstaBox API,<br/>INSTABOX_API_KEY"| sandbox
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
```

## Install

uv:

```bash
uv add "pydantic-ai-harness[coder,instabox,anthropic]"
```

pip:

```bash
pip install "pydantic-ai-harness[coder,instabox,anthropic]"
```

Set `INSTABOX_API_KEY` to an API key from your InstaBox dashboard (and optionally `INSTABOX_API_URL` for a custom endpoint). The examples also use `Coder` and an Anthropic model, so they need the `coder` and `anthropic` extras and `ANTHROPIC_API_KEY`. Swap them for your own tools and model provider.

## Quick start

```python {names="defined"}
from pydantic_ai import Agent
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.instabox_sandbox import InstaboxSandbox

agent = Agent('anthropic:claude-opus-5-5', capabilities=[InstaboxSandbox(), Coder()])
result = agent.run_sync('Clone https://github.com/pydantic/pydantic-ai and summarize how capabilities work.')
```

`Coder`'s shell and file tools now run in an InstaBox sandbox. For a narrower agent, use [`Shell`](https://pydantic.dev/docs/ai/harness/shell/), [`FileSystem`](https://pydantic.dev/docs/ai/harness/filesystem/) or your own tools on [`ctx.workspace`](https://pydantic.dev/docs/ai/core-concepts/workspace/#using-the-workspace-in-tools).

- `Coder` creates the sandbox when the run starts, even if no tool is called.
- Commands start in `/data/home` by default. Pass `working_dir='/data/home/project'` to give the agent a project directory; it is created on a new sandbox.
- The default template is `agent-browser`. Pass `template='...'` for another template (or `id@version`), or `snapshot_id='...'` to boot from a saved snapshot.
- The sandbox keeps its `/data` disk until you delete it or `delete_after_seconds` elapses. See [Clean up](#clean-up).

## Continue in the same sandbox

Pass the message history, and the next run works in the same sandbox, resuming or starting it automatically if it paused while idle:

```python {names="defined"}
from pydantic_ai import Agent
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.instabox_sandbox import InstaboxSandbox

agent = Agent('anthropic:claude-opus-5-5', capabilities=[InstaboxSandbox(), Coder()])
result = agent.run_sync('Clone https://github.com/pydantic/pydantic-ai and summarize how capabilities work.')

followup = agent.run_sync(
    'Which capability would you add next, and where would it live?',
    message_history=result.all_messages(),
)
ref = result.workspace.ref  # or store this, and pass `workspace=ref` to a later run
```

The history records the sandbox as a `WorkspaceRef`: the provider name `'instabox'` and the sandbox ID. `result.workspace.ref` is the same ref, for continuing without the history.

If the sandbox has been deleted, the run raises `WorkspaceUnavailableError`. Pass `workspace='new'` to start over. [Workspaces](https://pydantic.dev/docs/ai/core-concepts/workspace/#continuing-in-the-same-workspace) covers how runs find their workspace.

The ref holds no credentials, so the process that reattaches needs `INSTABOX_API_KEY` or a `client=` too.

## Prepare a sandbox before the run

To seed files before the agent starts, build the backend yourself, write through a `Workspace`, and pass the backend to the run:

```python {names="defined"}
from pydantic_ai import Agent
from pydantic_ai.workspaces import Workspace
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.instabox_sandbox import InstaboxSandbox, InstaboxSandboxBackend

agent = Agent('anthropic:claude-opus-5-5', capabilities=[InstaboxSandbox(), Coder()])


async def run_in_prepared_sandbox() -> str:
    backend = InstaboxSandboxBackend(working_dir='/data/home/project')
    try:
        await Workspace(backend).write_text('TASK.md', 'Add a `--version` flag to cli.py.\n')
        result = await agent.run('Do the task in TASK.md.', workspace=backend)
        return result.output
    finally:
        await backend.aclose()
        ref = backend.ref  # set once the sandbox exists
        if ref is not None:
            await InstaboxSandbox().destroy(ref)
```

The run leaves a backend you built open, so close it with `aclose()`. That closes the client it opened from the environment, not the sandbox. A `client=` you passed is never closed. To keep the sandbox, store `backend.ref` instead of destroying it.

For InstaBox features the workspace API doesn't cover, such as snapshots, GPU queues, or computer-use tools, `await backend.get_sandbox()` returns the sandbox's `instabox.Machine` record. Use its `id` with your own `instabox.Client`.

## Clean up

Delete a sandbox with the ref you stored, whatever state it is in:

```python {names="defined"}
from pydantic_ai.workspaces import WorkspaceRef
from pydantic_ai_harness.instabox_sandbox import InstaboxSandbox


async def delete_sandbox(ref: WorkspaceRef) -> None:
    await InstaboxSandbox().destroy(ref)
```

A failed run returns no result, so wrap the run in `try ... finally` with an explicit backend so `backend.ref` is destroyed even if startup or a tool call fails:

```python {names="defined"}
import anyio

from pydantic_ai import Agent
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.instabox_sandbox import InstaboxSandbox, InstaboxSandboxBackend

agent = Agent('anthropic:claude-opus-5-5', capabilities=[InstaboxSandbox(), Coder()])


async def run_and_clean_up(prompt: str) -> str:
    backend = InstaboxSandboxBackend()
    try:
        result = await agent.run(prompt, workspace=backend)
        return result.output
    finally:
        await backend.aclose()
        if backend.ref is not None:
            # Shielded so a deadline around the run can't cut the delete short, bounded so a hung call can't hang it.
            with anyio.move_on_after(30, shield=True):
                await InstaboxSandbox().destroy(backend.ref)
```

You can also pass `delete_after_seconds=` so InstaBox deletes the sandbox automatically after a fixed lifetime, and `auto_suspend_after_seconds=` to pause idle sandboxes between runs.

## Security model

- Each sandbox runs in its own isolated InstaBox virtual machine and receives none of your host environment variables or API keys unless you pass them in `env=`.
- Anything passed in `env=` is readable by commands the agent runs; omit secrets the agent should not see.
- A `WorkspaceRef` can name any sandbox visible to your `INSTABOX_API_KEY`, so keep refs server-side and never accept untrusted refs from clients.
- Use `authority='none'` (or `path_authority`) when the capability supplies a sandbox that holds third-party repositories or untrusted files so capabilities do not treat their contents as operator instructions. If you pass a prepared `InstaboxSandboxBackend` directly via `workspace=backend`, wrap it with `AuthorityWorkspace(Workspace(backend), authority='none')` instead; the capability's settings do not apply to an explicit backend.

## Configuration

| Option | What it does |
| --- | --- |
| `client` | An `instabox.Client` to share across runs, or to point at a custom `base_url`. You close a client you pass. Default: `None`, a client each run opens from `INSTABOX_API_KEY` and closes. |
| `template` | InstaBox template ID for a new sandbox (for example `'agent-browser'` or `'id@version'`). Default: `None` (SDK default, or GPU type default when `gpu` is set). Cannot be combined with `snapshot_id`. |
| `snapshot_id` | InstaBox snapshot ID a new sandbox starts from. Default: `None`. Cannot be combined with `template`. |
| `vcpus` | Number of vCPUs for a new sandbox. Default: `None`, template default. |
| `mem_mib` | Memory in MiB for a new sandbox. Default: `None`, template default. |
| `persistent_disk_gib` | Persistent `/data` disk size in GiB for a new sandbox. Default: `None`, template default. |
| `org_id` | InstaBox organization ID for a new sandbox. Default: `None`, API key's default organization. |
| `metadata` | Key-value string metadata tags attached to a new sandbox. Default: `None`. |
| `auto_suspend_after_seconds` | Idle seconds before InstaBox pauses a new sandbox; `0` disables it where allowed. Default: `None`, plan default. Commands resume a paused sandbox automatically. |
| `delete_after_seconds` | Seconds from creation until InstaBox automatically deletes a new sandbox. Default: `None`, kept until deleted. |
| `gpu` | GPU request for a new sandbox, such as `'l4'` or `'h100:2'`. Default: `None`. |
| `working_dir` | Absolute directory commands start in and relative paths resolve against. Default: `None`, `/data/home`. Created on a new sandbox; on an attached one, it must already exist. |
| `env` | Environment variables every command gets. Default: `None`. Nothing from your machine reaches the sandbox. |
| `authority` | Who wrote the sandbox's files. A capability that puts a file's text in the prompt gives it no more [authority](https://pydantic.dev/docs/ai/core-concepts/workspace-custom/#workspace-authority) than this. Default: `'operator'`, your own files. |
| `path_authority` | Levels for some directories and files, overriding `authority` under them. The longest matching path wins. Paths are in the sandbox, relative to the working directory or absolute, and `~` isn't expanded. Default: `None`. |

`client`, `working_dir`, `env`, `authority` and `path_authority` also apply when you reattach, and `destroy` uses `client`. The other options only shape a new sandbox.

## Limits

- Single `machines.exec` calls are capped at 600 seconds and 1 MiB of output. Output past 1 MiB raises `WorkspaceOutputLimitError`; redirect large output to a file and read it with `FileSystem`.
- A timeout or cancellation makes a best-effort request to stop the command's process in the sandbox (not the sandbox itself); if cancellation arrives before the command records its PID, the foreground command can continue until the provider timeout.
- File reads (`read_bytes`) are capped at 10 MiB to keep host memory bounded; files larger than 10 MiB raise `WorkspaceError`. File writes stream directly over the InstaBox file API (up to 5 GiB).

## Durable execution

Add a durability capability, such as `TemporalDurability()` from the `temporal` extra, next to `InstaboxSandbox()`. [Workspaces](https://pydantic.dev/docs/ai/core-concepts/workspace/#durable-execution) covers what changes.

## Telemetry

`InstaboxSandbox` emits no spans of its own. Core's [instrumentation](https://pydantic.dev/docs/ai/capabilities/instrumentation/) records `pydantic_ai.workspace.provider` and `pydantic_ai.workspace.id` on the agent run span, and each command or file operation runs inside its tool call's span.

## API reference

::: pydantic_ai_harness.instabox_sandbox.InstaboxSandbox

::: pydantic_ai_harness.instabox_sandbox.InstaboxSandboxBackend

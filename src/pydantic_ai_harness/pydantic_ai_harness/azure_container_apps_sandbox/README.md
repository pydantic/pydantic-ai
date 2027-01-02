# Azure Container Apps Sandbox

Run your agent's commands and file edits in an isolated [Azure Container Apps sandbox](https://learn.microsoft.com/azure/container-apps/sandboxes-overview), a microVM in a sandbox group in your Azure subscription, instead of on your machine. Use it when command execution and workspace files need to run inside your Azure subscription, authenticated with Microsoft Entra ID (model calls and telemetry still follow your application's configuration).

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/azure_container_apps_sandbox/)

```mermaid
flowchart LR
    accTitle: Azure Container Apps Sandbox: your agent's commands run in an Azure sandbox
    accDescr: The model calls Coder, Shell or FileSystem tools. AzureContainerAppsSandbox gives the run a sandbox as ctx.workspace, so each command and file operation goes over the sandbox group's data-plane API, authenticated with your Azure credential, and runs in the sandbox microVM. The first use creates the sandbox, a later run resumes it by its WorkspaceRef, and destroy deletes it.
    model(["model"])
    tools["Coder, Shell,<br/>FileSystem tools"]
    capability["AzureContainerAppsSandbox()<br/>ctx.workspace"]:::capability
    sandbox["sandbox microVM<br/>in your sandbox group"]:::external
    model -->|"tool call"| tools
    tools --> capability
    capability <-->|"exec and file API,<br/>Microsoft Entra ID"| sandbox
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
```

## Install

uv:

```bash
uv add "pydantic-ai-harness[coder,azure-container-apps,anthropic]"
```

pip:

```bash
pip install "pydantic-ai-harness[coder,azure-container-apps,anthropic]"
```

The `azure-container-apps` extra installs [`azure-containerapps-sandbox`](https://pypi.org/project/azure-containerapps-sandbox/) and `azure-identity`. That SDK is a community preview and needs Python 3.13 or later, so the extra installs nothing on older Pythons. The `coder` extra is there because the examples use `Coder`; the sandbox itself doesn't need it. The `anthropic` extra is there because the examples use an Anthropic model; swap it for your model provider's extra, and set `ANTHROPIC_API_KEY` for the examples.

You need a [sandbox group](https://learn.microsoft.com/azure/container-apps/sandboxes-overview), and a credential with the **Container Apps SandboxGroup Data Owner** role on it. Name the group in the environment:

| Variable | What it names |
| --- | --- |
| `AZURE_SUBSCRIPTION_ID` | The subscription of the sandbox group. |
| `AZURE_RESOURCE_GROUP` | The resource group of the sandbox group. |
| `AZURE_CONTAINERAPPS_SANDBOX_GROUP` | The sandbox group. |
| `AZURE_CONTAINERAPPS_SANDBOX_REGION` | The group's region, such as `westeurope`. Used when `AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT` is unset. |
| `AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT` | Optional: the data-plane endpoint, overriding `AZURE_CONTAINERAPPS_SANDBOX_REGION`. |

The credential is [`DefaultAzureCredential`](https://learn.microsoft.com/python/api/azure-identity/azure.identity.aio.defaultazurecredential): an `az login` session, a managed identity, or the `AZURE_CLIENT_ID` family of variables. To configure the client in code instead, pass your own `SandboxGroupClient`; see [Bring your own client](#bring-your-own-client).

## Quick start

```python {names="defined"}
from pydantic_ai import Agent
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandbox
from pydantic_ai_harness.coder import Coder

agent = Agent('anthropic:claude-opus-5-5', capabilities=[AzureContainerAppsSandbox(), Coder()])
result = agent.run_sync('Write a script that prints the first 20 prime numbers, run it, and show me the output.')
```

`Coder`'s shell and file tools now run in the sandbox, not on your machine. The first operation creates a sandbox from the public `ubuntu` image with one CPU and 2 GiB of memory. With `Coder`, `RepoContext` creates it when the run starts, even without a tool call; use `Coder(repo_context=False)` to create it on the first tool call instead.

The sandbox outlives the run. After 5 minutes without use (`idle_timeout=300`) Azure suspends it, keeping its disk and memory (`auto_suspend_mode='Memory'`), and the next operation resumes it, which takes a few seconds. It stays until you delete it; see [Clean up](#clean-up).

Commands run as `sh -c` in the image's default directory. Pass a project directory, such as `AzureContainerAppsSandbox(working_dir='/home/project')`, to keep the project apart from it; it is created for you in a new sandbox.

## Continue in the same sandbox

```python {names="defined"}
from pydantic_ai import Agent
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandbox
from pydantic_ai_harness.coder import Coder

agent = Agent('anthropic:claude-opus-5-5', capabilities=[AzureContainerAppsSandbox(), Coder()])
result = agent.run_sync('Write a script that prints the first 20 prime numbers, run it, and show me the output.')

followup = agent.run_sync('Make the script take the count as an argument.', message_history=result.all_messages())
```

The follow-up run finds the sandbox in the message history, resumes it if it is suspended, and works in it, so the script is still there. Without the history, a run creates a new sandbox. If the sandbox has been deleted, the run raises `WorkspaceUnavailableError` instead of starting over in an empty one.

To come back without the message history, store `result.workspace.ref` and pass it back as `workspace=`. Pass `workspace='new'` to start a fresh sandbox even when the message history names one. The ref holds the sandbox id only, so the process that reattaches needs a client for the same sandbox group.

### How commands and files run

Azure's `exec` endpoint runs one command synchronously until it exits, with no timeout or cancellation API. To support timeouts and cancellation, each command runs detached in its own session (`setsid -f`), with stdin at EOF and its output in files under `/tmp`, while the backend polls every 10 seconds or less until it exits and then reads its output. On a timeout or cancellation, another command sends `SIGKILL` to the command's verified process group, and the timeout error carries up to the last 4 KiB of each stream. A command whose combined output passes 10 MiB is stopped and raises `WorkspaceOutputLimitError`, with the first 64 KiB of each stream; redirect large output to a file instead. A background process the command starts doesn't hold up its result. Sandboxes have outbound internet access unless you configure an egress policy on the sandbox group.

The image needs `/bin/sh` with the usual tools (`cat`, `env`, `base64`, `head`, `tail`, `wc`, `mkdir`, `rm`, `find`, `readlink`, and others) and `setsid`, which `ubuntu` has. Stopping a command on timeout or cancellation needs `setsid`, so on an image without it every command raises `WorkspaceError` before it starts.

Binary file reads and writes use the sandbox group's native file API, and follow symlinks. Because the file API blocks on FIFOs and devices, reads first verify that the path is a regular file with a short check, and reading a FIFO or a device raises `OSError`. The file API refuses a write whose last component is a symlink, dangling or not, so such a write resolves the leaf symlink chain with `readlink` and retries once on the resolved path. Writing to a FIFO ends with the service dropping the connection and raises `OSError`. Metadata operations (`stat`, `list_dir`, `make_dir`, `remove`, `exists`, and `realpath`) run as short shell commands. On the `ubuntu` image, commands run as `root`, and file operations have root's access.

See [Workspaces](https://pydantic.dev/docs/ai/core-concepts/workspace/) for more.

## Prepare a sandbox before the run

To seed files before the agent starts, create the backend yourself, work in it through `Workspace`, and pass it to the run:

```python {names="defined"}
import asyncio

from pydantic_ai import Agent
from pydantic_ai.workspaces import Workspace
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandbox, AzureContainerAppsSandboxBackend
from pydantic_ai_harness.coder import Coder

agent = Agent('anthropic:claude-opus-5-5', capabilities=[AzureContainerAppsSandbox(), Coder()])


async def main() -> None:
    backend = AzureContainerAppsSandboxBackend(working_dir='/home/project')
    try:
        workspace = Workspace(backend)
        await workspace.write_text('calc.py', 'def add(a, b):\n    return a - b\n')
        result = await agent.run('Fix the bug in calc.py and show that it works.', workspace=backend)
        print(result.output)
    finally:
        try:
            if (ref := backend.ref) is not None:
                await AzureContainerAppsSandbox().destroy(ref)
        finally:
            await backend.aclose()


if __name__ == '__main__':
    asyncio.run(main())
```

A backend you build without `client=` opens its own client on first use; `aclose()` closes it, and leaves the sandbox running.

## Bring your own client

`AzureContainerAppsSandbox(client=...)` takes a `SandboxGroupClient` from `azure.containerapps.sandbox.aio`, for a credential or endpoint the environment doesn't give. Runs share it, so build it once on the event loop that runs them, and close it yourself:

```python {names="defined"}
import asyncio

from azure.containerapps.sandbox import endpoint_for_region
from azure.containerapps.sandbox.aio import SandboxGroupClient
from azure.identity.aio import ManagedIdentityCredential
from pydantic_ai import Agent
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandbox
from pydantic_ai_harness.coder import Coder


async def main() -> None:
    async with ManagedIdentityCredential() as credential, SandboxGroupClient(
        endpoint_for_region('westeurope'),
        credential,
        subscription_id='<subscription>',
        resource_group='my-rg',
        sandbox_group='my-sandboxes',
    ) as client:
        agent = Agent('anthropic:claude-opus-5-5', capabilities=[AzureContainerAppsSandbox(client=client), Coder()])
        result = await agent.run('Run pwd.')
        print(result.output)


if __name__ == '__main__':
    asyncio.run(main())
```

Without `client=`, each run opens a client and a `DefaultAzureCredential` from the environment and closes both when the run ends (or after each operation when a backend is used outside an owning run, such as in a durable activity).

## Use different credentials for each user

When each tenant has their own Azure subscription, sandbox group, or credential, pass a sync or async callable `(ctx: RunContext[Deps]) -> SandboxGroupClient | Awaitable[SandboxGroupClient]` as `client=`. The callable runs lazily on first workspace use (so async secret or database lookups are supported) and must return a fresh `SandboxGroupClient` on each call rather than caching one across runs: the capability closes each returned client when its run ends (and after each operation inside a durable activity), while your credential's lifetime remains yours:

```python {names="defined"}
from dataclasses import dataclass

from azure.containerapps.sandbox import endpoint_for_region
from azure.containerapps.sandbox.aio import SandboxGroupClient
from azure.core.credentials_async import AsyncTokenCredential
from pydantic_ai import Agent, RunContext
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandbox
from pydantic_ai_harness.coder import Coder


@dataclass
class Tenant:
    region: str
    subscription_id: str
    resource_group: str
    sandbox_group: str
    credential: AsyncTokenCredential


def tenant_client(ctx: RunContext[Tenant]) -> SandboxGroupClient:
    return SandboxGroupClient(
        endpoint_for_region(ctx.deps.region),
        ctx.deps.credential,
        subscription_id=ctx.deps.subscription_id,
        resource_group=ctx.deps.resource_group,
        sandbox_group=ctx.deps.sandbox_group,
    )


agent = Agent('anthropic:claude-opus-5-5', deps_type=Tenant, capabilities=[AzureContainerAppsSandbox(client=tenant_client), Coder()])
```

Because `WorkspaceRef` stores only the sandbox id, call `destroy(ref)` and `backend(ref)` with that tenant's `SandboxGroupClient` directly (for example `AzureContainerAppsSandbox(client=client).destroy(ref)`).

## Clean up

Ending a run doesn't delete the sandbox: a suspended sandbox keeps its disk until you delete it with `destroy(ref)`. If a run is cancelled while Azure creates the sandbox, the ref is still recorded once Azure answers; the id is also logged (see [Telemetry](#telemetry)). Delete a sandbox with the ref you stored:

```python {names="defined"}
from pydantic_ai.workspaces import WorkspaceRef
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandbox


async def delete_sandbox(ref: WorkspaceRef) -> None:
    await AzureContainerAppsSandbox().destroy(ref)
```

`destroy(ref)` requests deletion of the sandbox by its id without resuming it (returning once Azure accepts the delete); deleting one that is already gone returns quietly. `AzureContainerAppsSandbox.backend(ref)` constructs an attached backend without I/O.

## Configuration

| Option | What it does |
| --- | --- |
| `client` | A `SandboxGroupClient` for the sandbox group (which you close), or a sync or async callable `(ctx: RunContext[Deps]) -> SandboxGroupClient | Awaitable[SandboxGroupClient]` returning a fresh per-tenant client on each call (do not cache across runs: the capability closes each returned client when the run ends). Default: `None`, a client per run from the environment, authenticated with `DefaultAzureCredential`. Code only: an agent spec cannot set it. |
| `disk` | Public image a new sandbox starts from. Default: `None`, `'ubuntu'` unless `disk_id` or `snapshot_id` is given. |
| `disk_id` | Private image a new sandbox starts from, instead of `disk`. Default: `None`. |
| `snapshot_id` | Snapshot a new sandbox starts from, instead of `disk`. Cannot be combined with `cpu`, `memory`, `idle_timeout`, or `auto_suspend_mode`: a restored sandbox keeps the snapshot's size and suspend policy. Azure's SDK omits labels on snapshot restores, so durable-execution retries cannot reconcile an ambiguous create by label. Default: `None`. |
| `cpu` | CPU of a new sandbox, in Kubernetes quantity form. Default: `None` (`'1000m'`, one core, when not restoring from a snapshot). |
| `memory` | Memory of a new sandbox, in Kubernetes quantity form. Default: `None` (`'2048Mi'` when not restoring from a snapshot). |
| `idle_timeout` | Seconds without use after which Azure suspends a new sandbox. Default: `None` (`300` when not restoring from a snapshot). An operation after this long resumes the sandbox first. |
| `auto_suspend_mode` | What a suspended sandbox keeps: `'Memory'` (disk and memory, so background processes carry on) or `'Disk'`. Default: `None` (`'Memory'` when not restoring from a snapshot). |
| `working_dir` | Absolute directory commands start in and relative paths resolve against. Default: `None`, the image's own. Created in a new sandbox; in an attached one it must already exist. |
| `env` | Environment variables every command gets. Default: `None`. Nothing from your machine's environment reaches the sandbox. The agent's commands can read these values, so leave out secrets the agent should not see. |
| `authority` | Who wrote the sandbox's files. A capability that puts a file's text in the prompt gives it no more [authority](https://pydantic.dev/docs/ai/core-concepts/workspace-custom/#workspace-authority) than this. Default: `'operator'`, your own files. Use `'user'` for the user's files, and `'none'` for files nobody on your side wrote, such as a cloned third-party repository. It can also map paths to levels, such as `{'vendor': 'none'}` (`'.'` is the working directory, the longest matching path wins, and `~` isn't expanded). |
| `path_authority` | Deprecated: put these paths in the `authority` mapping instead. Default: `None`. |

Pass at most one of `disk`, `disk_id` and `snapshot_id`. The image and size options only shape a new sandbox; `idle_timeout`, `working_dir` and `env` also apply when you reattach.

`AzureContainerAppsSandbox` needs asyncio: the Azure SDK runs every request on it, so under Trio every operation raises `UserError`.

## Durable execution

Add a durability capability, such as `TemporalDurability()` from the `temporal` extra, next to `AzureContainerAppsSandbox()`. [Workspaces](https://pydantic.dev/docs/ai/core-concepts/workspace/#durable-execution) covers what changes.

- Pass one `SandboxGroupClient` per worker via `AzureContainerAppsSandbox(client=...)`. Without `client=`, each workspace operation inside a durable activity opens and closes its own client and `DefaultAzureCredential`.
- A retried sandbox creation finds the existing sandbox by its `pydantic-ai-create` label rather than creating a second one, except when restoring from `snapshot_id` (Azure's SDK omits labels on snapshot restores).
- If Azure suspends the sandbox during a long workflow wait, the next operation resumes it automatically.

## Telemetry

`AzureContainerAppsSandbox` records creating its sandbox, or attaching to the one `ref` names, as a `workspace create` or `workspace attach` span, under the call that needed it ([workspace spans](https://pydantic.dev/docs/ai/logfire/#workspace-spans)), with `pydantic_ai.workspace.provider` and `pydantic_ai.workspace.id`. A failure sets `error.type` and an error status. Core's [instrumentation](https://pydantic.dev/docs/ai/capabilities/instrumentation/) records `pydantic_ai.workspace.provider` and `pydantic_ai.workspace.id` on the agent run span, and each command or file operation is a [`workspace {operation}` span](https://pydantic.dev/docs/ai/logfire/#workspace-spans) under its tool call's span. The Azure SDK traces its own requests through `azure-core`'s tracing when you enable it. Creating a sandbox also logs `Created Azure Container Apps sandbox <id>` at INFO on the `pydantic_ai_harness.azure_container_apps_sandbox._lifecycle` logger, so the id is on record even if the run ends before it is stored.

## API reference

::: pydantic_ai_harness.azure_container_apps_sandbox.AzureContainerAppsSandbox

::: pydantic_ai_harness.azure_container_apps_sandbox.AzureContainerAppsSandboxBackend

---
title: Agent37 Sandbox
description: Run a Pydantic AI agent's shell commands and file operations in a persistent Agent37 instance.
---

# Agent37 Sandbox

Use an [Agent37](https://www.agent37.com/docs/) instance to keep project files and tools between agent runs. The agent and its model requests run in your Python process. Tool commands and file operations run inside the instance.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/agent37_sandbox/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

## Install

```bash
pip/uv-add "pydantic-ai-harness[coder,anthropic]"
```

Set `AGENT37_API_KEY` to your Agent37 API key, or pass `api_key=` to the capability. Your Agent37 workspace must have funds to create instances. The example also uses the `coder` and `anthropic` extras and `ANTHROPIC_API_KEY`. Agent37 support itself requires no extra.

## Run an agent

```python {names="defined" test="skip - requires an Agent37 API key and a funded workspace"}
from pydantic_ai import Agent
from pydantic_ai_harness import Agent37Sandbox, Coder

sandbox = Agent37Sandbox(working_dir='/home/node/workspace')
agent = Agent('{{ anthropic:large }}', capabilities=[sandbox, Coder()])


async def work_on_project() -> str:
    backend = sandbox.backend()
    try:
        result = await agent.run('Create a README for this project.', workspace=backend)
        followup = await agent.run('Summarize the README.', workspace=result.workspace.ref)
        return followup.output
    finally:
        if backend.ref is not None:
            await sandbox.destroy(backend.ref)
```

Use [`Shell`](shell.md) and [`FileSystem`](filesystem.md) for command and file tools without the full `Coder` capability. With `Coder`, repository context can access the workspace as the run starts. `Coder(repo_context=False)` skips that startup access.

The first operation creates an `agent37-base` instance. Commands use the image's default user and home directory unless you set an absolute `working_dir`. A new instance creates that directory. An attached instance must already have it. `sandbox.backend()` also works before an agent run. Wrap it in [`Workspace`][pydantic_ai.workspaces.Workspace] to seed files.

Store `result.workspace.ref` or continue from message history to reuse the instance. The ref contains the provider `agent37` and the instance ID. The attaching process needs credentials for the same Agent37 workspace. If Agent37 no longer has the instance, the run raises [`WorkspaceUnavailableError`][pydantic_ai.workspaces.WorkspaceUnavailableError].

## Instance lifecycle

An instance persists and can accrue charges after the run. When you are done, `await sandbox.destroy(ref)` deletes it and ends its billing. Save any files you need before deletion. Agent37 keeps a recovery copy for seven days under its [privacy policy](https://www.agent37.com/privacy#data-retention).

To tag newly created instances, pass `metadata`. To sleep when idle, pass `auto_sleep=True` and optionally set `idle_timeout_seconds`. An exec request can wake a sleeping instance. A manually stopped instance needs an explicit start in Agent37. To delete an instance after it stays asleep or stopped for a period, set `auto_delete_seconds`. These options apply at creation.

## Command and file behavior

Agent37 caps stdout and stderr at 512 KB each. Truncated results raise [`WorkspaceOutputLimitError`][pydantic_ai.workspaces.WorkspaceOutputLimitError]. Redirect large output to a file to read it in chunks. The base template's shell and utilities handle file operations, including binary transfers. An attached instance needs Python 3 and the standard Linux shell utilities. An optional caller-owned `http_client` handles requests to both Agent37 APIs.

When a command times out or its caller cancels, the backend asks the remote supervisor to stop the foreground process group. A failed stop or interrupted exec can leave a command running. Treat an interrupted command's outcome as unknown before running it again.

## Security model

Commands run with the Agent37 instance user's permissions. The working directory chooses where commands start. Agent37 controls instance network access and isolation. Bind saved refs to the application user who owns them before reattaching. Use `authority` and `path_authority` to label workspace content by origin.

## Telemetry

The capability uses core workspace spans for the provider and workspace ID. It emits no additional spans.

## API reference

::: pydantic_ai_harness.agent37_sandbox.Agent37Sandbox

::: pydantic_ai_harness.agent37_sandbox.Agent37SandboxBackend

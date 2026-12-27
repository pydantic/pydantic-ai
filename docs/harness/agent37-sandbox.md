---
title: Agent37 Sandbox
description: Run a Pydantic AI agent's shell commands and file operations in a persistent Agent37 instance.
---

# Agent37 Sandbox

Use an [Agent37](https://www.agent37.com/docs/) instance to keep project files and tools between agent runs. The agent and its model requests run in your Python process. Tool commands and file operations run inside the instance.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/agent37_sandbox/)

## Install

```bash
pip/uv-add "pydantic-ai-harness[coder,anthropic]"
```

Set `AGENT37_API_KEY` to your Agent37 API key, or pass `api_key=` when constructing the capability in Python. An agent spec reads the key from the environment. The base Harness package includes Agent37 support. The example also uses the `coder` and `anthropic` extras and `ANTHROPIC_API_KEY`. See [Agent37 API authentication](https://www.agent37.com/docs/agents-api/concepts#two-planes-one-key).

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

The first operation on a fresh workspace provisions an [`agent37-base` instance](https://www.agent37.com/docs/agents-api/templates#system-catalog). Check [Agent37's funding requirements](https://www.agent37.com/docs/agents-api/instances/create#funding-and-readiness) before starting the run. By default, commands start in the image user's home directory. Set an absolute `working_dir` to choose a different directory. Harness creates it on a fresh instance. For an existing instance, prepare the directory before attaching. `sandbox.backend()` also works before an agent run. Wrap it in [`Workspace`][pydantic_ai.workspaces.Workspace] to seed files.

Store `result.workspace.ref` or continue from message history to reuse the instance. The ref contains the provider `agent37` and the instance ID. The attaching process needs credentials for the same Agent37 workspace. If Agent37 no longer has the instance, the run raises [`WorkspaceUnavailableError`][pydantic_ai.workspaces.WorkspaceUnavailableError].

## Instance lifecycle

The instance stays available after the run. See [Agent37 usage metering](https://www.agent37.com/docs/agents-api/billing#per-minute-metering) for how charges accrue. Save any files you need, then call `await sandbox.destroy(ref)` when finished. See [what deletion does](https://www.agent37.com/docs/agents-api/instances/delete#what-deletion-does) and [Agent37's data retention policy](https://www.agent37.com/privacy#data-retention).

Set `metadata` to tag a new instance. Set `auto_sleep=True` and optionally `idle_timeout_seconds` for [Agent37 auto-sleep](https://www.agent37.com/docs/agents-api/instance-auto-sleep). Set `auto_delete_seconds` for [Agent37 auto-delete](https://www.agent37.com/docs/agents-api/instance-auto-delete). These options apply at creation. For existing instances, see [what wakes a sleeping instance](https://www.agent37.com/docs/agents-api/instance-auto-sleep#decide-what-wakes-an-instance) and [how to start a stopped instance](https://www.agent37.com/docs/agents-api/instances/start#behavior-and-errors).

## Command and file behavior

Harness raises [`WorkspaceOutputLimitError`][pydantic_ai.workspaces.WorkspaceOutputLimitError] when Agent37 reports [truncated output](https://www.agent37.com/docs/agents-api/exec#response). Redirect large output to a file to read it in chunks. Harness performs file operations, including binary transfers, through commands in the workspace. It writes a file larger than 96 KiB in pieces, with up to 8 commands at a time out of the [48 an instance runs at once](https://www.agent37.com/docs/agents-api/exec), and replaces the target only once every piece has arrived. An attached instance needs Python 3, a writable `/tmp`, and standard Linux shell utilities. An optional caller-owned `http_client` handles requests to both [Agent37 API endpoints](https://www.agent37.com/docs/agents-api/concepts#two-planes-one-key).

[Agent37's exec limit](https://www.agent37.com/docs/agents-api/exec#response) still applies when you set a longer `timeout`. When a command times out or its caller cancels, the backend asks the remote supervisor to stop the foreground process group. The pieces of a large file get no stop: each one ends by itself once it has written the data it carries, and it cannot change the target. Check the command's outcome before resubmitting an interrupted exec.

## Security model

Commands run with the Agent37 instance user's permissions. The working directory chooses where commands start. Bind saved refs to the application user who owns them before reattaching. Use `authority`, a level or a mapping of paths to levels, to label workspace content by origin. For network boundaries, see [what an Agent37 network policy covers](https://www.agent37.com/docs/agents-api/instance-network#what-a-policy-covers).

## Telemetry

The capability uses core workspace spans for the provider and workspace ID. It emits no additional spans.

## API reference

::: pydantic_ai_harness.agent37_sandbox.Agent37Sandbox

::: pydantic_ai_harness.agent37_sandbox.Agent37SandboxBackend

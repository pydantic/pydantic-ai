---
title: Bead Sandbox
description: "Run a Pydantic AI agent's commands and file edits in an isolated bead cloud sandbox instead of on your machine."
---

# Bead Sandbox

Run your agent's commands and file edits in an isolated [bead](https://bead.run) cloud sandbox instead of on your machine.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/bead_sandbox/)

## Install

~~~bash
uv add "pydantic-ai-harness[bead,coder]"
~~~

Set BEAD_API_KEY to an organization key that can create sandboxes. The examples also use Coder, so they need the coder extra; add your model provider's extra and API key as usual.

## Quick start

~~~python
from pydantic_ai import Agent
from pydantic_ai_harness.bead_sandbox import BeadSandbox
from pydantic_ai_harness.coder import Coder

agent = Agent('anthropic:claude-sonnet-4-5', capabilities=[BeadSandbox(), Coder()])
result = agent.run_sync('List the files in the workspace and summarize them.')
~~~

Coder's shell and file tools run in the bead sandbox. You can use Shell, FileSystem, or your own tools with ctx.workspace instead.

The sandbox is created on first use and remains available until you destroy it or its timeout expires. Always clean up sandboxes your application no longer needs.

## Continue in the same sandbox

Pass the message history to a later run, or store the workspace reference and pass it explicitly:

~~~python
from pydantic_ai import Agent
from pydantic_ai_harness.bead_sandbox import BeadSandbox
from pydantic_ai_harness.coder import Coder

agent = Agent('anthropic:claude-sonnet-4-5', capabilities=[BeadSandbox(), Coder()])
first = agent.run_sync('Create a file named notes.txt with a one-line summary.')
followup = agent.run_sync('Read notes.txt and improve the summary.', message_history=first.all_messages())
ref = first.workspace.ref
assert ref is not None
assert ref.provider == 'bead'
same_sandbox = agent.run_sync('List notes.txt.', workspace=ref)
~~~

The reference contains the provider name and sandbox ID, not credentials. A process that reattaches must have BEAD_API_KEY set (or pass a configured e2b.E2B client to BeadSandbox). If the sandbox is gone, the run raises WorkspaceUnavailableError; pass workspace='new' to start over.

## Configuration

BeadSandbox has the same workspace options as E2BSandbox: template, allow_internet_access, sandbox_timeout, idle_timeout, working_dir, env, network, authority, path_authority, and desktop. See [bead API compatibility](https://docs.bead.run/e2b-compatibility) for supported templates and options. The default sandbox is suitable for ordinary command and file operations.

For an application that creates a backend directly:

~~~python
from pydantic_ai_harness.bead_sandbox import BeadSandboxBackend
backend = BeadSandboxBackend(working_dir='/home/user/project')
~~~

## Clean up

Destroy a sandbox by its stored reference. This also works when it is paused:

~~~python
from pydantic_ai.workspaces import WorkspaceRef
from pydantic_ai_harness.bead_sandbox import BeadSandbox

async def destroy(ref: WorkspaceRef) -> None:
    await BeadSandbox().destroy(ref)
~~~

If a run fails before your application stores the result, use the backend's ref when available or retain the ID from your application logs so the sandbox can be destroyed later.

## Telemetry

This capability uses the Harness's existing workspace instrumentation. Agent run spans record the workspace provider and ID, and individual tool calls record the commands and file operations they perform.

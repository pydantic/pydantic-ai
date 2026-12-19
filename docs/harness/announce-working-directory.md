---
title: Announce Working Directory
description: "Tell a Pydantic AI agent its workspace's working directory, once, for your own tools as well as FileSystem and Shell."
---

# Announce Working Directory

Tell the model the workspace's working directory, so it uses relative paths instead of guessing absolute ones. [FileSystem](filesystem.md) and [Shell](shell.md) add it themselves; add it yourself when your agent's own tools work in the run's workspace.

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: Announce Working Directory: name the workspace's directory in the instructions
    accDescr: Before the first model request, AnnounceWorkingDirectory asks the run's workspace for working_dir(), starting a sandbox that isn't running yet. The model's instructions then say the working directory is that path, so the model uses relative paths. Without a workspace, or with one that is gone, the line is left out.
    announce["AnnounceWorkingDirectory()<br/>before the first request"]:::capability
    workspace["run's workspace<br/>working_dir(), starts<br/>a sandbox if needed"]:::external
    instructions["instructions: The working<br/>directory is /home/me/project"]
    model(["model<br/>uses relative paths"])
    missing["no workspace,<br/>or one that is gone:<br/>line left out"]:::blocked
    announce <-->|"asks for its directory"| workspace
    announce --> instructions
    instructions --> model
    announce -.-x missing
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Usage

```bash
pip/uv-add 'pydantic-ai-harness[anthropic]'
```

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import AnnounceWorkingDirectory

agent = Agent('{{ anthropic:large }}', capabilities=[LocalWorkspace('.'), AnnounceWorkingDirectory()])
```

The model's instructions then include the line: The working directory is `/home/me/project`.

## Starting a sandbox

The line asks the workspace for its directory with `working_dir()`. A sandbox that isn't running yet is started to answer, before the first request, even if the model never calls a tool. Without a workspace, or with one that is gone, the line is left out, and the first tool call reports why.

## Composition

`AnnounceWorkingDirectory` has a fixed `id`, so any number of them on one agent, including the ones `FileSystem` and `Shell` bring, merge into one line. A `FileSystem` or `Shell` with `defer_loading=True` doesn't bring it, so a sandbox isn't started for tools the model may never load. It names the directory in its own block of instructions instead, which the model receives when it loads the capability, so the workspace starts at the load (at the start of the run under durable execution) and the model knows the directory before its first file call. If an `AnnounceWorkingDirectory` is active as well, whether yours or one an always-on `FileSystem` or `Shell` brought, the deferred block leaves the line out. Two deferred capabilities that are both loaded each state it in their own block.

See the [source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/announce_working_directory/).

## Telemetry

`AnnounceWorkingDirectory` emits no spans, events, or callbacks. It adds one line to the model's instructions, which the `chat` span records. To state the directory it asks the workspace, which starts a sandbox that isn't running yet (see [Starting a sandbox](#starting-a-sandbox)); that work happens before the first request, outside any tool call.

## API reference

::: pydantic_ai_harness.AnnounceWorkingDirectory

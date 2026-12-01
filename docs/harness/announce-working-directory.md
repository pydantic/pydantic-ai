---
title: Announce Working Directory
description: "Tell a Pydantic AI agent its workspace's working directory, once, for your own tools as well as FileSystem and Shell."
---

# Announce Working Directory

Tell the model the workspace's working directory, so it uses relative paths instead of guessing absolute ones. [FileSystem](filesystem.md) and [Shell](shell.md) add it themselves; add it yourself when your agent's own tools work in the run's workspace.

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

## Usage

```bash
pip/uv-add pydantic-ai-harness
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

`AnnounceWorkingDirectory` has a fixed `id`, so any number of them on one agent, including the ones `FileSystem` and `Shell` bring, merge into one line. A `FileSystem` or `Shell` with `defer_loading=True` doesn't bring it, so a sandbox isn't started for tools the model may never load; add `AnnounceWorkingDirectory()` yourself to name the directory anyway.

See the [source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/announce_working_directory/).

## Telemetry

`AnnounceWorkingDirectory` emits no spans, events, or callbacks. It adds one line to the model's instructions, which the `chat` span records. To state the directory it asks the workspace, which starts a sandbox that isn't running yet (see [Starting a sandbox](#starting-a-sandbox)); that work happens before the first request, outside any tool call.

## API reference

::: pydantic_ai_harness.AnnounceWorkingDirectory

---
title: Report Stale Files
description: "Tell a Pydantic AI agent when a workspace file it read or wrote has since changed or been deleted, before it reasons from or edits an out-of-date copy."
---

# Report Stale Files

Tell the model when a file it read or wrote has since changed or been deleted in the workspace, so it doesn't reason from, or edit against, an out-of-date copy.

A coding agent reads `src/config.py`, makes several more tool calls, and meanwhile the user, another agent, or a build step changes or deletes the file. The model can't see that, so it keeps working from what it read. [`FileSystem`](filesystem.md)'s `expected_hash` rejects a stale write, but only once the model writes, and only when it passes the hash. `ReportStaleFiles` tells the model before its next request instead.

## Usage

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import FileSystem, ReportStaleFiles

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[LocalWorkspace('.'), FileSystem(), ReportStaleFiles()],
)
```

## How it works

```mermaid
flowchart TB
    accTitle: Report Stale Files: name files that changed since the model saw them
    accDescr: FileSystem tools emit read and write events, and ReportStaleFiles records each file's content hash. The user, another agent, or a build step changes or deletes a file in the workspace. Before the next model request, ReportStaleFiles reads the recorded files through the workspace. The files whose hash no longer matches, or that were deleted, are stated as a StaleFilesState, which the model is sent when the set of stale files changes.
    fs["FileSystem tools<br/>read and write files"]
    rec["ReportStaleFiles()<br/>records content hashes"]:::capability
    other["user, another agent,<br/>or a build step"]:::external
    ws[("workspace")]:::external
    check["ReportStaleFiles()<br/>re-reads recorded files<br/>before each request"]:::capability
    part["StaleFilesState states<br/>changed and deleted files"]
    model["model"]:::external
    fs -->|"FileReadEvent,<br/>FileWrittenEvent"| rec
    other -->|"changes or<br/>deletes a file"| ws
    rec --> check
    ws --> check
    check -->|"changed or deleted"| part --> model
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

- It records the content hash of every file a [`FileSystem`](filesystem.md) tool reads or writes, from the `FileReadEvent` and `FileWrittenEvent` it emits. A file tool of your own takes part by emitting the same events. The model's own writes and edits refresh the record, so they are not reported.
- Before each model request, it reads the recorded files through the run's [workspace](../workspace.md) (`ctx.workspace`), so it works the same on a local directory, a remote sandbox, or a filesystem-only workspace. The files whose bytes no longer match their record are stated as a `StaleFilesState`, a [statement of state](../capabilities/custom.md#state), listed under `Changed:` and `Deleted:`. The model is told what they are with each full statement, in the application's voice: "Files you read or wrote that changed or were deleted in the workspace since, so what you saw of them is out of date. Read a changed file again before relying on it or editing it."

    ```text
    Changed:
    - `src/config.py`
    ```

- The model is told when the set of stale files changes, not on every request: an unchanged set adds nothing to the history, and a change is sent as a diff when that's shorter. A changed or deleted file stays stale until the model reads or writes it again, or it's back to the content the model saw, and the statement is withdrawn once no file is stale. A file that can't be read for another reason, such as a permission error or a workspace failure, keeps how it was last found and is checked again on the next request. A file whose size the workspace doesn't report is not read, and one that grew past `max_checked_bytes` between its `stat` and its read is forgotten until the model reads it again, and withdrawn from the statement if it was stated. A file replaced by a directory counts as deleted. After a [compaction](../message-history.md#compact-when-the-context-window-fills), the current set is stated again.
- Paths are named the way the file tools take them: relative to the workspace's working directory, or absolute when outside it. The most recently read or written file comes first.
- The statement stays in the message history, so it never moves the cached prefix.
- The paths are named by whoever can write to the workspace, so the statement has the [authority](../workspace-custom.md#workspace-authority) of the workspace's files: in the application's voice by default, and framed as data for a workspace with less, such as `LocalWorkspace('.', authority='none')`. A path that looks like a framework frame, such as one holding `<system>`, is counted rather than named. Read the current set with `StaleFilesState.current(messages, 'stale_files')`: its `content.value` holds every changed and deleted path, as `{'changed': [...], 'deleted': [...]}`. Histories stored by releases before `ReportStaleFiles` stated a `StaleFilesState` hold `StaleFilesPart` notices, which still load; the class is deprecated.

## Options

| Option | Default | What it does |
|---|---|---|
| `max_tracked_files` | `100` | How many files to record per conversation. Past it, the least recently read or written file is dropped. Also how many files one statement keeps: files the history states that aren't recorded fill only what's left. |
| `max_reported_files` | `20` | How many paths one statement names. The rest are counted (`- and 3 more`). |
| `max_checked_bytes` | `8 << 20` (8 MiB) | How many bytes of recorded files to read before one request, most recently read or written first. A file that doesn't fit in what is left is not checked on that request. |

Every check reads each recorded file in full, which detects a rewrite that keeps the size. Before every request, each recorded file costs a `realpath`, a `stat` and a read, one file after another, even when nothing changed. On a remote workspace each is a round trip, and on a backend without native `realpath` that one runs a shell command, so with the defaults a remote sandbox can pay up to 300 sequential round trips per request. `max_checked_bytes` bounds the bytes read; lower `max_tracked_files` if requests slow down.

Two `ReportStaleFiles` on one agent share the default `id` `'report_stale_files'` and combine into one, so the stale files are stated once; an option both set takes the later value. A `ReportStaleFiles` passed to a run replaces the agent's. To keep two apart, give one its own `id`.

## Scope

- Records are kept in process memory, per conversation. They are held on the instance the agent was built with and keyed by the run's `conversation_id`, so a run continued from an earlier run's `message_history` is told about changes made between the runs. A conversation continued through another instance, process, or worker starts with no records: it keeps the files its history states as stale stated until the model reads or writes them again, rather than withdrawing them, as far as `max_tracked_files` leaves room, and a run in another workspace than the one a file was read in doesn't check that file or keep it stated. An instance keeps the 1,024 most recently used conversations.
- Only files reported through the events are recorded. A file the model read with a shell command is not.
- A check doesn't follow a path that now leads elsewhere. A recorded file whose real path changed since it was read, such as one replaced by a symlink to a file the file tools would refuse, is forgotten rather than read, until the model reads it again, and withdrawn from the statement if it was stated.
- Durable execution is refused, deferred loading included. With a durability capability such as `TemporalDurability`, building the agent fails, as does a run given one: the records are process memory, which a replay or another worker does not have.

## Telemetry

`ReportStaleFiles` emits no spans of its own. Each statement is part of the request it is sent with, so it appears in the model request span that Pydantic AI's [instrumentation](../capabilities/instrumentation.md) records.

## API reference

- [`pydantic_ai_harness.report_stale_files` source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/report_stale_files/)

::: pydantic_ai_harness.ReportStaleFiles

::: pydantic_ai_harness.report_stale_files.StaleFilesState

::: pydantic_ai_harness.report_stale_files.StaleFilesPart

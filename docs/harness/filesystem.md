---
title: FileSystem
description: "Give a Pydantic AI agent tools to read, write, edit, list, and search files in the run's workspace, bounded by one directory with allow, deny, and read-only glob patterns."
---

# FileSystem

`FileSystem` gives an agent a fixed set of file tools (read, write, edit, list,
search, find, create, and inspect), all scoped to a single `root_dir` in the
run's workspace. Every path is resolved, symlinks included, and
containment-checked before any I/O, and access is filtered through allow, deny,
and read-only glob patterns.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/file_system/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: FileSystem: file tools bounded by one directory
    accDescr: The model calls FileSystem tools such as read_file, write_file and edit_file, which before any I/O resolve the path, check it is inside root_dir and match the patterns. They reject calls outside root_dir, denied or writing to a read-only path and pass allowed ones to the workspace root_dir/. Before a change your listener gets FileChangeRequestedEvent and can call cancel(reason).
    model(["model"])
    tools["FileSystem()<br/>read_file, write_file,<br/>edit_file and more"]:::capability
    checks["resolve the path, check<br/>it is inside root_dir,<br/>match the patterns"]:::capability
    rejected["outside root_dir,<br/>denied, or a write<br/>to a read-only path"]:::blocked
    workspace["workspace<br/>root_dir/"]
    listener["your listener<br/>can call cancel(reason)"]
    model <-->|"tool call, result"| tools
    tools -->|"before any I/O"| checks
    checks -.-x|"rejects"| rejected
    checks -->|"allowed"| workspace
    checks -.->|"FileChangeRequestedEvent<br/>before a change"| listener
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## The problem

Letting an agent touch the filesystem directly is risky: path traversal
(`../../etc/passwd`), clobbering `.git`, or leaking `.env` secrets.

`FileSystem` centralizes those guards. It exposes one bounded toolset so you
configure the boundary once and reuse it across agents.

## Usage

Add `FileSystem` to your agent's `capabilities`, with the directory the files live in:

```python
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai_harness import FileSystem

Path('./workspace').mkdir(exist_ok=True)
agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[FileSystem(working_dir='./workspace')],
)

result = agent.run_sync('Read config.toml and tell me the package name.')
print(result.output)
```

`root_dir` defaults to the workspace's working directory, so the agent above can
reach `./workspace` and nothing outside it through the file tools.

## Where files live

`FileSystem` reads and writes files in the run's
[workspace](https://pydantic.dev/docs/ai/core-concepts/workspace/): your machine with `LocalWorkspace`, or
a sandbox. A run without a workspace fails at its start.

`FileSystem(working_dir='./workspace')` is shorthand for adding `LocalWorkspace('./workspace')`
(`WindowsWorkspace` on Windows) next to `FileSystem()`. Use the workspace capability instead to set its
`env`, `read_only` or `authority`, or to use a sandbox: a run that has another workspace as well fails at its
start rather than picking one.

[Why the workspace is a separate capability](../workspace.md#why-the-workspace-is-a-separate-capability) explains why none is picked for you.

With a read-only workspace (`LocalWorkspace(..., read_only=True)`), only the
read tools are offered. `list_files` and `grep` run `rg` inside the workspace;
where it can't run commands, they walk its files instead, as `find_files` and
`search_files` do.

## Tools

`FileSystem` contributes eight tools by default, plus two opt-in ripgrep tools and three opt-in tools that delete, move and copy files, all path-scoped to `root_dir`:

| Tool | Purpose |
|---|---|
| `read_file` | Read a text file with line numbers and a content hash. `offset` (the 1-indexed line to start from) and `limit` page through it, up to `max_read_lines` lines and `max_read_chars` characters per call, and the continuation hint names the next line to read. Images, PDFs, and videos up to `max_media_bytes` (5 MB by default) are returned as files (see [Security model](#security-model)); other binary files are described. A file over 64 MiB is described by its size, not read. A line longer than `max_line_chars` is cut ([Long lines and match counts](#long-lines-and-match-counts)). |
| `write_file` | Create or overwrite a file. Optional `expected_hash` rejects stale writes (optimistic concurrency). |
| `edit_file` | Exact-string replacement: one `old_text`/`new_text` pair, or a `replacements` batch applied in order. Each `old_text` must match exactly once; a batch is checked in memory and written only if every replacement matches. Optional `expected_hash`. |
| `list_directory` | List a directory's entries with type indicators and sizes. |
| `search_files` | Regex search over file contents, optionally narrowed by an `include_glob`; skips files over 10 MiB or unreadable files and reports skipped paths. Starts with a count of matching lines and files. |
| `find_files` | Glob search over file names (e.g. `*.py`, `**/*.json`). The pattern is relative to `path`; absolute patterns are rejected. |
| `create_directory` | Create a directory and any missing parents. |
| `file_info` | Metadata for a file or directory: size, type, whether a file is binary, a text file's line count and hash, and symlink target, where the workspace provides them. A file over 64 MiB reports its size only. |
| `list_files` | Opt-in, ripgrep-backed: files under a directory, recursively, sorted by path, with an optional `glob`. |
| `grep` | Opt-in, ripgrep-backed: content search with `glob`, `file_type`, `ignore_case`, `literal`, and `context` (0 to 20) options; a `path` may name a file or a directory. Starts with a count of matching lines and files. |
| `delete_file` | Opt-in: delete a file. Optional `expected_hash`. |
| `move_file` | Opt-in: move or rename a file from `source` to `destination`, replacing a file there. Optional `expected_hash` for the source. |
| `copy_file` | Opt-in: copy a file from `source` to `destination`, replacing a file there. |

An explicitly unavailable run workspace fails at run start with its configured reason, rather than advice to attach a local workspace.

Missing paths (including directories passed to `read_file`) return `Path not found: <path>` as a tool result, so repeated lookups do not exhaust the model's tool retry budget. Invalid arguments still request a retry.

For remote workspaces, use the file tools (`grep`, `find_files`, `read_file`) rather than `cat` through a shell. Install `rg` and `git` in the sandbox image for fast searches; installing `rg` on the agent host does not install it in a remote workspace. For large or generated trees, use Shell with `rg -n 'pattern' path` and cap its output.

Without `rg`, command-capable POSIX workspaces use one in-sandbox git/grep/find command for `grep`, `list_files`, and `search_files` (after an initial `rg` probe).

Filesystem-only and read-only workspaces use slower, bounded file walks in Python. They match the regex with a linear-time engine (pydantic-core's Rust regex), so no pattern, such as `(a+)+$` or `a*a*a*a*b`, can stall the run. That engine doesn't support some of Python's syntax, such as lookarounds (`(?=`, `(?<!`), backreferences (`\1`), `\Z`, atomic groups and possessive quantifiers, and limits how large a compiled pattern can be, so such a pattern is refused there with a message asking the model to rewrite it.

The POSIX fallback honors nested `.gitignore` in repositories and search-root `.ignore` with git available; nested `.ignore` rules are not applied by the POSIX fallback, and rg-specific regex features require `rg`. Without git, the POSIX fallback cannot apply ignore files. With git, it also searches files git tracks even though `.gitignore` lists them, which `rg` skips. The first search that falls back in a workspace logs one debug message saying so.

An explicitly named file is searched even when ignored. Searches report output and result caps rather than presenting partial results as complete. A file a search cannot read (with `rg`, a directory too) is skipped, and a note at the end of the result names it and the reason.

Recursive file walks visit each real directory once, so aliases to a directory do not duplicate its contents.

### Tool selection and the ripgrep tools

`tools` names the tools to register, from `FILE_SYSTEM_TOOL_NAMES` and `FILE_MANAGEMENT_TOOL_NAMES`. The default,
`DEFAULT_TOOL_NAMES` (`FILE_SYSTEM_DEFAULT_TOOL_NAMES` at the root), is the eight tools that need only the workspace's
filesystem. `list_files` and `grep` run the `rg` executable inside the
workspace when it is on its `PATH`, so they are opt-in by name. The
`coder` extra installs `rg` for a local workspace. Without `rg`, both use an in-workspace POSIX command. The fallback lacks ripgrep `file_type` support and some ignore-file rules. On a read-only or filesystem-only workspace, both walk the files instead, without ignore files or `file_type`.

```python
from pydantic_ai_harness import FileSystem

FileSystem(tools=['read_file', 'edit_file', 'list_files', 'grep'])
```

Both respect ripgrep's defaults: `.gitignore` inside a git repository and
`.ignore` files anywhere. As in ripgrep, an explicit `glob` takes precedence
over those ignore files. Hidden files can be selected by an explicit dotfile glob, and hidden directories by naming them as the search path. `list_directory` and walker-backed `find_files`/`search_files` report hidden entries they saw but omitted; pruned hidden directories count as one entry, not their unseen contents. Command-backed searches do not count hidden omissions. Output is sorted by path, so a capped
result is a deterministic prefix rather than a random subset. `grep` reports
matches as `path:line:text` and context lines as `path-line-text`, paths relative
to the working directory; a pattern uses ripgrep's regex syntax unless `literal` is set. A
pattern ripgrep rejects comes back to the model as a retry, so it can correct
the call. Every path
ripgrep prints goes through the same containment and pattern checks as the other
walkers before it is shown. Ripgrep output over 8 MiB is cut, and the search
is reported as truncated. `read_only=True` keeps only the tools in
`READ_ONLY_TOOL_NAMES` from whatever `tools` selects.

### Deleting, moving and copying files

`delete_file`, `move_file` and `copy_file` (`FILE_MANAGEMENT_TOOL_NAMES`) are opt-in by name, so an agent without
`Shell` can clean up, rename and duplicate files. `FILE_SYSTEM_TOOL_NAMES` leaves them out, so selecting it never
adds a tool that deletes:

```python
from pydantic_ai_harness.file_system import DEFAULT_TOOL_NAMES, FILE_MANAGEMENT_TOOL_NAMES, FileSystem

FileSystem(tools=[*DEFAULT_TOOL_NAMES, *FILE_MANAGEMENT_TOOL_NAMES])
```

They go through the same path checks as `write_file`. A source that is read-only or denied can't be deleted or
moved, and the destination of a move or copy is checked as a write. A copy only reads its source, so a
read-only file can be copied somewhere writable, but not a denied one. They work on files, not directories, so a
file in a directory can't be moved past the patterns with the directory. A file at the destination is replaced
unconditionally: a move's `expected_hash` guards its source, not the file it replaces, and `copy_file` takes no
hash. A move or copy onto its own source is refused. So is a source that is
itself a symlink: the workspace would move or copy the link, which can lead somewhere else from its new
place. A move or copy that a listener approves is refused as a conflict if its source or destination
changed while the listener decided. They call the workspace's
[`remove`][pydantic_ai.workspaces.Workspace.remove], [`move`][pydantic_ai.workspaces.Workspace.move] and
[`copy`][pydantic_ai.workspaces.Workspace.copy], so on a local workspace a move is an atomic rename within one
filesystem and a copy replaces the destination at once.

### Creating missing parent directories

By default `write_file` refuses a file whose parent directory doesn't exist, and the model has to call
`create_directory` first. `create_parents=True` creates the missing directories instead, for `write_file` and
for the destination of `move_file` and `copy_file`. Every missing directory passes the same path checks as
`create_directory`, all of them before any is created, and each is announced to listeners as a
`create_directory` change before the file's own change, so a listener can still refuse it. Each directory is
created as soon as its own change is approved, before the file's change is announced, so a listener that approves
the directory and then refuses the file leaves an empty directory behind. `Permissions` asks about the file and the
directories it creates as one request, so it doesn't.
The parents are created by the file tool's own call, so a guardrail or approval wrapper on the `create_directory`
tool doesn't apply to them; `Permissions`' `create_directory` rules do. Leave `create_parents` off if only
`create_directory` may create directories.

### Long lines and match counts

A line longer than `max_line_chars` (2,000 characters by default) is cut, with an inline note giving
its full length. `read_file` keeps the start of the line, and the note names the search the toolset
offers for the rest:

```text
    12  <the first 2,000 characters>… [line 12 is 16,384 chars; first 2,000 shown; search_files with a pattern shows the text around each match]
```

`search_files` and `grep` keep a window of `max_line_chars` characters centred on the start of the
line's first match, with `…` on each side that was cut, so a match deep inside a minified file is
shown; a `grep` context line keeps its start. `rg` reports where the match is. Without it, or on a line
that isn't valid UTF-8, the match is looked for again in the line's first 16,384 characters, or eight times `max_line_chars` if that is
more; a match past that, or a window around it that doesn't match on its own, keeps the line's start
instead. `rg` itself brings back at most the first 128 KiB of a line, and a note
says when a match lies past that. Lines at or under the cap come back unchanged, and
`max_line_chars=None` shows every line whole.

`search_files` and `grep` results start with a count of the matching lines, not counting context
lines, and of the files they are in:

```text
[3 matching lines in 2 files]
src/app.py:1:import os
src/app.py:5:    return os.name
tests/test_app.py:2:import os
```

When a search stops early, at `max_search_results` lines or because its output or walk was cut, the
counts are lower bounds, as in `[at least 1000 matching lines in at least 41 files, showing the first
1000 lines]`. A search that finds nothing still returns `No matches found.`.

These options bound each line and the number of lines. A whole tool result that is still too large
is left to [`ToolOutputLimits`](tool-output-limits.md), which can spill it to the run's workspace and give the model a preview and the
path to read or search the rest.

### Content hashes

`content_hashes=False` drops the hash from `read_file` headers and from
`write_file`/`edit_file` results, and removes the `expected_hash` parameter from
those two tools and from `delete_file` and `move_file`. The hashes give a model optimistic concurrency control over a
workspace that something else may also be editing; for a single-writer coding
agent they only add tokens to every read and write. Events still carry
`content_hash` either way.

### Working directory and root

Relative paths resolve from the workspace's working directory. Set `root_dir`
higher, such as a parent holding sibling projects, to let the model reach
beyond the project directory without spelling out absolute paths. `root_dir`
must contain the working directory. To work in a subdirectory, set it on the
workspace instead (`LocalWorkspace('./repo')`).

The instructions name the working directory through [`AnnounceWorkingDirectory`](announce-working-directory.md), which states it once however
many capabilities bring it, and starts a sandbox that isn't running to ask for it.

[`PrefixTools`](../capabilities/prefix-tools.md) renames the tools so the model can tell two
`FileSystem`s apart (`FileSystem().prefix_tools('wiki')` offers `wiki_read_file`), but it
doesn't scope them to a folder. Every `FileSystem` in a run works in the run's one
workspace, under a `root_dir` that contains its working directory, so two prefixed
`FileSystem`s reach the same files.

`list_directory`, `find_files`, `search_files`, `list_files`, and `grep` return
paths relative to the working directory, even when searching a subdirectory.
These paths can be passed directly to read/write tools. Files outside the
working directory but inside `root_dir` use `..` components. Containment,
access patterns, and event paths retain their `root_dir` basis, as does
`search_files`'s `include_glob` filter.

`include_glob` is matched with `fnmatch`, where `*` also spans `/`, so `src/*.py` covers subdirectories of `src` too. With `rg`, a glob without a `/` matches file names at any depth, and a glob using syntax only `rg` has (`**`, `{a,b}`, `!`, a leading `/`) is passed to `rg --glob`.

### Tool kinds

Each tool declares a [tool kind](../tools-advanced.md#typed-tool-parts) in the `file_system`
namespace, named after the tool: `read_file` has the kind
`file_system.read_file`, exported as `READ_FILE_KIND`, and likewise
`WRITE_FILE_KIND`, `EDIT_FILE_KIND`, `LIST_DIRECTORY_KIND`, `SEARCH_FILES_KIND`,
`FIND_FILES_KIND`, `CREATE_DIRECTORY_KIND`, `FILE_INFO_KIND`, `LIST_FILES_KIND`,
`GREP_KIND`, `DELETE_FILE_KIND`, `MOVE_FILE_KIND` and `COPY_FILE_KIND`. The kind is part of the tool's definition rather than its name,
so another capability or a history processor can recognize these tools by kind
instead of comparing tool names. The ACP editor's `write_file` carries `WRITE_FILE_KIND` too. Each kind declares the shape of its tool's
arguments (`ReadFileArgs`, `WriteFileArgs`, and so on), and a call whose
arguments fit it is promoted to a typed part (`ReadFileCallPart`,
`WriteFileCallPart`, and so on) in a run's messages and in a loaded history,
with the validated arguments as `typed_args`:

```python
from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness.file_system import ReadFileCallPart


def paths_read(messages: list[ModelMessage]) -> list[str]:
    return [
        args['path']
        for message in messages
        for part in message.parts
        if isinstance(part, ReadFileCallPart) and (args := part.typed_args) is not None
    ]
```

`read_file` also has a typed return part, `ReadFileReturnPart`, for a return
whose outcome is `'success'`, which includes a `Path not found: <path>` result and the
description `read_file` returns for a file over 64 MiB, so neither means the file's content was read.
Its `content` is the text with its header, or `[header, BinaryContent]` for a
file `read_file` returns as itself. The kind declares no content shape, since `ToolKind` takes a class
and not a union, so `typed_content` is untyped. The other tools return text
written for the model rather than a format to parse, so their returns stay plain
`ToolReturnPart`s that carry the kind as `tool_kind`; the [events](#events)
carry their outcomes as structured data.

### Capabilities that step aside for `read_file`

Some capabilities have a reader of their own for files they keep in the workspace. When those files
are in the run's workspace, the reader is marked with
[`unless_tool_kind`][pydantic_ai.tools.ToolDefinition.unless_tool_kind] set to `READ_FILE_KIND`,
so it is left out of every run step that has `read_file`. The instructions name no reader, so
they stay the same either way; the spill marker and `Memory`'s per-call notices name `read_file` as it
is called in the run:

- `ToolOutputLimits`' `read_tool_result` and `grep_tool_result`, with the default
  `WorkspaceOverflowStore()`. Reads of its spill files through `read_file` are not reduced again.
- `Memory`'s `read_memory`, with a `FileMemoryStore` that has no `workspace=` of its own and a relative
  `directory` inside the working directory.
- `RepoContext`'s inventory tool, when its asset roots are inside the working directory.

The dedicated reader steps aside for a renamed `FileSystem` too, such as one under `PrefixTools`.

The capability decides from its own configuration, not from `FileSystem`'s access rules. With
`denied_patterns` that cover those files (`.pydantic-ai-harness/` for spills, the memory directory,
the asset roots), or `allowed_patterns` that leave them out, the dedicated reader is still left out
and `read_file` refuses the files. To keep the dedicated reader, give `ToolOutputLimits` or `Memory` a store with a workspace of its
own, and for `RepoContext` keep the asset roots readable or use an asset root outside the working
directory.

## Telemetry

`FileSystem` emits no spans of its own. Each operation is a tool call, and core's tool span records it and its result. The typed events below carry what a trace would not, such as the diff of a change, and `FileChangeRequestedEvent` lets a listener veto a change before it is applied. Reads, searches, and writes run through the run's workspace, so they are not traced separately.

### Events

`FileSystem` emits typed capability events in the `file_system` namespace so a
host can show what the agent did to the workspace, or veto a change before it
lands, without parsing tool arguments:

| Event | Dispatch | Operation | Payload |
|---|---|---|---|
| `FileChangeRequestedEvent` | immediate | `write_file`, `edit_file`, `create_directory`, `delete_file`, `move_file`, `copy_file` | `path`, `root_dir`, `operation`, `diff`, `truncated`, `source` (for a move or copy, the file it comes from; `path` is the file written); `cancel(reason)` |
| `FileReadEvent` | stream | `read_file` | `path`, `root_dir`, `content_hash` |
| `DirectoryListedEvent` | stream | `list_directory` | `path`, `root_dir`, `entry_count` |
| `FileWrittenEvent` | stream | `write_file` | `path`, `root_dir`, `content_hash` |
| `FileEditedEvent` | stream | `edit_file` | a `FileWrittenEvent` plus `diff`, `truncated` |
| `DirectoryCreatedEvent` | stream | `create_directory`, and a file tool with `create_parents` | `path`, `root_dir` |
| `FileDeletedEvent` | stream | `delete_file` | `path`, `root_dir` |
| `FileMovedEvent` | stream | `move_file` | `path` (the new path), `root_dir`, `source`, `content_hash` (`None` when the file wasn't read to announce the move) |
| `FileCopiedEvent` | stream | `copy_file` | `path` (the copy), `root_dir`, `source`, `content_hash` (`None` when the file wasn't read to announce the copy) |
| `FilesSearchedEvent` | stream | `search_files`, `find_files`, `list_files`, `grep` | `path`, `root_dir`, `pattern`, `search_kind` (`grep` or `find`), `match_count`, `truncated` |

`FileChangeRequestedEvent` is a decision; the other events are notifications.

- **When it fires**: after the path has passed the access checks and, for
  `write_file` and `edit_file`, after the conflict check. A denied path, a
  missing parent for `write_file`, a parent that is not a directory, a stale
  `expected_hash` for a file that exists, or a directory that collides with a
  file emits no request, so a listener cannot approve what the policy or the
  filesystem refuses. A `create_directory` on a directory that already exists
  changes nothing and emits nothing. With `create_parents`, each missing parent
  is announced as a `create_directory` change before the file's own change.
  A `move_file` or `copy_file` is announced as the write it makes: `path` is the
  destination and `source` the file it comes from (which a move also
  removes), so a path-based listener checks both. The diff runs from what the
  destination holds to the source's content, or is the headers alone for a
  source a move can't read, which is moved without a content check. Both paths are resolved, through their symlinks,
  and checked again after the parents' announcements, before the source is
  read for the diff, and once the listener returns, before the move or copy.
- **Re-check after the listener**: a listener may take a while (a human
  approving the diff, say), so once the request returns the path is resolved
  and checked again, and a write or edit re-reads the file just before writing
  and checks that it still holds what the listener was shown: a file changed in
  the meantime fails after it was announced instead of being overwritten, and an
  edit does not recreate a file deleted in the meantime. This holds the window
  between the check and the write (see [Security model](#security-model)) to
  what it is without a listener for readable targets. For a target the
  workspace cannot read, an approved write has no content guard; passing
  `expected_hash` instead refuses the write before announcement.
- **Cancel or raise**: a listener that calls `cancel(reason)` stops the change
  before it touches the disk, and the model gets the reason as the tool result.
  A listener that raises instead aborts the run, as any raising event listener
  does, and the change is not applied.
- **Diff**: `diff` is the unified diff from the current content to the proposed
  content. A new file diffs from empty, a file the workspace cannot read is
  announced with the file headers alone and `truncated` set, and a
  `create_directory` has no diff.

`FileEditedEvent` subclasses `FileWrittenEvent`, so a listener for writes
receives edits too and can read the `diff` when it has one. A serialized edit
has the kind `file_system.file_edited`. Long diffs are cut, with a `truncated`
flag, so one large write can't flood a persisted or forwarded event stream; a
very large change is not diffed at all, and its `diff` holds only the two file
headers. A final line without a newline is marked the way `git diff` marks it,
so a change to the final newline alone is visible. A `FilesSearchedEvent` counts
the matches the model received; `truncated` says the search stopped at
`max_search_results` or `max_find_results`. `search` is the deprecated name of
`search_kind`: it still reads, with a warning, and a payload saved under it
still loads.

`path` is the normalized location relative to `root_dir`, never an absolute
path, so it is safe to echo to the model or a UI. `root_dir` is the emitting
filesystem's root as an absolute POSIX path inside the run's workspace, so a
subscriber rooted elsewhere can locate the file as
`posixpath.join(root_dir, path)` in that workspace instead of assuming it
shares the emitter's root.

Every event path has passed the containment check and the denied patterns. A
`DirectoryListedEvent` or `FilesSearchedEvent` names the walk root, which is
not gated by `allowed_patterns` (see [Security model](#security-model)); only
its entries are. A denied or failed operation emits no event, including a
`read_file` whose `offset` is past the end of the file.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import FileSystem
from pydantic_ai_harness.file_system import FileChangeRequestedEvent

agent = Agent('{{ anthropic:large }}', capabilities=[LocalWorkspace('.'), FileSystem()])

@agent.on_event(FileChangeRequestedEvent)
async def hold_migrations(ctx, event):
    if event.path.startswith('migrations/'):
        event.cancel('migrations need a human')
```

Other capabilities subscribe with `@on_event` on a method, the way
`RepoContext` follows `FileReadEvent`, `DirectoryListedEvent` and
`FileWrittenEvent`. A host with its own file tools can emit the same event types
by importing them from `pydantic_ai_harness.file_system`, which lets subscribers
react without depending on tool names or raw model arguments.

Tool errors the model can correct are returned as
[`ModelRetry`](../agent.md#reflection-and-self-correction), so the agent gets
the error message back and can adjust rather than aborting the run. These
include a missing file, a denied path, a stale edit, a directory that collides
with an existing file, an invalid glob pattern, a path name rejected by Windows
or that the filesystem cannot encode, an over-long path name, a symlink loop,
and a FIFO or other special file. Failures the model can do nothing about, such
as a full disk or a workspace that is gone, still abort.

Each tool's retries count until that tool next succeeds, so misses add up across
calls to other tools. Raise `max_retries` for long runs, or use [Coder](coder.md), which
reports a tool's last error to the model once its retries run out.

When an OS error supplies a filename, `FileSystem` reports it relative to
`root_dir`; paths outside `root_dir` become `<outside-workspace>`. `file_info`
applies the same rule to absolute symlink targets.

## Security model

- **Containment.** Every tool call resolves its path, symlinks included, and
  rejects one that leads outside `root_dir`, whether through `..`, an absolute
  path, or a symlink. Listings may name a link that leads outside, but reading or
  writing it is rejected, and the directory walkers don't descend into it.
  Patterns match the path relative to `root_dir`; `read_only_patterns` and
  `denied_patterns` also match a symlink's target, so a link to `.env` is
  read-only like `.env` itself. Denied and read-only patterns ignore case, so
  `.GIT/config` cannot get past `**/.git` on a case-insensitive filesystem.
  `root_dir='/'` turns containment off; the
  patterns still apply, and with no patterns set as well the boundary check is
  off entirely.
- **Symlinks need the workspace's `realpath`.** Local and command-running
  workspaces resolve symlinks for these checks. A filesystem-only backend without
  `SupportsRealpath` gives only the path text: `..` and absolute paths outside
  `root_dir` are still rejected, but a symlink leading outside is not detected,
  and a link to `.env` does not match the patterns. That is exact for storage
  without symlinks, such as an object store.
- **A guardrail, not isolation.** Containment and allow, deny, and read-only
  patterns are functional guardrails. `LocalWorkspace` does not establish a
  security isolation boundary, even with command execution disabled. Bypasses
  within the workspace process's existing OS authority are correctness bugs.
  The checks run before each operation, so a symlink swapped between the check
  and the use is not caught, and `Shell` commands ignore `root_dir` entirely.
  For isolation, use a sandbox workspace and configure its boundary to protect
  the required resources. Files inside that boundary are not automatically
  confidential from the agent.
- **Bounded walks.** `search_files` and `find_files` stop after 10,000
  directories or 100,000 entries and end their result with a
  `[... walk cut short ...]` line.
- **Binary files.** `read_file` does not decode binary bytes into the model
  context. It recognizes an image (PNG, JPEG, GIF, WebP), PDF, or video (MP4,
  QuickTime, WebM, FLV, MPEG, WMV, 3GP) by its leading bytes rather than its
  extension. With `max_image_side` set (`Coder` sets 1024), a larger image is
  first downscaled to fit, which needs Pillow (the `coder` extra installs it);
  the hash is still that of the file. A file of those kinds up to
  `max_media_bytes` (5 MB by default, the strictest mainstream per-image limit)
  is then returned as `BinaryContent`, and one still over it is described
  instead; raise it for a model that takes larger files, such as long videos. If
  the model can't take that kind of file, it gets a note naming the file
  instead, or a description from
  [`FileUnderstanding`](../capabilities/file-understanding.md) when that is on
  the agent. Office documents, audio, and Matroska video are described rather
  than sent, since some models reject those formats. Other binary files are
  described by size, media type, and their first 64 bytes in hex.
- **Optimistic concurrency.** `write_file`/`edit_file` accept an
  `expected_hash` so an agent operating on a stale read is told to re-read
  rather than overwriting newer content.
- **Ordered changes.** `write_file`, `edit_file` and `create_directory` are
  [sequential tools](../tools-advanced.md#parallel-tool-calls-concurrency): when a
  model sends several tool calls in one response, each change runs after the calls
  before it, so a write into a directory created earlier in the response finds it.
  The read tools still run in parallel.
- **Text encodings.** Text is read as UTF-8, and a byte that isn't valid UTF-8
  is shown as U+FFFD. `edit_file` writes such bytes back unchanged when an edit
  matches only the text around them; `write_file` replaces the whole file with
  the UTF-8 content it is given.
- **Write targets.** `write_file` won't overwrite a directory. A FIFO, socket,
  or device is refused as not a regular file.
- **Bounded reads.** `read_file` and `file_info` read a file whole, for its line
  count and hash, so a file over 64 MiB is described by its size instead. A workspace that
  doesn't report sizes still reads such a file before describing it.

### Custom storage

To keep files somewhere else, write a `WorkspaceBackend` that implements
`SupportsFilesystem` (and `SupportsCommands`, for ripgrep searches and
`file_info` symlink targets) and attach it to the run. Containment, patterns,
events, and hashes apply unchanged.

To call a tool method yourself, outside a run, pass the workspace:

```python
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.file_system import FileSystem, FileSystemToolset


async def main() -> None:
    toolset = FileSystem().get_toolset()
    assert isinstance(toolset, FileSystemToolset)
    print(await toolset.read_file('README.md', workspace=LocalWorkspaceBackend('.')))
```

## Pattern filtering

Three independent glob lists control access. Patterns are matched with
`fnmatch`, whose `*` spans `/`, so `*.py` matches `src/main.py` and you rarely
need `**`.

| Field | Effect |
|---|---|
| `allowed_patterns` | If non-empty, only matching paths are accessible (allowlist). |
| `denied_patterns` | Matching paths are rejected (denylist), even when `allowed_patterns` matches them. Matching ignores case. |
| `read_only_patterns` | Matching paths are read-only: reads succeed, writes are rejected. Matching ignores case. |

A directory pattern also applies to descendants: `denied_patterns=['private']` denies `private/notes.txt` as well as `private`. Read-only directory patterns similarly protect writes below them.

`read_only_patterns` defaults to `**/.git`, `**/.env`, `**/.env.*`, `*.pem`, `*.key`,
`**/secrets*`, and `**/.pydantic-ai-harness/**`, which match at any depth. For example,
`apps/api/.env` and `sub/.git/config` are protected along with root-level files, and so is a
`.git` file, which a git worktree or submodule has in place of the directory. Protected paths stay
readable; add a path to `denied_patterns` to make it unreadable. Harness capabilities keep their own files,
such as spilled tool output and background job status, under `.pydantic-ai-harness/`. Pass an empty list to
make every path writable.
`protected_patterns` is its deprecated name and still works, with a warning.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import FileSystem

agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[
        LocalWorkspace('.'),
        FileSystem(
            allowed_patterns=['*.py', '*.toml'],
            denied_patterns=['**/node_modules/*'],
        ),
    ],
)
```

### Direct access vs. walkers

The three rules apply at two different granularities:

- **Direct access** (`read_file`, `write_file`, `edit_file`, `file_info`,
  `create_directory`) gates the operation's target path. You must name a path
  that the patterns permit.
- **Walkers** (`list_directory`, `search_files`, `find_files`, `list_files`,
  `grep`) gate their root by denied patterns, but **not** by `allowed_patterns`:
  a directory root like `.` never matches a file pattern such as `src/*.py`, so
  requiring it to would make every listing fail. Instead, the root is walked and
  each **entry** is filtered with read-level access against `allowed_patterns`
  and `denied_patterns`. A directory listing never shows a path the agent
  couldn't otherwise read.

So with `allowed_patterns=['*.py']`, `list_directory('.')` succeeds and shows
only the `.py` entries; `read_file('notes.md')` is rejected.

Matching `read_only_patterns` alone does not hide an entry. Read-only paths
that pass the allowed, denied, and dotfile filters remain visible to the
walkers and directly readable via `read_file`/`file_info`; write operations
reject them.

!!! note
    Walkers (`list_directory`, `search_files`, `find_files`, `list_files`, and `grep`) skip
    dotfiles and dot-directories unless the glob names one (`.github/*`) or the search path is one.

## Configuration

```python {names="defined"}
from pydantic_ai_harness import FILE_SYSTEM_DEFAULT_TOOL_NAMES, FileSystem

FileSystem(
    root_dir=None,                 # str | Path: containment boundary (None = the working directory; '/' = no checks)
    allowed_patterns=[],           # allowlist globs (empty = allow all)
    denied_patterns=[],            # denylist globs
    read_only_patterns=[...],      # read-only globs (defaults to secrets/.git)
    max_read_lines=2000,           # most lines one read_file returns, and its default limit
    max_read_chars=50_000,         # cap on a whole read_file result, ending on a complete line
    max_line_chars=2000,           # longest line read_file, search_files and grep show whole (None = no cap)
    max_image_side=None,           # downscale images read_file returns to this longest side (needs Pillow; Coder sets 1024)
    max_media_bytes=5_000_000,     # largest image, PDF or video read_file returns as the file itself
    max_list_results=1000,         # cap for list_directory
    max_search_results=1000,       # cap for search_files and grep
    max_find_results=1000,         # cap for find_files and list_files
    read_only=False,               # keep only READ_ONLY_TOOL_NAMES
    content_hashes=True,           # report hashes and accept expected_hash
    tools=FILE_SYSTEM_DEFAULT_TOOL_NAMES,  # which tools to register (add 'list_files', 'grep', 'delete_file', ...)
    create_parents=False,          # whether write_file, move_file and copy_file create missing parent directories
    max_retries=None,              # consecutive retries per tool before the run fails (None = the agent's budget)
)
```

The integer limits must be positive; they are validated at construction and
raise `ValueError` otherwise. A walker that hits its cap ends its output with a
`[... truncated at N ...]` marker, and only when a further entry was actually
dropped.

## Agent spec (YAML/JSON)

`FileSystem` works with Pydantic AI's
[agent spec](../agent-spec.md):

```yaml
model: {{ anthropic:large }}
capabilities:
  - FileSystem:
      allowed_patterns: ['*.py', '*.toml']
```

```python
from pydantic_ai import Agent
from pydantic_ai_harness import FileSystem

agent = Agent.from_file('agent.yaml', custom_capability_types=[FileSystem])
```

Pass `custom_capability_types` so the spec loader knows how to instantiate
`FileSystem`, and attach a workspace to the run (`workspace=` on the run method,
or a workspace capability in Python).

## Durable execution

`FileSystem` works under Temporal, DBOS, Prefect, [Azure Durable Task](azure-durable-task.md), and [Render Workflows](render-workflows.md); the [workspace guide](../workspace.md#durable-execution) shows what works on each engine. On Temporal only file-change requests and write events reach listeners live; see [live events on Temporal](../durable_execution/temporal.md#harness-workspace-capabilities).

On Azure Durable Task and Render, `write_file`, `edit_file` and `create_directory` run in the orchestrator or parent task, so file-change requests and write events reach listeners live. On Azure, events from the other tools are dropped, and listeners run in orchestrator code: they re-run on every replay, so keep them deterministic and idempotent, and they can't do I/O, so interactive approval of file changes through a UI or external service isn't supported on Azure yet. On Render, listeners run in the parent task, and events from the other tools are carried back to the run.

## Further reading

- [Pydantic AI capabilities](../capabilities/overview.md)
- [Toolsets](../toolsets.md)
- [the capabilities overview](index.md)

## API reference

::: pydantic_ai_harness.FileSystem

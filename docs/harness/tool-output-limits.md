---
title: Tool Output Limits
description: "Keep large tool outputs from filling a Pydantic AI agent's context window: truncate them, spill them to a file the model can page through, or summarize them."
---

# Tool Output Limits

Keep large tool outputs from filling the context window. Tool returns stay in history, so an
oversized one is re-sent on every later model request, paying its token cost for the rest of the
run. `ToolOutputLimits` reduces a return once, when the tool produces it, and the reduced form is
what stays in history.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/tool_output_limits/)

```mermaid
flowchart TB
    accTitle: Tool Output Limits: reduce large tool results once, when they arrive
    accDescr: The model calls your tool, and in after_tool_execute the result goes to ToolOutputLimits, whose default band is Spill at 10,000 characters. It writes the full payload to the WorkspaceOverflowStore under .pydantic-ai-harness/tool-output/ and gives the model a marker, a handle and a preview. The model passes the handle to read_tool_result or grep_tool_result, which read the store and return a slice or the matching lines.
    model(["model"])
    tool["your tool"]
    limits["ToolOutputLimits()<br/>default band: Spill at<br/>10,000 characters"]:::capability
    store[("WorkspaceOverflowStore<br/>.pydantic-ai-harness/<br/>tool-output/")]:::external
    reader["read_tool_result<br/>grep_tool_result"]:::capability
    model -->|"tool call"| tool
    tool -->|"after_tool_execute"| limits
    limits -->|"full payload"| store
    limits -->|"marker, handle, preview"| model
    model <-->|"handle, a slice"| reader
    reader <-->|"reads"| store
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
```

## The three modes

| Mode | Cost | Lossy? | What the model gets |
|---|---|---|---|
| `Truncate` | zero-LLM | yes | A head / tail / head+tail clamp of the text |
| `Spill` | zero-LLM | no | A handle + preview + shape sketch; full payload read back on demand |
| `Summarize` | one LLM call | yes | A size-gated summary (inherits the run's model by default) |

`Spill` is lossless: the full payload is stored, and the model reads slices of it with
`read_tool_result(handle, offset, limit, from_end, pattern, unit)` and searches it with
`grep_tool_result` ([Querying a spill](#querying-a-spill)). Their `pattern` is a literal
substring, not a regex, and their limits are clamped, so a model-supplied value cannot hang the host.

Every reduction says what it left out and how to get it back. A spill's marker names its handle
and the tool to read it with. `Truncate` and `Summarize` keep no copy, so their markers tell the
model to rerun the original tool: a `[truncated: ...]` marker ends with
`; rerun the original tool for the full output`, and a summary opens with
`[summary of N chars of output; rerun the original tool for the full output]`. A capped query says
where to continue ([Querying a spill](#querying-a-spill)).

## Usage

Construct an `Agent` with `ToolOutputLimits()` in its `capabilities`. With no arguments it
uses the default band: spill returns of 10,000 characters or more, with a bounded truncation
fallback if the store cannot accept the write. Spills go to the run's
[workspace](../workspace.md), so attach one ([Spill store](#spill-store) has other options):

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import ToolOutputLimits

agent = Agent('{{ anthropic:large }}', capabilities=[LocalWorkspace('.'), ToolOutputLimits()])
```

The capability registers `read_tool_result` and `grep_tool_result` for reading spills back. With
`FileSystem` on the agent, its tools take their place for spills in the run's workspace
([Reading spills with `FileSystem`](#reading-spills-with-filesystem)).

These returns are never reduced:

- `read_tool_result` and `grep_tool_result`, recognized by kind (`READ_TOOL_RESULT_KIND`,
  `GREP_TOOL_RESULT_KIND`), not name, so a prefixed reader is exempt too.
- `read_file` reads of a spill, a path under `.pydantic-ai-harness/tool-output/`. `read_file`
  bounds its own output.
- [`WorkLog`](work-log.md)'s `search_work_log` and `read_work_log`: each returns a bounded page of
  a stored result, so reducing one would store the page a second time.
- Core's `load_capability` and `search_tools`: core reads them back from history to know which
  [on-demand capabilities](../capabilities/on-demand.md) are loaded and which tools are revealed.

A tool called through [`ToolBridge`](tool-bridge.md) or a [gate tool](../toolsets.md#definition-authority)
is reduced once, by the bands for that tool. The dispatcher's own bands apply only when `tools`
leaves that tool out, or no bands are set for it.

## Bands: combine the modes

Configure an ordered list of size `bands`. Each band is a `(over, action)` pair: when a
return's measured size reaches `over`, its action runs. The band with the largest threshold
that fits wins; anything below the smallest threshold passes through.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import ToolOutputLimits
from pydantic_ai_harness.tool_output_limits import Band, Spill, Summarize, Truncate

agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[
        LocalWorkspace('.'),
        ToolOutputLimits(
            bands=[
                Band(over=100_000, action=Spill()),      # huge: keep losslessly, read back on demand
                Band(over=20_000, action=Summarize()),    # large: compress with the run's model
                Band(over=5_000, action=Truncate()),      # medium: cheap clamp
            ],
            # below 5,000: passthrough
        )
    ],
)
```

The default band, when you pass no `bands`, is `Spill(then=Truncate())` at a 10,000-character
threshold: lossless when a store accepts the write, otherwise truncated to `max_chars`. Neither
calls a model.

`Passthrough()` is an explicit no-op action for `bands` or `per_tool` lists, leaving matching
returns untouched.

When an agent gets two `ToolOutputLimits` with the same `id`, their `bands` merge into one list
that is still matched largest threshold first. At a threshold both state, the later band wins.

### Fallbacks with `then`

Every action takes an optional `then`, applied when the action cannot run: a `Spill` whose
store errors (for example, the workspace is read-only), a `Truncate` / `Summarize` on a binary
payload, a `Summarize` whose model call raises. `then` chains, so
`Summarize(then=Spill(then=Truncate()))` degrades summarize -> spill -> truncate. Store and
summarizer exceptions that would otherwise fall back silently are logged at `WARNING` on the
`pydantic_ai_harness.tool_output_limits` logger, with the exception type and traceback, before
the fallback runs.

### Per-tool overrides and filtering

`per_tool` replaces the global band list for named tools (file reads to `head`, logs to
`tail`); `tools` (a `ToolSelector`) scopes which tools the capability touches at all.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import ToolOutputLimits
from pydantic_ai_harness.tool_output_limits import Band, Truncate, TruncationStrategy

agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[
        LocalWorkspace('.'),
        ToolOutputLimits(
            per_tool={
                'read_file': [Band(over=8_000, action=Truncate(strategy=TruncationStrategy.head))],
                'run_shell': [Band(over=8_000, action=Truncate(strategy=TruncationStrategy.tail))],
            },
            tools=['read_file', 'run_shell', 'search'],
        )
    ],
)
```

`TruncationStrategy` has three members: `head` (keep the first characters, good for headers and
schemas), `tail` (keep the last characters, good for build and test output where errors land
last), and `head_tail` (keep both ends, elide the middle; the default).

### Prefer complete tail lines

Set `Truncate(keep_tail_lines=N)` to reserve the final N lines before allocating the rest of
the character budget. The default is zero, which leaves existing truncation behavior unchanged.

```python
from pydantic_ai_harness.tool_output_limits import Band, ToolOutputLimits, Truncate, TruncationStrategy

truncate = Truncate(max_chars=4_000, strategy=TruncationStrategy.head, keep_tail_lines=2)
limits = ToolOutputLimits(bands=[], per_tool={'run_command': [Band(over=4_000, action=truncate)]})
```

With `head`, the remaining content budget keeps the beginning of the output. With
`head_tail`, it is split 2:3 between the beginning and the text immediately before the
reserved lines. `tail` continues to keep the end. Markers and all retained characters count
toward `max_chars`.

The cap takes priority. If the requested lines exceed it, truncation falls back to the
usual tail strategy; if they fit but a full marker would displace them, the result is a
bare tail slice within the cap. This does not invoke `then` or guarantee that an oversized
control trailer remains intact.

Lines are separated by LF or CRLF, and their existing endings are retained. A terminating
newline does not add a line, but a blank final line counts. Requesting more lines than exist
selects the whole text, subject to the same cap. Negative `keep_tail_lines` values are rejected.

This applies to the text after serialization and optional ANSI stripping, independently
for `ToolReturn.return_value` and textual `content`. Binary fallbacks are unchanged.

## Layering with Shell

Keep Shell's native `max_output_chars` above the `ToolOutputLimits` thresholds. Use
`tail` truncation for moderate command output and `Spill` for large output:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness.shell import Shell
from pydantic_ai_harness.tool_output_limits import (
    Band,
    Spill,
    ToolOutputLimits,
    Truncate,
    TruncationStrategy,
)

tail = Truncate(max_chars=4_000, strategy=TruncationStrategy.tail)
agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[
        LocalWorkspace('.'),
        Shell(allowed_commands=['git', 'rg', 'pytest'], max_output_chars=100_000),
        ToolOutputLimits(
            bands=[],
            per_tool={
                'run_command': [
                    Band(over=20_000, action=Spill(then=tail)),
                    Band(over=4_000, action=tail),
                ],
            },
        ),
    ],
)
```

Only `run_command` uses these bands; `bands=[]` leaves other tools to their native limits.
A tail slice retains an exit-code trailer when it fits in the retained suffix. It does not
guarantee that an entire line survives a small budget; `head` can remove the trailer.

Shell applies its native cap before `ToolOutputLimits` sees the result. With the spill
threshold below that cap, a natively truncated result is stored instead of being truncated
again, unless the store fails. The spill preview shows both ends and the model can use
`read_tool_result` to inspect the stored text.

Spilling preserves only the result received from Shell. It cannot recover content already
removed by the native cap. A preview can contain both spill and native truncation notices;
a native notice describes the stored result, not the shorter preview. A positive
`Spill.preview_chars` value controls the preview's content budget; its header and omission
marker add to that length.

## Return values, content, and files

A `ToolReturn` carries a `return_value` and an optional `content` that core renders as a
separate, model-visible part which also persists in history. This capability measures and
reduces both with the same bands, and they spill to distinct handles. Non-text `content` that
overflows is left unreduced with a `warnings.warn`.

A return value that holds files (`BinaryContent`, a file URL, or an `UploadedFile`, alone or in a
list), such as the `[header, BinaryContent]` that `read_file` returns for an image or PDF, reaches
the model with its files as they are. A lone data item beside them is measured as itself, and
several as one JSON list. When a band applies, the reduced text replaces that data, ahead of the
files.

### `ToolReturn.metadata` is preserved

Spill keys (`overflow_handle`, `overflow_bytes`, `overflow_content_handle`) live in
`ToolReturn.metadata` alongside whatever the tool put there. A pre-existing mapping is copied
in with stringified keys; a pre-existing non-mapping value (a string, a dataclass, anything
that is not a `Mapping`) is kept under `original_metadata` rather than dropped. A list or tuple,
the shape the AG-UI and Vercel AI adapters read UI events and chunks from, stays a list with the
spill keys appended as one dict item, and a single event or chunk becomes such a list, so those
events still reach the UI. Either way the caller's own metadata survives a spill and is readable
from `metadata` on the resulting `ToolReturnPart` after `Agent.run`.

## Size unit

Thresholds are measured in characters by default. Set `over_tokens=True` to measure in
estimated tokens (the same [text estimate](compaction.md#triggers) as compaction); pass a
`tokenizer` callable for accuracy. `Truncate.max_chars` is always characters, whatever the
threshold unit. The cap includes the truncation marker and applies separately to each reduced
text value. If the budget cannot fit both retained content and a complete marker, truncation
keeps the selected slice without a marker. A non-positive cap returns an empty string. Set
`strip_ansi=True` to strip ANSI escape sequences from text returns before measuring and reducing.

## Querying a spill

`grep_tool_result(handle, pattern, context=2, max_matches=20, offset=0)` finds the lines that
contain a literal substring and returns them in `grep` format with 1-based line numbers: `12:`
marks a match, `11-` a context line, and `--` separates groups. Context windows that overlap or
touch merge into one group. `context` is clamped to 10 lines and `max_matches` to 200; when more
matches remain, the header says how many and the `offset` to continue from. The model can then
page around a match with `read_tool_result`.

`read_tool_result(..., unit='bytes')` slices the raw stored bytes instead of lines, for output
without useful line breaks such as minified JSON. `offset`, `limit` (default 200, clamped to
50,000) and `from_end` then count bytes. The header reports the returned interval and the total
length, such as `bytes 50000-100000 of 240311 (end exclusive)`. A multi-byte UTF-8 character cut
at either edge of the slice, and any byte of a binary spill that is not UTF-8, renders as U+FFFD.
`pattern` filters lines, so combining it with `unit='bytes'` asks the model to retry.

Both tools cap their output at 50,000 characters:

- They stop before the line that would cross the cap, and the header gives the `offset` of the
  next line (a read) or the next match (a search).
- A search drops leading context rather than its first match, so every page makes progress. Its
  header gives the `read_tool_result` call for any context it left out.
- A single line longer than the cap is cut, and the header gives the byte offset its rest starts
  at, to read with `unit='bytes'`.
- A read whose `offset` is past the end of a non-empty result gets a header with the
  `read_tool_result` call for the nearest window.

They emit no spans of their own: core's tool spans cover each call.

## Pageable structured spills

A spilled structured return is stored as compact JSON: one long line. `read_tool_result`
pages by line, so page 1 returns the whole payload and page 2 is empty. The model can slice such a
payload with `unit='bytes'` ([Querying a spill](#querying-a-spill)), or setting `serializer`
stores the value in a layout with real lines instead:

```python
from pydantic_ai_harness.tool_output_limits import ToolOutputLimits, indented_json, json_lines

ToolOutputLimits(serializer=indented_json)  # one field per line
ToolOutputLimits(serializer=json_lines)  # one record per line
```

Use `json_lines` for tools that return lists of records: line N is record N, so page offsets
and `pattern` matches line up with whole records. Anything that is not a list-like sequence
falls back to `indented_json`, including a list wrapped in a dict, so return the list
directly for per-record paging. Use `indented_json` for everything else.

Any `(value) -> str` callable works too, but prefer the presets: they escape the Unicode
line separators (U+0085/U+2028/U+2029) that would otherwise knock read-back offsets off the
line grid. The serialized text is also what gets measured, so an indented layout can cross
a size band that compact JSON would not. Strings and binary returns are never serialized,
returns below the smallest band pass through untouched, and a serializer that raises or
returns non-text warns and falls back to compact JSON rather than losing the tool output.

`bytes` inside a structured return render as the text they decode to. When one of them is not
UTF-8 (a file read in binary mode, raw command output), every `bytes` value in the rendered
JSON is base64-encoded instead, which is how Pydantic AI encodes `bytes` in the tool returns it
sends to the model. `json_lines` makes that switch per record.

## Spill store

The default `WorkspaceOverflowStore` writes each spill as a file in the run's workspace, under
`.pydantic-ai-harness/tool-output/` in the working directory, which is git-ignored. With a
sandbox the files live in the sandbox. The handle is the file's absolute path, so a file tool
such as `FileSystem`'s `read_file` can open it too.
`read_tool_result` only opens handles inside the store's directory.

Both file stores name a spill after its key. ASCII letters, digits, `.`, `_`, `-` and `/` are kept; other characters
are percent-encoded, so `call:1` and `call?1` get separate files. A file or directory name with characters
outside that set that would encode to more than 255 characters is replaced by a digest of it, and the other
directories are kept. If the encoded path of such a key would still be longer than 768 characters, the whole key is
stored under one digest.

When a stored file's full path is longer than the system allows, the output isn't stored and the spill's
[`then` fallback](#fallbacks-with-then) decides what the model gets, such as shortened text from `Truncate`, or the
full output when no fallback can shorten it; a store directory with a shorter path avoids this.

With a `LocalWorkspace`, or a `LocalWorkspaceBackend` passed as `workspace=`,
`.pydantic-ai-harness/` is made owner-only (`0700`) and each spill file the store creates is `0600`, except a file
already at the key, which keeps its mode, and the target of a link planted there, which gets the umask mode.
An existing directory is made owner-only. One that another user owns is refused, and the result is
handled by the spill's fallback. The store also refuses it when reading.

To keep spills in a different workspace than the run's, pass a backend:

```python
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.tool_output_limits import ToolOutputLimits, WorkspaceOverflowStore

spills_elsewhere = ToolOutputLimits(store=WorkspaceOverflowStore(workspace=LocalWorkspaceBackend('/var/spills')))
```

`workspace=` takes a backend, not the `LocalWorkspace` capability. Under a durable engine such
as Temporal it is written in-process, not through the workflow.

Spilled files are kept for the life of the workspace; they are not pruned by this capability.

### Reading spills with `FileSystem`

When spills are files in the run's workspace (the default `WorkspaceOverflowStore()`, without a
`workspace=` of its own) and `FileSystem` is on the agent, `read_tool_result` and `grep_tool_result`
step aside for `FileSystem`'s tools, so its access rules govern every read of a spill. The tools are
marked with
[`unless_tool_kind`][pydantic_ai.tools.ToolDefinition.unless_tool_kind]
set to `READ_FILE_KIND`, so they are left out of every run step that has a tool of that kind. The
spill marker then names that tool as it is called in the run, with the spill's path:

```text
[Tool output too large (20,719 chars); stored to handle '/repo/.pydantic-ai-harness/tool-output/<run>/<call>.0'. Read it with read_file(path='/repo/.pydantic-ai-harness/tool-output/<run>/<call>.0').]
```

Reading a spill back with `read_file` does not spill it again. Other `read_file` calls, and
`search_files` and `grep` calls, are reduced as usual: `FileSystem` bounds how many lines they
show and, with `max_line_chars`, how long each line is, but not the size of the whole result.

`WorkspaceOverflowStore(workspace=...)`, `LocalFileOverflowStore` and other `OverflowStore`s keep spills where
`FileSystem` cannot see them, so with those `read_tool_result` stays.

Two gaps to know about:

- `read_file` has no equivalent of `read_tool_result`'s `from_end` or `unit='bytes'`. Filtering by
  `pattern` and `grep_tool_result` map to `FileSystem`'s `search_files` (or `grep`), given the
  spill's path; a `FileSystem` registered without either leaves spills unsearchable.
- The decision is made from the store, not from `FileSystem`'s access rules. A `FileSystem`
  whose `denied_patterns` cover `.pydantic-ai-harness/`, or whose `allowed_patterns` leave it
  out, still replaces the query tools but cannot open the spills. Pass a store with a
  `workspace=` of its own, or `LocalFileOverflowStore()`, to keep `read_tool_result` in that setup.

A read-only workspace cannot take spills: the spill warns and falls back to its `then` action (a
bounded truncation by default). When a band can spill and the run has no workspace for the store
to write to, the run fails at its start. For runs without a workspace, use `LocalFileOverflowStore`, which
writes to the host's temp directory:

```python
from datetime import timedelta

from pydantic_ai import Agent
from pydantic_ai_harness.tool_output_limits import LocalFileOverflowStore, ToolOutputLimits

store = LocalFileOverflowStore(cleanup_after=timedelta(hours=6))  # default: None = keep forever
agent = Agent('{{ anthropic:large }}', capabilities=[ToolOutputLimits(store=store)])
```

### `LocalFileOverflowStore` security model

The local store root is stable so a later agent or run by the same user can read a spill. Its
security does not come from per-instance isolation:

- Without `base_dir`, the root is `pyai_harness_overflow-<euid>` under the system temp directory.
- The root itself cannot be a symlink. Before each read or write on POSIX, it must also be owned
  by the current user. Group and other permission bits are removed (`0700`). A symlinked or
  foreign-owned root raises `PermissionError`; for a write, the band's `then` fallback runs.
  Windows has no uid, so it uses the unsuffixed `pyai_harness_overflow` root and skips the
  ownership check.
- `read` and `write` resolve the target, following symlinks, and reject any path that escapes
  the root. `write` checks before it creates a directory, and a refused write runs the band's
  `then` fallback. Handle segments are sanitized so a crafted handle cannot traverse out.

Set `cleanup_after` to delete spills older than that age.

Earlier releases replaced each run of characters other than ASCII letters, digits, `.`, `_` and `-` with `_`. So that
handles issued then still work, `LocalFileOverflowStore` reads that older name when a handle's file is missing. The
older name can belong to a different key, so if a handle's own file was pruned, deleted or never written, the read can
return another key's payload.

Any other backend (a blob store, a durable engine's storage) implements the `OverflowStore`
protocol and is passed as `store=...`:

```python
from typing import Protocol


class OverflowStore(Protocol):
    async def write(self, key: str, data: bytes) -> str: ...   # returns a handle
    async def read(self, handle: str) -> bytes: ...
```

## Usage accounting

A built-in `Summarize` call is a real request to the model, so its full usage (tokens and the
request itself) folds into the run's `ctx.usage`, exactly like `SummarizingCompaction`. Its nested
run receives the parent limits unchanged except that a finite request limit reserves one request for
the pending parent request, and is filed under the parent run's `conversation_id`. With
`count_tokens_before_request=True`, a summary model that can't count tokens, such as an
`openai-codex:` or `openai-chatgpt:` model, writes the summary without the up-front count, and the
token and cost limits are checked against its response instead.

By default `Summarize` inherits the running agent's model (`ctx.model`). Pass a model id or
instance to `Summarize(model=...)` to override, or a `summarize` callable to bypass the
built-in prompt entirely. The `summary_prompt` template on the capability must contain both
`{tool_name}` and `{output}` placeholders.

With a durable-execution capability attached, spill writes and built-in model summarization are
journaled capability operations: a replay reuses the recorded handle, fallback, or summary instead
of writing or summarizing again. `ToolOutputLimits` carries the stable default
`id='tool_output_limits'`, so durable recovery works without configuration.

Three details matter when choosing a band and store under durability. The output being spilled or
summarized is part of the journaled operation input, so on an engine that runs operations on a
worker, such as Temporal, it counts against the engine's payload limit, as the tool's own result
already does. A write that succeeds just before a worker crash, before the engine records it, runs
again on recovery, so a custom `OverflowStore` should treat a repeated `write` of the same key as an
overwrite. And a custom `summarize` callable runs directly rather than as a durable operation,
since arbitrary callables cannot be reconstructed on the worker side, so it may be called again on
replay.

## Telemetry

When a run is instrumented, a reduced return is recorded on the call's `execute_tool` span, so a
query on one attribute answers "which tool's output is spilled most often". It opens no span of
its own: the tool call is already spanned, and the reduction happens inside it.

| Attribute | Value |
|---|---|
| `pydantic_ai.tool_output_limits.action` | the action that produced the result, after any `then` fallback: `truncate`, `spill`, or `summarize` |
| `pydantic_ai.tool_output_limits.original_size` | the measured size of the return, the number its band was matched on |
| `pydantic_ai.tool_output_limits.reduced_size` | the size of what the model gets instead, in the same unit; absent when the tokenizer can't measure the replacement |
| `pydantic_ai.tool_output_limits.size_unit` | `chars`, `tokens` (with `over_tokens=True`), or `bytes` for a binary return |
| `pydantic_ai.tool_output_limits.fallback_from` | the band's own action, `spill`, `summarize`, or `truncate`, when it could not run; absent otherwise |

A `ToolReturn`'s text `content` is reduced on its own, so its reduction is recorded under
`pydantic_ai.tool_output_limits.content.*` with the same names. Nothing is recorded when no band
applies, a `Passthrough()` band keeps the return, or a `Truncate` finds the text already fits.
A fallback is recorded even when it cut nothing; the failed action's error is logged or warned.
When no fallback produces a result, the return is unchanged and only `fallback_from` is recorded.

A `Summarize` action without its own `summarize` callable makes an extra model call through a
nested agent named `tool_output_limits`. It's traced under your run's instrumentation and
`include_content` setting, whether that comes from `Agent.instrument_all()`, `agent.instrument` or an
`Instrumentation` capability, since its prompt is the whole tool output.

## Edge cases

- Raw `bytes` returns spill verbatim and are never stringify-truncated; `Truncate` / `Summarize`
  on binary fall through to `then`.
- Structured / nested returns spill (or summarize) by preference, since truncating JSON produces
  invalid JSON. `Spill` includes a one-line shape sketch of the top level.
- `ModelRetry` and tool errors never reach this hook (they are raised, not returned), so the
  model always gets the full error it needs to recover.
- Every spill gets its own handle, including several oversized returns in one step and retries
  of the same call, so a spill never overwrites an earlier one. A `tool_call_id` reused later in
  the run spills under that run step's directory; every other handle keeps the documented shape,
  so code that builds or globs it, such as a cleanup job, still matches.

## Relationship to other capabilities

- Distinct from [compaction](compaction.md), which compresses or drops context already inside
  the window; this capability moves large tool outputs out of the window at production time.
- Writes spills through the run's workspace, so they sit beside the files that
  [FileSystem](filesystem.md) and [Shell](shell.md) tools act on.
- Distinct from `ClampOversizedMessages`, which clamps runaway model responses, not tool
  returns.

## API reference

::: pydantic_ai_harness.tool_output_limits.ToolOutputLimits

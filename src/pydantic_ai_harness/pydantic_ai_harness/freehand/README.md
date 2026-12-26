# Freehand

`Freehand` gives a Pydantic AI agent a minimal coding environment: one `shell` tool, a short descriptive runtime prompt, a workspace `transcript.json` file the model manages itself, and a per-turn status meter. Modeled on [Microsoft FreeHand](https://github.com/microsoft/FreeHand), it is a regular combined capability built from [`Shell`](https://pydantic.dev/docs/ai/harness/shell/), [`ToolOutputLimits`](https://pydantic.dev/docs/ai/harness/tool-output-limits/), and `Freehand`'s own transcript-sync and meter hooks, serving as a lightweight alternative to [`Coder`](https://pydantic.dev/docs/ai/harness/coder/) with fewer tools and no automatic compaction, leaving context management to the model.

> [!WARNING]
> **`LocalWorkspace(root)` does not confine `Freehand`'s shell.** Commands run unrestricted on your machine as you and can reach paths outside `root`. Use a [sandbox workspace](https://pydantic.dev/docs/ai/core-concepts/workspace/#supported-workspaces) (Modal, E2B, Docker, Render, Sprites, Daytona, OpenSandbox) for isolation, or add [`Permissions`](https://pydantic.dev/docs/ai/harness/permissions/) when command approval is required.

## Usage

`Freehand` requires no extra dependencies beyond `pydantic-ai-harness`.

uv:

```bash
uv add pydantic-ai-harness
```

pip:

```bash
pip install pydantic-ai-harness
```

Attach a [workspace](https://pydantic.dev/docs/ai/core-concepts/workspace/) alongside `Freehand()`, or pass `working_dir='.'` for a local directory:

```python {names="defined"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import Freehand

agent = Agent(
    'anthropic:claude-opus-5-5',
    capabilities=[LocalWorkspace('.'), Freehand()],
)
result = agent.run_sync('Find out why tests/test_parser.py fails and fix it.')
print(result.output)
```

`Freehand(working_dir='.')` is shorthand for the same without a separate `LocalWorkspace` (or `WindowsWorkspace` on Windows). To run in a sandbox, swap `LocalWorkspace` for any sandbox workspace capability; files, commands, and `transcript.json` all go through `ctx.workspace`.

## Composition

`Freehand()` combines these capabilities, in order:

1. A workspace check requiring a workspace on the run (or a `LocalWorkspace` / `WindowsWorkspace` of its own when `working_dir=` is passed; a run with another workspace as well as `working_dir` fails at its start).
2. `Freehand`'s descriptive runtime prompt naming `shell`, the resolved transcript path, and the status meter, with no workflow rules. Append project-specific notes with `instructions=...`.
3. [`Shell`](https://pydantic.dev/docs/ai/harness/shell/)`(denied_commands=[], allow_interactive=True, default_timeout=270, tools=['shell'])`, supporting per-call `timeout` and `mode='background'` across POSIX, Windows, and sandbox workspaces.
4. `Freehand`'s workspace `transcript.json` synchronizer, letting the model inspect and edit its own conversation history (see [Editing transcript.json](#editing-transcriptjson)).
5. A private [`ToolOutputLimits`](https://pydantic.dev/docs/ai/harness/tool-output-limits/) specialization (`id='freehand_tool_output_limits'`) that spills outputs larger than `max_output_chars` (default `40,000`) to `.pydantic-ai-harness/tool-output/` and truncates inline without adding extra spill-query tools; the model reads spilled files directly with `shell`.
6. A per-turn status meter (`FreehandMeterPart`, request-scoped) reporting the run's step number (it restarts with each run), estimated context tokens (and percentage of the model's context window when known), the run's input/cached/output tokens, cost when known, and elapsed minutes since the first message in the transcript. Set `meter=False` to leave it out, or `context_window=...` to override the window size.
7. Prompt caching (`cache=True`) unless the model, the agent, or an earlier capability already sets `cache` (`caching=False` leaves it out).
8. Strict mode off (`strict=False`) for `Freehand`'s `shell` tool when left unset (`strict=None` leaves the choice to the provider).

Automatic compaction is off by default so the model controls its own context. Because `Freehand` is a regular combined capability, you can still compose it with [`FallbackCompaction`](https://pydantic.dev/docs/ai/harness/compaction/), [`Permissions`](https://pydantic.dev/docs/ai/harness/permissions/), or [`SpendLimits`](https://pydantic.dev/docs/ai/harness/spend/).

## Editing transcript.json

- **Location and permissions**: By default, `Freehand` writes to `.pydantic-ai-harness/freehand/<conversation_id>/transcript.json`, which is git-ignored inside `.pydantic-ai-harness/` and restricted on workspaces on this machine: to the owner on `LocalWorkspace` (`0700` directories, `0600` file), and to the owner, SYSTEM and Administrators on `WindowsWorkspace`. A custom `transcript_path` is not automatically git-ignored or permission-restricted and holds full prompts and tool outputs, including any secrets commands print; symlinks are refused on both default and custom paths.
- **Per-conversation scoping**: Include `{conversation_id}` in a custom `transcript_path` (such as `'state/{conversation_id}/transcript.json'`) whenever multiple conversations or concurrent runs share a workspace, and keep concurrent runs on distinct conversation IDs (or serialized per conversation). A static custom path without `{conversation_id}` must be unique per conversation and must not be shared by concurrent runs.
- **Remote sandboxes**: On a POSIX sandbox that runs commands, `Freehand` checks the file with `sha256sum` (or `shasum`) and appends new messages inside the sandbox, so an unedited transcript isn't transferred on each request. It transfers the file when a command fails, a turn adds more than 48 KiB, or the workspace has a wrapper other than `AuthorityWorkspace`, whose file methods may apply a policy.
- **What the model can change**: The file mirrors conversation history as a Pydantic AI `ModelMessagesTypeAdapter` JSON array (omitting server-only message and part metadata). During a `shell` call, or before a resumed tool turn, the model may remove, shorten, or reorganize earlier entries; `Freehand` keeps the current turn's messages after the edited history. Framework records (capability, instruction, compaction and tool-search parts) can only be kept or deleted: a modified one is dropped, and the load note counts it. The model's own earlier edits, `FreehandEditedTranscriptPart`s, can be edited again.
- **Authority and sanitization**: Untouched messages and parts are restored verbatim from in-memory history. Message metadata in the file is ignored. Content the model adds or rewrites is sanitized as untrusted workspace input via [`sanitize_messages`](https://pydantic.dev/docs/ai/api/messages/#pydantic_ai.messages.sanitize_messages); new or modified prompts are shown as data (`FreehandEditedTranscriptPart`) at `'none'` authority rather than as a user or operator prompt. Edits cannot activate capabilities that were not already loaded.
- **Failures and status notes**: Invalid JSON or broken tool-call/return pairs keep the previous transcript. API `400`/`422` rejections of an edited transcript revert to the pre-edit snapshot and retry once. `Freehand` appends a request-scoped `FreehandTranscriptNotePart` telling the model each outcome, in fixed wording with only the reason, the status code and the transcript path. Any text it quotes from the edited file (such as tool call IDs or a validation message) or from the provider's error response follows in a request-scoped `FreehandTranscriptDetailPart` whose source has no authority, so the model sees it as data.

## Using Freehand in Pax

Pax ships an opt-in `freehand` built-in plugin (off by default). Enable it with `/plugins enable freehand` (or `pax -x freehand` for a single launch) to run `Freehand` in place of `coder`: `coder`, `compaction`, and code mode stay off while it is on, and turning it off brings them back as they were. Configure `instructions`, `meter`, `default_timeout`, and `purist` via `/plugins configure freehand`.

Opting in trades several default Pax capabilities for the minimal single-tool loop:

- Because `coder` is off, a Freehand session has no file tools, no Agent Skills or `/skill` commands, no sub-agents, no Review, and no conversation search. A plugin you enable that `coder` would otherwise include runs on its own.
- Because `compaction` is off, context stays bounded only by the model editing `transcript.json`.
- Every other plugin keeps its own on/off setting: instruction files, `ask_user` approval prompts, MCP servers, and integrations stay as they were.
- Purist mode (`purist`, off by default) runs `Freehand` alone: `repo_context`, `memory`, `planning`, `current_time`, MCP servers, integrations, and any other plugin that adds instructions, tools, history, or prompts are off too. Plugins that only show, report, or record stay on, as do the guards: the `workspace` sandbox, `hooks`, and `spend_limits`. `ask_user` is off too, so no approval prompts appear: a command that needs approval is denied unless `/permissions full` is set. It applies from the next turn, and turning it off brings them back as they were.
- The transcript file holds full prompts and tool output in the workspace's git-ignored `.pydantic-ai-harness/` folder.

## Telemetry

`Freehand` uses `telemetry_namespace = 'freehand'` and records three decision spans via `ctx.instrumentation.record_decision` when the model edits its transcript:

- `freehand transcript edited`: attributes `pydantic_ai.freehand.messages_before`, `pydantic_ai.freehand.messages_after`, `pydantic_ai.freehand.tail_messages`, `pydantic_ai.freehand.bytes_before`, and `pydantic_ai.freehand.bytes_after`.
- `freehand transcript edit rejected`: attribute `pydantic_ai.freehand.reason` (`'validation_error'`, `'invalid_structure'`, or `'capability_load_not_allowed'`).
- `freehand transcript reverted`: attribute `pydantic_ai.freehand.status_code` when an API `400`/`422` rejection triggers a revert to the pre-edit snapshot.

No content attributes are recorded. Shell execution and workspace file I/O are covered by core's `execute_tool` and `workspace` spans and [`Shell`](https://pydantic.dev/docs/ai/harness/shell/#telemetry).

## Durable execution

Under a durable execution engine, `Freehand`'s transcript capability runs two durable operations under `id='freehand_transcript'`: `write_transcript` and `read_transcript`. Recorded operations are part of the run's history, so `id` must stay the same for a run to replay.

On normal turns without a model edit, `read_transcript` checks the file hash inside the operation and returns only a small unchanged status without transferring the transcript bytes, and `write_transcript` appends only the newly added messages of that turn rather than resending the full conversation. The first request of a later run in the conversation appends too when the file still holds the history the run starts from: it passes hashes and per-request timestamps and IDs of that history instead of its content. If the file is missing or differs, that request writes the full history. When the model edits `transcript.json` (or when history is rewritten by compaction or an API-rejection revert), the edited file bytes return through `read_transcript` as base64 and the adopted history is passed to `write_transcript`. On [Temporal](https://pydantic.dev/docs/ai/harness/temporal/), the default [payload size limit](https://pydantic.dev/docs/ai/harness/temporal/#large-payloads) (2 MB, or about 1.5 MB before base64 overhead) applies to those full-rewrite and edited-transcript payloads; for long Temporal sessions that edit large transcripts, keep edits compact or [offload payloads to your own storage](https://pydantic.dev/docs/ai/harness/temporal/#offloading-payloads-to-your-own-storage).

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/freehand/)

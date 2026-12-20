# Freehand

`Freehand` is a minimal coding-agent capability built on Pydantic AI primitives: one `shell` tool, a ~160-word descriptive runtime prompt, a workspace `transcript.json` file the model manages itself, and a per-turn status meter. Modeled on [Microsoft FreeHand](https://github.com/microsoft/FreeHand), it serves as a lightweight alternative to [`Coder`](https://pydantic.dev/docs/ai/harness/coder/) for frontier models that perform better without prescriptive workflows, dedicated file-tool suites, or automatic compaction.

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](https://pydantic.dev/docs/ai/harness/#version-policy).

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

## What Freehand bundles

- **Minimal descriptive prompt**: a ~160-word runtime description naming `shell`, the editable transcript path, and the status meter, with no workflow rules. Append project-specific notes with `instructions=...`.
- **One `shell` tool**: [`Shell`](https://pydantic.dev/docs/ai/harness/shell/) configured with `tools=['shell']` and `denied_commands=[]`, supporting per-call `timeout` and `mode='background'` across POSIX, Windows, and sandbox workspaces.
- **Self-managed `transcript.json`**: mirrors the conversation as a Pydantic AI `ModelMessagesTypeAdapter` JSON array at `.pydantic-ai-harness/freehand/<conversation_id>/transcript.json` (git-ignored inside the workspace; configurable via `transcript_path`). When the model edits the file during a `shell` call, `Freehand` validates the JSON and tool-call/return pairing, adopts the edited history while keeping the current turn's messages after it, and appends a request-scoped `FreehandTranscriptNotePart`. Invalid edits keep the previous transcript and tell the model why; API `400`/`422` rejections of an edited transcript revert to the pre-edit snapshot and retry once.
- **Per-turn status meter**: a request-scoped `FreehandMeterPart` reporting the turn number, estimated context tokens (and percentage of the model's context window when known), cumulative input/cached/output tokens, cost when known, and elapsed minutes. Set `meter=False` to omit it, or `context_window=...` to override the window size.
- **Bounded tool output**: spills outputs larger than `max_output_chars` (default `40,000`) to `.pydantic-ai-harness/tool-output/` without adding extra tools; the model reads spilled files directly with `shell`.
- **Prompt caching**: enables `cache=True` unless already configured (`caching=False` disables this).

Automatic compaction is off by default so the model controls its own context. Because `Freehand` is a standard `CombinedCapability`, you can still compose it with [`FallbackCompaction`](https://pydantic.dev/docs/ai/harness/compaction/), [`Permissions`](https://pydantic.dev/docs/ai/harness/permissions/), or [`SpendLimits`](https://pydantic.dev/docs/ai/harness/spend/).

## Using Freehand in Pax

Pax ships an opt-in `freehand` built-in plugin (off by default). Enable it with `/plugins enable freehand` (or `pax -x freehand`) to replace `coder` and `compaction` with `Freehand`, and configure `instructions`, `meter`, and `default_timeout` via `/plugins configure freehand`.

## Telemetry

`Freehand` uses `telemetry_namespace = 'freehand'` and records three decision spans via `ctx.instrumentation.record_decision` when the model edits its transcript:

- `freehand transcript edited`: attributes `pydantic_ai.freehand.messages_before`, `pydantic_ai.freehand.messages_after`, `pydantic_ai.freehand.tail_messages`, `pydantic_ai.freehand.bytes_before`, and `pydantic_ai.freehand.bytes_after`.
- `freehand transcript edit rejected`: attribute `pydantic_ai.freehand.reason` (`'validation_error'` or `'invalid_structure'`).
- `freehand transcript reverted`: attribute `pydantic_ai.freehand.status_code` when an API `400`/`422` rejection triggers a revert to the pre-edit snapshot.

No content attributes are recorded. Shell execution and workspace file I/O are covered by core's `execute_tool` and `workspace` spans and [`Shell`](https://pydantic.dev/docs/ai/harness/shell/#telemetry).

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/freehand/)

---
title: Dynamic Output
description: "Let a Pydantic AI agent author, persist, and immediately activate its own Pydantic output model at runtime."
---

# Dynamic Output

Dynamic output lets an agent author, persist, and immediately activate its own Pydantic output model during a run.

`DynamicOutput` is for open-ended tasks where the output schema is discovered while the agent works and should survive across runs as a plain Python module. For fixed schemas known before the run starts, see [Output](../output.md).

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/dynamic_output/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: Dynamic Output: the agent authors and activates its own Pydantic output model
    accDescr: In a run, the model calls author_output_schema(name, json_schema) on DynamicOutput(directory=...). The capability lints the JSON Schema, compiles it into a Pydantic v2 module saved as a versioned Python file with manifest.json, and returns the Python source. On the next step of the same run, prepare_output_tools rewrites the placeholder output tool to match the active model and validates the final output into an instance of that model. Downstream agents can also load the active model via active_output_type(workspace).
    subgraph run["Agent run"]
        model(["model"])
        cap["DynamicOutput(directory=...)<br/>author_output_schema(name, json_schema)"]:::capability
        out["rewritten output tool<br/>validates into authored BaseModel"]:::capability
    end
    files["&lt;directory&gt;/&lt;name&gt;.v&lt;n&gt;.py<br/>manifest.json"]
    downstream["downstream agent<br/>await dynamic_output.active_output_type(workspace)"]
    model <-->|"author schema, get Python source"| cap
    cap -->|"lint, compile, save version"| files
    files -->|"active schema"| out
    model -->|"final_result(...)"| out
    files -->|"active BaseModel class"| downstream
    classDef capability stroke:#E520E9,stroke-width:2px
```

## Installation

Install the `dynamic-output` extra (`datamodel-code-generator` and `jsonschema`):

```bash
pip/uv-add "pydantic-ai-harness[dynamic-output]"
```

Loading already-generated models through `await dynamic_output.active_output_type(workspace)` needs no extra dependencies beyond Pydantic.

## The problem

Structured-output agents normally fix `output_type` before the run starts. When the shape of the answer depends on unfamiliar inputs (a rubric, an unseen dataset, or an evolving research deliverable), falling back to an untyped `StructuredDict` drops validation and leaves nothing reusable for later runs.

## The solution

`DynamicOutput` exposes three tools:

- `author_output_schema(name, json_schema)`: lint the draft JSON Schema (`jsonschema` meta-schema validation, root `'type': 'object'`, no external `$ref`/`$dynamicRef` or extension keywords, plus non-blocking warnings for missing `title`/`description`/`required`), compile it into a Pydantic v2 `BaseModel` with `datamodel-code-generator` (`untrusted_input=True`), verify the generated AST and import the module, persist it as `<name>.v<version>.py`, mark it as the single `'active'` model in `manifest.json` (marking any previously active entry `'inactive'`), and return the generated Python source. Lint, codegen, AST, and name errors surface as `ModelRetry`.
- `list_output_schemas()`: list every authored version with its status (`active` or `inactive`), class name, module filename, and any load error.
- `deactivate_output_schema(name)`: mark the single currently active schema `'inactive'` if its name matches `name`.

## Usage

To end the same run with the newly authored model, attach `DynamicOutput.placeholder_output_type()` (a [`ToolOutput`][pydantic_ai.output.ToolOutput]`[BaseModel]` slot) to the agent's `output_type`:

```python
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness import DynamicOutput

dynamic_output = DynamicOutput(directory=Path('.output_models'))
agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[LocalWorkspace('.'), dynamic_output],
    output_type=[str, DynamicOutput.placeholder_output_type()],
)
```

`directory` is a path on the machine running the agent, relative to the process's current directory, not a workspace path, and it must have `'operator'` authority in the run's workspace (see [Trust boundary](#trust-boundary)).

`DynamicOutput` contributes static, cache-stable system-prompt guidance explaining these tools. Leave `guidance=None` for the default text, pass a custom string, or set `guidance=''` to omit it.

## Activation and validation

- `DynamicOutput.placeholder_output_type()` returns `ToolOutput[BaseModel]`, so its static type matches the authored `BaseModel` instance returned at runtime and tool output mode is guaranteed even on providers that default to native structured output. Pass `name=...` to customize the tool name when pairing with other structured output types.
- `DynamicOutput` only touches placeholder output tools created by `placeholder_output_type()`; any other output types on the agent (fixed models, text, deferred tools) are left unchanged.
- While no authored model is active, `prepare_output_tools` hides the placeholder tool so it cannot be submitted prematurely.
- Once a model is active, `prepare_output_tools` rewrites the placeholder tool using `model_json_schema(by_alias=False)` (clearing `outer_typed_dict_key` and `strict`) so the model sees the exact `snake_case` field names from the generated module.
- When the model calls the rewritten placeholder tool, `DynamicOutput.wrap_output_validate` binds the active authored `BaseModel` for the placeholder's validator and delegates to `handler`. Validation therefore runs inside core's recoverable validation stage, so validation errors turn into normal core output retries and every other capability's `before_output_validate`, `on_output_validate_error`, `after_output_validate`, and output-process hooks continue to run.
- Active-schema state is isolated per run via `for_run`: each run reads `manifest.json` once at its start, and subsequent `author_output_schema` or `deactivate_output_schema` calls update only that run's in-flight output slot while persisting the latest active entry for future runs.
- `DynamicOutput` layers on tool output mode via `placeholder_output_type()`. It does not rewrite [`NativeOutput`][pydantic_ai.output.NativeOutput] or [`PromptedOutput`][pydantic_ai.output.PromptedOutput], which have no output tools.

## Persistence and hand-edits

Every authored version is saved as `<directory>/<name>.v<version>.py` and indexed by a sibling `manifest.json` written atomically (temp file plus `os.replace`). The store holds at most one active output schema at a time: authoring any schema (a new version of the same name or a different name) marks any previously active entry `'inactive'`. Re-authoring under the same name (case-insensitively normalized to `snake_case`, so `'Grading'` and `'grading'` evolve the same series) creates `v2`, `v3`, and so on without overwriting earlier versions.

Because each version is a plain Python module, you can read, diff, and hand-edit it on disk. The in-process module cache is keyed on `(resolved_path, mtime_ns, size)`, so edits are picked up on the next load. If an edited active module fails to import or validate, `last_error` is recorded in `manifest.json` and `OutputModelError` is raised; fixing the file clears `last_error`.

An unreadable `manifest.json` is treated as empty on reads, while writes (`author`, `deactivate`) raise `UserError` instead of replacing it. Concurrent updates in one process share a per-directory lock; separate processes are not coordinated.

To reuse the active model in another agent without attaching `DynamicOutput`:

```python
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.workspaces import LocalWorkspaceBackend

from pydantic_ai_harness import DynamicOutput


async def run_downstream() -> None:
    workspace = LocalWorkspaceBackend('.')
    dynamic_output = DynamicOutput(directory=Path('.output_models'))
    output_model = await dynamic_output.active_output_type(workspace)
    if output_model is not None:
        downstream = Agent('{{ anthropic:medium }}', output_type=output_model)
        await downstream.run('Grade this submission.')
```

## Durable execution

Under [durable execution](../durable_execution/overview.md), each authoring, listing, deactivation, active-schema lookup, and module-source read for output validation runs as a durable operation named under the capability's `id` (default `'dynamic_output'`), so recovery and workflow replay reuse recorded results and reconstruct the authored model from recorded source without touching disk.

## Trust boundary

`DynamicOutput` imports generated and hand-edited `.py` modules from `directory` into the agent's own process on this machine. A run therefore refuses to start unless its [workspace](../workspace.md) is a writable `LocalWorkspace` that grants `directory` (and its resolved symlink target) `'operator'` [authority](../workspace-custom.md#workspace-authority), and each selected `.py` module file (and its symlink target) is also checked for `'operator'` authority before import:

- A sandbox workspace, a read-only workspace, or no workspace is refused.
- A workspace with `authority='user'` or `authority='none'` is refused unless `path_authority` gives `directory` (and the module file) `'operator'`.
- A directory outside the workspace's working directory has `'none'` authority and must be named explicitly in `path_authority`.

With `defer_loading=True`, the same checks run before each authoring tool call, in `prepare_output_tools`, and in `wrap_output_validate`.

`await dynamic_output.active_output_type(workspace)` enforces the same directory and module-file workspace checks before importing anything; `OutputModelStore` does not expose an unchecked model-loading method.

Code generation embeds model-controlled JSON Schema strings into Python source that is then executed in-process. To narrow that surface:

- External `$ref` and `$dynamicRef` pointers (anything not starting with `'#'`) and extension keywords (`x-*`, `customTypePath`, `customBasePath`) are rejected at the lint gate before `datamodel-code-generator` runs.
- `datamodel-code-generator` runs with `untrusted_input=True`, `allow_remote_refs=False`, and `formatters=[Formatter.BUILTIN]`.
- Generated Python source is verified against a strict declarative AST allowlist (per-module export allowlists, non-decorated class bodies, allowlisted constructors, single-step attribute access on local classes or allowlisted module exports, subscripts restricted to annotations, safe `default_factory` / `json_schema_extra` values with callable hooks rejected, checked string annotations, no dunder access or arbitrary calls) before execution.

These checks defend against schema-driven codegen escapes, but in-process Python execution is not a sandbox.

If the agent also has `FileSystem` or `Shell` tools that can write to `directory`, it can edit generated `.py` files directly and execute arbitrary Python on the next load. Workspace `path_authority` does not restrict file or shell tools; keep `directory` unreachable from those tools (for example, outside a `FileSystem` root or matched by its deny patterns, and without an unrestricted `Shell` tool). A [`ToolGuardrail`](guardrails.md) on `author_output_schema` gates only schema-authoring calls, not direct file or shell edits.

`DynamicOutput` holds a live disk-backed store and opts out of [agent spec](../agent-spec.md) serialization (`get_serialization_name()` returns `None`).

## Telemetry

`DynamicOutput` emits no spans of its own. Core's tool spans record `author_output_schema`, `list_output_schemas`, and `deactivate_output_schema` calls (including linting, codegen, and module validation inside `author_output_schema`), and core's output-tool execution span records submissions against the rewritten output tool.

## API reference

::: pydantic_ai_harness.dynamic_output.DynamicOutput

::: pydantic_ai_harness.dynamic_output.OutputModelStore

# Coder

`Coder` gives a Pydantic AI agent tools and guidance for investigating, editing, and testing a codebase.
It works in the run's workspace, on this machine or in a sandbox. It is a regular combined capability made from [`FileSystem`](https://pydantic.dev/docs/ai/harness/filesystem/), [`Shell`](https://pydantic.dev/docs/ai/harness/shell/), [`RepoContext`](https://pydantic.dev/docs/ai/harness/repo-context/), [`SubAgents`](https://pydantic.dev/docs/ai/harness/subagents/), and the [context management](https://pydantic.dev/docs/ai/harness/compaction/) capabilities, so you can use it whole or take it apart.

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](https://pydantic.dev/docs/ai/harness/#version-policy).

```mermaid
flowchart LR
    accTitle: Coder: a coding agent assembled from harness capabilities
    accDescr: The model calls the Coder capability and gets results. Coder bundles FileSystem with read_file, write_file, edit_file, list_files and grep, Shell with shell, SubAgents with delegate_task, and RepoContext with AGENTS.md and CLAUDE.md. Coder works in the workspace, which is LocalWorkspace('.') or a cloud sandbox.
    model(["model"])
    subgraph coder["Coder()"]
        direction LR
        fs["FileSystem<br/>read_file, write_file,<br/>edit_file, list_files, grep"]:::capability
        shell["Shell<br/>shell"]:::capability
        sub["SubAgents<br/>delegate_task"]:::capability
        repo["RepoContext<br/>AGENTS.md,<br/>CLAUDE.md"]:::capability
    end
    workspace["workspace<br/>LocalWorkspace('.')<br/>or a cloud sandbox"]:::external
    model <--> coder
    coder --> workspace
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
```

## Usage

Install the Coder extra. It includes `json-repair`, which `RepairToolArguments` needs, ripgrep (`rg`), which backs the `list_files` and `grep` tools, and Pillow, which downscales large images `read_file` returns. Without the extra, importing `Coder` raises an `ImportError` naming it, and without Pillow, constructing `Coder` does, unless you pass `max_image_side=None`:

uv:

```bash
uv add "pydantic-ai-harness[coder]"
```

pip:

```bash
pip install "pydantic-ai-harness[coder]"
```

The extra installs `ripgrep==14.1.0` except on Android, where `rg` must be supplied separately on `PATH`.

For remote workspaces, use the file tools (`grep`, `list_files`, `read_file`) instead of sending whole files through shell `cat`. The Coder extra installs `rg` on the agent host, not in a remote image, so install `rg` and `git` in the sandbox image for fast search. For large or generated trees, run `rg -n 'pattern' path` or `rg --files` through Shell and cap its output. In a workspace without `rg`, `grep` and `list_files` fall back, after an initial `rg` probe, to one git/grep/find command in command-capable POSIX workspaces and to bounded file walks on filesystem-only backends. With git available, the POSIX fallback honors nested `.gitignore` in repositories and search-root `.ignore`, but not nested `.ignore`; without git, it cannot apply ignore files. rg-specific regex features require `rg`. Searches report output and result caps rather than presenting partial results as complete.
Add a provider extra such as `[coder,anthropic]` when needed.
`Coder` works in the run's [workspace](https://pydantic.dev/docs/ai/core-concepts/workspace/). Here that is the current directory on your machine:

<!-- Keep this blown-out example in sync across docs/coder.md, docs/index.md, README.md, pydantic_ai_harness/coder/README.md, and examples/coding_agent.py. -->

```python {names="defined"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness.coder import Coder

agent = Agent(
    'anthropic:claude-opus-5-5',
    capabilities=[LocalWorkspace('.'), Coder()],
)
result = agent.run_sync('Find out why tests/test_parser.py fails and fix the bug it caught.')
print(result.output)
```

File paths resolve from the workspace's working directory, and commands start there. To work in an isolated cloud machine instead, swap `LocalWorkspace` for a sandbox capability (Modal, E2B, Render, Sprites, Daytona, or boxd); the rest of the code stays the same. Commands run without an allowlist, and the file tools' path limits don't apply to them.

With [Modal](https://pydantic.dev/docs/ai/harness/modal-sandbox/), for example:

```python
from pydantic_ai_harness.modal_sandbox import ModalSandbox

agent = Agent('anthropic:claude-opus-5-5', capabilities=[ModalSandbox(), Coder()])
```

With `LocalWorkspace`, [`agent.to_cli_sync()`](https://pydantic.dev/docs/ai/cli/) and [`agent.to_web()`](https://pydantic.dev/docs/ai/web/) work in the same directory. With a sandbox, the CLI keeps one sandbox for the session, but `to_web()` starts a new one for each message because the web protocol does not carry the workspace ref, so use `LocalWorkspace` when files must persist between web messages.

The exported `pydantic_ai_harness.coder:coder_agent` is the same agent, model-less and named `coder`, working in the directory that is current when it is imported.
[Pax](https://pydantic.dev/docs/ai/pax/) runs this agent in your terminal, with `--agent` taking the import path. It loads no plugins, and needs a model because the export carries none:

```bash
uvx pydantic-ai-pax --agent pydantic_ai_harness.coder:coder_agent -m anthropic:claude-opus-5-5
```

For a coding agent rather than this export, plain `uvx pydantic-ai-pax` builds its own `Coder` with Pax's plugins.

### The command environment

Commands in a `LocalWorkspace` get your `PATH`, `HOME`, `LANG`, `LC_ALL` and `LC_CTYPE`, so they find your tools and their configuration and use your locale, and nothing else from your environment. `python`, `pytest` and other tools resolve through that `PATH`, so when you start the agent with `uv run` they come from the agent project's virtualenv, not necessarily the workspace's; pass `LocalWorkspace('.', env={'PATH': ...})` to point commands at the workspace's own interpreter. Pass only what they need with `env=`:

```python {names="defined"}
import os

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness.coder import Coder

agent = Agent(
    'anthropic:claude-opus-5-5',
    capabilities=[LocalWorkspace('.', env={'GH_TOKEN': os.environ['GH_TOKEN']}), Coder()],
)
```

Don't pass `os.environ`: that hands the model's commands every secret in the process, LLM API keys included.

## Sharing a workspace

A workspace outlives the run that used it. To continue the conversation in the same files, pass its messages:

```python {names="defined"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness.coder import Coder

agent = Agent('anthropic:claude-opus-5-5', capabilities=[LocalWorkspace('.'), Coder()])
result = agent.run_sync('Add a --verbose flag to the CLI.')
result = agent.run_sync('Document the new flag in the README.', message_history=result.all_messages())
```

Message history can't move a `LocalWorkspace` to another directory.

To hand the work to another agent, or start a fresh conversation in the same files, pass the workspace itself:

```python {names="defined"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.workspaces import ReadOnlyWorkspace
from pydantic_ai_harness.coder import Coder

coder = Agent('anthropic:claude-opus-5-5', capabilities=[LocalWorkspace('.'), Coder()])
reviewer = Agent('anthropic:claude-opus-5-5', capabilities=[Coder(instructions='Review the code for bugs.')])

result = coder.run_sync('Add a --verbose flag to the CLI.')
review = reviewer.run_sync('Review the new --verbose flag.', workspace=ReadOnlyWorkspace(result.workspace))
```

The reviewer works in the workspace you pass. [`ReadOnlyWorkspace`](https://pydantic.dev/docs/ai/core-concepts/workspace/#hand-the-workspace-to-another-agent) refuses commands and file changes, so the reviewer gets `read_file`, `list_files`, `grep`, and `delegate_task` but no shell or editing tools; pass `result.workspace` itself to let it run commands and edit files. With a sandbox, this is how several agents share one isolated machine. [`SubAgents`](https://pydantic.dev/docs/ai/harness/subagents/) needs nothing extra: each delegate runs in the parent's workspace.

## Composition

`Coder()` is these capabilities, in this order:

1. A `Capability` carrying the default instructions, plus any `instructions=` you pass.
2. [`FileSystem`](https://pydantic.dev/docs/ai/harness/filesystem/)`(content_hashes=False, max_read_chars=50000, tools=FILE_TOOL_NAMES, max_retries=5, max_image_side=1024)`, where
   `FILE_TOOL_NAMES` is `read_file`, `write_file`, `edit_file`, `list_files`, and `grep`. Its `root_dir` is the workspace's working directory.
   Each file tool allows five consecutive retries (for a denied path or a stale edit) rather than the agent's default one,
   so a repeated correctable mistake does not end a long run. Images over 1024 pixels on the longest side are downscaled;
   `Coder(max_image_side=None)` sends them at full size and drops the Pillow requirement.
3. [`Shell`](https://pydantic.dev/docs/ai/harness/shell/)`(denied_commands=[], allow_interactive=True, default_timeout=270, tools=['shell'])`.
4. [`RepoContext`](https://pydantic.dev/docs/ai/harness/repo-context/)`(walk_up='repo_root')`
   for repository instructions: the instruction file of each directory (`AGENTS.md`, else `CLAUDE.md`) from the repository root down to the working directory
   at run start, and those in subdirectories when the agent first reads, lists, writes or edits something under them. A
   subdirectory file that would take the conversation past `RepoContext`'s default budget of 32,000 characters of inlined
   instructions is surfaced as a pointer instead.
   Pass your own `RepoContext` as `repo_context=` to use it in this one's place, or `repo_context=False` to leave
   it out when the agent already binds its own `RepoContext`, so the
   instruction files are not loaded twice.
5. [`SubAgents`](https://pydantic.dev/docs/ai/harness/subagents/)`(include_self=True, agent_folders=None)`, so the agent can hand a self-contained
   sub-task to a fresh run of itself (see below). Pass `sub_agents=False` to leave it out.
   Pass `agent_folders=` (same values as `SubAgents`) to also load disk-defined agents; it defaults to `None`.

Then the plumbing, which the agent never calls directly:

6. [`ClearToolResults`](https://pydantic.dev/docs/ai/harness/compaction/)`(max_fraction=0.7)`.
7. A private [`ToolOutputLimits`](https://pydantic.dev/docs/ai/harness/tool-output-limits/) specialization that truncates any tool result over 64,000 characters
   without adding a spill-retrieval tool. Its stable ID, `coder_tool_output_limits`, lets durability
   capabilities bind its inherited operations without colliding with a separately configured `ToolOutputLimits`.
8. [`RepairToolArguments`](https://pydantic.dev/docs/ai/harness/repair-tool-arguments/) repairs malformed JSON tool arguments before normal validation (see below).
9. Once a tool's retries run out while it executes, its last error goes back to the model as a failed tool result
   with a prompt to try a different approach, rather than ending the run. This covers every tool, `delegate_task`
   included, so consecutive delegate failures do not abort the parent. Running out on argument validation
   (see item 8) still ends the run, and usage limits still bound a model that never changes course.
10. [`DetectLoops`](https://pydantic.dev/docs/ai/harness/detect-loops/)`()`, which asks the model to change its approach when it repeats the same calls or
   text without progress (see [Loops and usage limits](#loops-and-usage-limits)). It runs outermost, so it comes first in
   `Coder().capabilities`. Pass `detect_loops=False` to leave it out, or your own `DetectLoops` to use it in its place.
11. [`WrapUpAtLimits`](https://pydantic.dev/docs/ai/harness/wrap-up-at-limits/)`()`, which makes the last request a usage limit allows give a final answer
   instead of the run raising `UsageLimitExceeded` (see [Loops and usage limits](#loops-and-usage-limits)). Pass
   `wrap_up_at_limits=False` to leave it out, or your own `WrapUpAtLimits` to use it in its place.
12. Prompt caching, the same as [`Caching()`](https://pydantic.dev/docs/ai/capabilities/caching/) unless the model, the agent, or a capability listed before
   `Coder` already sets `cache` (see below). Pass `caching=False` to leave it out.
13. Strict mode off for `Coder`'s own tools (see below). Pass `strict=None` to leave it out.

Every tool comes from `FileSystem`, `Shell`, or `SubAgents`; those pages document each one in full. Build the same
agent from the pieces to change any setting, for example to keep content hashes, add `list_directory`,
or allowlist commands.

## Tools

| Tool | Behavior |
| --- | --- |
| `read_file(path, offset=1, limit=None)` | 1-indexed line offset, matching the displayed line numbers, 2,000 lines unless `limit` says otherwise, and at most 50,000 characters of complete lines; the continuation hint names the exact next offset, and a line too long for the window is named and skippable. No hash header. |
| `write_file(path, content)` | Create a file in an existing directory, or replace one. No `expected_hash`. |
| `edit_file(path, old_text, new_text)` or `edit_file(path, replacements=[...])` | Exact replacements, each matching once; a batch is checked in memory and written only if every replacement matches. |
| `list_files(path='.', glob=None)` | `rg --files`, sorted by path, respecting ignore files and skipping hidden files. |
| `grep(pattern, ...)` | Ripgrep search with `path`, `glob`, `file_type`, `ignore_case`, `literal`, and `context` (0 to 20). |
| `shell(command, mode='foreground', timeout=270)` | Unrestricted commands rooted at the workspace that outlive the run. |
| `delegate_task(agent_name, task)` | Hand a self-contained sub-task to `self`, a fresh run of this agent. Present unless `sub_agents=False`. |

Results are bounded by `FileSystem`'s caps (2,000 lines by default and 50,000 characters per `read_file`, 1,000 lines or files per search or listing) and Coder's 64,000-character
tool-output limit; a truncation marker means more output was omitted, so narrow the search rather than
assuming it was complete. A `read_file` window stays under the output limit, so paging by `offset` never skips lines. Use `shell` for `mkdir`, `find`, process inspection, and `kill`. File writes
keep the standalone filesystem's read-only path rules (`.git`, `.env`, keys, and secrets); shell can bypass
these rules. Coder does not include planning or the `run_command` family.

## Sub-agents

With `sub_agents=True` (the default), `Coder` adds [`SubAgents`](https://pydantic.dev/docs/ai/harness/subagents/)`(include_self=True, agent_folders=None)`,
which gives the agent `delegate_task` and one delegate, `self`: a fresh run of the same agent `Coder` is bound
to. The delegate starts without this conversation, so the agent passes it everything it needs, and it has
everything the agent has -- the same model, workspace, instructions, and capabilities, including an approval
gate, guardrail, or audit hook bound next to `Coder`, so those see the commands a delegate runs too. A
delegate can delegate in turn, up to three levels counting the top-level run (`SubAgents.max_depth`).

On OpenAI's GPT models, `Coder`'s instructions tell the agent not to spawn sub-agents with `delegate_task`
unless the user or `AGENTS.md` asks, the rule Codex gives its models for `spawn_agent`. Without it, GPT models delegate
work nobody asked for, and Claude, measured the same way, doesn't. The rule goes to models whose profile sets
`delegates_unprompted`, and follows the model handling each request: after a fallback with the
[`ModelFallback`](https://pydantic.dev/docs/ai/capabilities/model-fallback/) capability, or a later run on another
model, the new model is sent the instructions it would have had from the start, with or without the rule. A `FallbackModel` gets no model-specific instructions, and `Coder` warns once
when it runs on one. See
[Instructions for specific models](https://pydantic.dev/docs/ai/core-concepts/agent/#model-specific-instructions).
A delegate explores the project again from a fresh context, so delegation the user did not ask for multiplies tool
calls and cost. To have the agent delegate, ask for it in the prompt, in `AGENTS.md`, or in `instructions=`.

Only what is bound to the `Agent` carries over to a delegate; capabilities, toolsets, instructions, and model
settings passed to `run()` do not. So bind `Coder` with `Agent(capabilities=[...])`: passing it to `run()`
raises a `UserError` unless you also pass `sub_agents=False`. Disk agent definitions load only with `agent_folders=`. Pass
`sub_agents=False` to drop `delegate_task`, or compose [`SubAgents`](https://pydantic.dev/docs/ai/harness/subagents/) yourself for a different roster,
per-delegate budgets, or a model menu.

Pass `task_control=TaskControl()` to let the agent run delegations as tasks it manages: in the background, steered with
`message_task`, answered when they ask with `ask_parent`, cancelled, and resumed. See
[task control](https://pydantic.dev/docs/ai/harness/subagents/#task-control). It requires `sub_agents=True`.

## Filesystem scope

File tools are scoped to the workspace's working directory by default. For trusted local use,
`Coder(unrestricted_filesystem=True)` sets `FileSystem(root_dir='/',
read_only_patterns=[])`: relative paths still resolve from the working directory, and absolute paths anywhere in
the run's workspace are accepted, such as `/tmp/example.py`. OS permissions and file-change event listeners still apply. This permits
modifying secrets and repository metadata: use it only when you trust the agent and its inputs. Shell commands
were already unrestricted.

## Long-running commands

`shell` is the [`Shell`](https://pydantic.dev/docs/ai/harness/shell/) capability's persistent tool. Foreground waits at most 270 seconds
(or a smaller positive `timeout`) and then returns handles for the same running process; background returns
them immediately. Both end with a PID, an absolute output log path, and an absolute JSON status path (inside the workspace) whose
`exit_code` is `null` while the command runs; foreground puts the last 16,000 bytes of output before them. Commands outlive the agent run, so servers keep running; there
is no completion notification or automatic wake-up after a final response. The Shell page covers the
supervisor, cleanup, and the `CommandStartedEvent`, `CommandOutputEvent`, and `CommandFinishedEvent` progress
events a UI can subscribe to.

The default instructions tell the agent to finish long-running work before replying, polling until it is done or
blocked. Servers the task needs may keep running; it stops the rest. Commands get only the environment
the workspace passes (see [The command environment](#the-command-environment)); host files remain
accessible to commands in a local workspace.

## Instructions

The default instructions are short: match the surrounding code's style, structure, and imports; read
files with `read_file`; confirm each stated requirement and edge case explicitly; check behavior with
heredocs rather than new files; and finish long-running work before replying. Guidance that only helps
on benchmarks is opt-in; see [Benchmarking](#benchmarking).

`autonomy` sets how far the agent works on its own:

| `autonomy` | The agent |
|---|---|
| `'low'` | Proposes a plan and waits for approval before editing. |
| `'medium'` | Works until done, asking when a choice really matters. |
| `'high'` (default) | Works until done, asking only for credentials, approvals, or real ambiguity, and measures results against any numeric target the task states. |
| `'max'` | Never asks: chooses sensible defaults, measures against numeric targets, deletes its scratch files, and treats a stated criterion it cannot meet as a sign it misread the task rather than settling for a partial answer. Use it for runs nobody can answer, such as CI jobs. |

At `'max'`, OpenAI's GPT models (not gpt-oss or the o-series) get three sentences of their own, each sent to models
whose profile sets a flag for the behavior it corrects:

- `reinterprets_malformed_inputs`: refines the misread check. First look for a rule in the task that classifies
  inconsistent inputs, for example as malformed or rejected, and apply it before assuming a misreading.
- `omits_handoff_evidence`: notes and handoffs use headed sections with each decision, the verification commands and
  their results, the remaining risk, and what was left out.
- `ignores_stated_runtime_constraints`: when a task constrains where or how its code will run, such as a restricted
  interpreter or a specific Python version, the agent finds out what's allowed before writing code.

The evidence for them is weak: on Harness-Bench SWE81 with GPT-6.2 Sol at `'max'`, one run each, `Coder` scored 53.2
with the three sentences against 51.0 without them (measured with the classify sentence in place of the shared misread
check; both are sent here), within that benchmark's single-run noise of about 5.6 points. Like the rule against
unrequested delegation (see [Sub-agents](#sub-agents)), each is its own instruction block that follows the model
handling each request: after a fallback with the
[`ModelFallback`](https://pydantic.dev/docs/ai/capabilities/model-fallback/) capability, or a later run on another
model, the new model is sent the instructions it would have had from the start, with or without the sentences. Models
without the flags get only the shared `'max'` guidance. See
[Instructions for specific models](https://pydantic.dev/docs/ai/core-concepts/agent/#model-specific-instructions).

`autonomy` is guidance to the model, not a limit on its tools. Nothing stops the agent from editing
or running commands if it ignores the sentence. To require approval before writes or commands, add
[`Permissions`](https://pydantic.dev/docs/ai/harness/permissions/).

A delegate, whether started by `delegate_task` or used as another agent's sub-agent, was handed its task by its parent,
so, whatever the level, it is told to choose sensible defaults and finish, and to measure results against any numeric
target the task states.

Tool descriptions supply tool usage; `RepoContext` supplies repository instructions and structure.
The instructions also name the workspace's working directory, through [`AnnounceWorkingDirectory`](../announce_working_directory/).
`Coder(instructions='...')` appends project-specific guidance rather than replacing defaults.
Use it for additional policy, such as file-size limits or a preferred verification workflow.

## Tool argument repair

`Coder` composes [`RepairToolArguments`](https://pydantic.dev/docs/ai/harness/repair-tool-arguments/), which uses `json-repair` for malformed JSON before Pydantic AI validates the tool schema.
Valid JSON and already-parsed arguments pass through unchanged. Missing fields and invalid types still
follow normal validation and retry behavior. Repair applies to tools added alongside Coder too.
If the repair parser raises a value or recursion error, original arguments go through normal validation.

Repair is heuristic: malformed input can be ambiguous, and inferred strings may differ from the model's
intent. It does not supply a schema to the repair library or bypass exact edit matching.
Each attempt emits a `repair_tool_arguments` span through `ctx.tracer`, without arguments or file
contents. Other Coder operations rely on core tool spans and on the events its `FileSystem` and `Shell`
capabilities emit.

## Strict tool schemas

`Coder` turns off [strict mode](https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#strict-mode) for its own tools by setting their `strict` to `False`.
Left unset, OpenAI constrains tool-call arguments to the schema whenever it is strict-compatible, and
Gemini 2.5 and newer uses its `VALIDATED` function-calling mode. `Coder` relies on [tool argument
repair](#tool-argument-repair) and validation retries instead, so a malformed or invalid argument is repaired
or corrected from the error message. Anthropic and Bedrock leave strict mode off unless a tool asks
for it, so nothing changes there.

`Coder(strict=True)` forces strict mode on its tools, and `Coder(strict=None)` leaves the choice to the
provider. Tools bound next to `Coder`, and tools that set `strict` themselves, keep their own value.
Gemini's mode is request-wide: while a `Coder` tool has `strict=False`, the whole request stays on
`AUTO`, including tools bound next to `Coder`.

## Prompt caching

`Coder` turns on [prompt caching](https://pydantic.dev/docs/ai/capabilities/caching/) by setting the unified `cache` model setting to `True`. A coding run
sends the same tool definitions and instructions, plus a conversation that only grows, on every request, so
each request can read back the prefix the previous one wrote. See [what `cache=True` does on each
provider](https://pydantic.dev/docs/ai/capabilities/caching/#unified-caching-settings) and [what caching costs](https://pydantic.dev/docs/ai/capabilities/caching/#cost).

A `cache` value set on the model, in the agent's `model_settings`, or by a capability listed before `Coder`
replaces this default, and so do a capability listed after it and the run's own `model_settings`. To keep the
prompt cache for an hour, or to turn it off for one agent:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness.coder import Coder

agent = Agent(
    'anthropic:claude-opus-5-5',
    model_settings={'cache': '1h'},  # or `False`
    capabilities=[LocalWorkspace('.'), Coder()],
)
```

Provider-specific cache settings, such as `anthropic_cache`, take precedence over `cache` as usual.
`Coder(caching=False)` leaves the default out.

## Loops and usage limits

`Coder` bundles two capabilities that keep a long autonomous run from failing badly. Neither makes a model call,
and neither adds anything to a request or changes what the prompt cache sees until it acts, so a run that doesn't
trigger them sends the same requests it would send without them.

- [`DetectLoops`](https://pydantic.dev/docs/ai/harness/detect-loops/) notices when the agent repeats the same tool calls or text without making
  progress, and adds a reminder to the conversation asking the model to change its approach. A false positive
  costs one reminder, not the run.
- [`WrapUpAtLimits`](https://pydantic.dev/docs/ai/harness/wrap-up-at-limits/) makes the run's last request a final answer when a `UsageLimits` limit,
  or the run's `timeout=`, is about to stop the run. That request keeps the tool definitions but lets the model
  call none of them, and asks it to answer with what it has and say what is left unfinished. Without it, the run
  raises `UsageLimitExceeded` and its work is lost. `wrapped_up_by(result.new_messages())` names the limit that
  ended a run early.

Pass your own instance to configure either, or `False` to leave it out, for example when the agent binds its own:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import DetectLoops
from pydantic_ai_harness.coder import Coder

agent = Agent(
    'anthropic:claude-opus-5-5',
    capabilities=[
        LocalWorkspace('.'),
        Coder(detect_loops=DetectLoops(action='error'), wrap_up_at_limits=False),
    ],
)
```

[`ReportRemainingBudget`](https://pydantic.dev/docs/ai/harness/report-remaining-budget/) is not bundled: it adds the remaining budget to every
request, which costs tokens on every step of a run that is nowhere near its limits. Bind it next to `Coder` if
the model should plan around its budget.

## Durable execution

`Coder` works under Temporal, DBOS, and Prefect: attach it next to the workspace and the durability capability, as the [workspace guide](https://pydantic.dev/docs/ai/core-concepts/workspace/#durable-execution) shows with what works on each engine. On Temporal, `delegate_task` delegates to `self` only; see [delegation on Temporal](https://pydantic.dev/docs/ai/capabilities/durable_execution/temporal/#harness-workspace-capabilities).

## Upgrading

`json-repair` moved from the base install to the `coder` and `repair-tool-arguments` extras. If you install plain `pydantic-ai-harness`, importing `Coder` or `coder_agent` raises an `ImportError`: install `pydantic-ai-harness[coder]`, or add `coder` to the extras you already use. If you use `RepairToolArguments` on its own, install `pydantic-ai-harness[repair-tool-arguments]`.

Pillow is now in the `coder` extra too, because `Coder` downscales the images `read_file` returns. After an upgrade of `pydantic-ai-harness` alone that does not re-resolve its extras, constructing `Coder` or loading `coder_agent` raises an `ImportError`: reinstall `pydantic-ai-harness[coder]`, install `pillow`, or pass `Coder(max_image_side=None)` to keep full-size images.

`Coder` now loads the repository's instruction files from the repository root (the nearest directory with a `.git` entry) down to the working directory at run start, one per directory with `AGENTS.md` ahead of `CLAUDE.md`, and inlines a subdirectory's instruction file the first time the agent reads, lists, writes or edits something under it, up to 32,000 characters per conversation. Its bundled `RepoContext` is now `RepoContext(walk_up='repo_root')`. This adds workspace `exists` and `stat` calls at run start, so Temporal and DBOS runs started before the upgrade no longer replay: let them finish or version the deployment first. To get close to the old behavior, pass `Coder(repo_context=RepoContext(filenames=('CLAUDE.md', 'AGENTS.md'), nested_traversal=False))`. It only approximates it: a directory holding both files now loads only `CLAUDE.md`, where it used to load both.

`Coder`'s instructions name the working directory in one line (The working directory is `/repo`.), from [`AnnounceWorkingDirectory`](../announce_working_directory/), in place of the line that also said where commands start and which paths the file tools accept. It is there with `repo_context=False` too, so a lazily created sandbox is now created before the first request (outside durable execution; durable runs already did this).

`Coder`'s default instructions no longer ask for self-contained deliverables checked from a clean directory, or for a solution that uses every field of the provided data. Bind `BenchmarkInstructions()` next to `Coder` to keep them (see [Benchmarking](#benchmarking)).

`Coder` now turns on prompt caching; pass `caching=False` or set `cache` yourself to keep the old behavior (see [Prompt caching](#prompt-caching)).

`Coder` now bundles `DetectLoops` and `WrapUpAtLimits`: a run that repeats itself gets a reminder to change its approach, and a run that reaches a usage limit ends with a final answer instead of raising `UsageLimitExceeded`. Pass `detect_loops=False` and `wrap_up_at_limits=False` to keep the old behavior (see [Loops and usage limits](#loops-and-usage-limits)).

`Coder` now turns off strict mode for its own tools; pass `strict=None` to keep the provider's default (see [Strict tool schemas](#strict-tool-schemas)).

This release makes the workspace the single place that decides where an agent works. Removed arguments are still accepted, emit a `HarnessDeprecationWarning` naming the fix, and are ignored.

- **Attach a workspace.** `Coder`, `FileSystem`, `Shell`, `RepoContext`, and `Macroscope` fail at run start without one, as do `Skills`, `PydanticAIDocs` (with a local checkout), and `ToolOutputLimits` (when it can spill) unless given their own `workspace=` or store. Add `LocalWorkspace('.')` to the agent's capabilities, as in [Usage](#usage).
- **Set the directory on the workspace.** `Coder('dir')`, `Shell(cwd=)`, `FileSystem(cwd=)`, `Macroscope(cwd=)`, and `RepoContext(workspace_dir=)` are ignored; use `LocalWorkspace('./dir')`.
- **Pass the command environment.** Commands used to inherit your whole environment (`Coder` removed LLM API keys from it). Now they get only your `PATH`, `HOME`, `LANG`, `LC_ALL` and `LC_CTYPE`, plus the workspace's `env` and `Shell(env=)`. Pass what they need, such as an SSH agent socket, a `gh` token or proxy settings, with `LocalWorkspace('.', env={...})` (see [The command environment](#the-command-environment)).
- **`denied_env_patterns` does not filter `LocalWorkspace(env=)`.** It only drops names from `Shell(env=)`, so don't pass all of `os.environ` to the workspace.
- **`FileSystem(root_dir=)`** defaults to the working directory and resolves relative values from it. It must contain the working directory, symlinks that lead outside it are refused, and `root_dir='/'` turns the checks off.
- **Harness files moved into the working directory.** Tool-output spills and Shell background-job files are under `.pydantic-ai-harness/` (git-ignored) instead of `$TMPDIR`. Spills in `.pydantic-ai-harness/tool-output/` are never pruned; delete the directory when you no longer need them. `ToolOutputLimits(store=LocalFileOverflowStore())` keeps spills in a temp directory on this machine, without a workspace.
- **Background commands outlive the run.** `start_command` jobs are no longer killed when the run ends, so a later run in the conversation can check them; stop them with `stop_command` or your own cleanup.
- **On Windows, attach `WindowsWorkspace('.')`.** `LocalWorkspace` needs a POSIX host. `WindowsWorkspace`, like it, gives the agent unrestricted host access, here through PowerShell. `shell` runs PowerShell there, and stops a job with the `stop.ps1` its result names; `grep` and `list_files` read the files when `rg` is missing. `Shell` does not offer `run_command` there, and `max_file_bytes` needs a POSIX workspace.
- **Skills** are read from the workspace at run start and loaded as deferred capabilities. [`Skills(workspace=LocalWorkspaceBackend('/app'))`](https://pydantic.dev/docs/ai/harness/skills/) reads them from somewhere else.
- **[`Researcher`](https://pydantic.dev/docs/ai/harness/researcher/)** spills oversized tool results to the workspace instead of `$TMPDIR`, so it needs one too. A web-only agent can keep the old behaviour with `Researcher(store=LocalFileOverflowStore())`.
- **Sub-agent definitions** are read from the workspace at run start, and `~/.agents/agents/` is no longer read. [`SubAgents(workspace=LocalWorkspaceBackend('/app'))`](https://pydantic.dev/docs/ai/harness/subagents/) reads them from somewhere else.
- **[Memory's `FileMemoryStore`](https://pydantic.dev/docs/ai/harness/memory/)** keeps its files in the workspace, and receipts in `.memory-operations.json` replace its SQLite journal. `FileMemoryStore('.', workspace=LocalWorkspaceBackend('/path'))` keeps them on this machine.
- **Capability Creation** runs only when the workspace is a writable `LocalWorkspace`.
- **Durable runs in flight.** Adding a workspace changes what a durable run records at its start, so Temporal and DBOS runs started before the change no longer replay. Let them finish or version the deployment first; see the workspace guide's [Durable execution](https://pydantic.dev/docs/ai/core-concepts/workspace/#durable-execution) section.

When retaining `result.workspace` after a run with a provider backend that exposes `aclose()`, finish using it and call `await result.workspace.backend.aclose()` to release its client session. This closes the client, not necessarily the sandbox; follow that provider's deletion API for owned sandboxes.

Sandbox refs identify existing environments; provider-specific cleanup should use an ID-only delete API for refs your application owns (where that provider offers one). Do not create or attach a backend merely to delete a sandbox. Directory upload and preview URLs depend on the provider SDK.

With a remote sandbox such as `ModalSandbox(working_dir='/workspace')`, `Coder` names the working directory and loads repo instructions at run start, which creates the sandbox before the model's first request. A new sandbox creates its `working_dir` for you.

## Benchmarking

A benchmark verifier grades only the files a task asked for, in a clean directory, and benchmark data
is built so that every field matters. Neither holds for everyday work in a project, so `Coder` leaves
that guidance out. Benchmark runs opt in by binding `BenchmarkInstructions` next to `Coder`:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness.coder import BenchmarkInstructions, Coder

agent = Agent(
    'anthropic:claude-opus-5-5',
    capabilities=[LocalWorkspace('.'), Coder(), BenchmarkInstructions()],
)
```

It tells the agent to make deliverables self-contained and check them from a clean directory, and to use
every field the provided data supplies. `delegate_task`'s `self` delegate re-runs the same agent, so it
gets this guidance too. It adds no spans of its own; on an instrumented run, the guidance appears with the
other instructions. Record whether a run used `BenchmarkInstructions` with its score.

See the [Terminal-Bench 2.1 playbook](TERMINAL_BENCH.md) for running Coder
inside Harbor, pinning the adapter and harness, and inspecting trial results.

See the [source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/coder/).

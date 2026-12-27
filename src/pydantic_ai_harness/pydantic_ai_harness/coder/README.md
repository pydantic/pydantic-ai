# Coder

`Coder` gives a Pydantic AI agent tools and guidance for investigating, editing, and testing a codebase.
It works in the run's workspace, on this machine or in a sandbox. It is a regular combined capability made from [`FileSystem`](https://pydantic.dev/docs/ai/harness/filesystem/), [`Shell`](https://pydantic.dev/docs/ai/harness/shell/), [`RepoContext`](https://pydantic.dev/docs/ai/harness/repo-context/), [`Skills`](https://pydantic.dev/docs/ai/harness/skills/), [`SubAgents`](https://pydantic.dev/docs/ai/harness/subagents/), and the [context management](https://pydantic.dev/docs/ai/harness/compaction/) capabilities, so you can use it whole or take it apart. [Build your own coding agent in Python](https://pydantic.dev/docs/ai/guides/build-your-own-coding-agent/) takes it apart step by step and runs the result in a terminal, an editor, a web UI, and CI.

> [!WARNING]
> **`LocalWorkspace(root)` does not confine `Coder`'s shell.** With `capabilities=[LocalWorkspace(root), Coder()]`, only `Coder`'s file tools (`read_file`, `write_file`, `edit_file`, `list_files`, `grep`) stay inside `root` (unless you pass `unrestricted_filesystem=True`). The `shell` tool is not confined to `root`: commands run unrestricted on your machine as you and can reach paths outside it. When you need confinement, use a [sandbox workspace](https://pydantic.dev/docs/ai/core-concepts/workspace/#supported-workspaces) for isolation, add [`Permissions`](https://pydantic.dev/docs/ai/harness/permissions/) to require approval or rules for `shell` calls, or compose [`FileSystem`](https://pydantic.dev/docs/ai/harness/filesystem/) without [`Shell`](https://pydantic.dev/docs/ai/harness/shell/) to limit the agent to file tools scoped to `root`.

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

Install the Coder extra. It includes `json-repair`, which `RepairToolArguments` needs, ripgrep (`rg`, where PyPI has a wheel), which backs the `list_files` and `grep` tools, and Pillow, which downscales large images `read_file` returns. Without the extra, importing `Coder` raises an `ImportError` naming it, and without Pillow, constructing `Coder` does, unless you pass `max_image_side=None`:

uv:

```bash
uv add "pydantic-ai-harness[coder]"
```

pip:

```bash
pip install "pydantic-ai-harness[coder]"
```

The extra installs `ripgrep==14.1.0` where PyPI has a wheel for it: Linux, macOS and Windows, on the CPU architectures PyPI ships wheels for. The exception is musl Linux, such as Alpine, on `ppc64le` or `s390x`: PyPI has wheels for glibc only, a dependency marker cannot tell the two apart, and the install builds `ripgrep` from source. On other platforms, such as the BSDs, Android and Windows on ARM64, `Coder` uses the `rg` on `PATH`, or a slower POSIX command without one, which rejects some regex syntax that needs `rg`.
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

`Coder(working_dir='.')` is shorthand for the same, without a separate `LocalWorkspace`. To use a sandbox
or set the workspace's `env`, `read_only` or `authority`, attach the workspace capability instead: a run that has
another workspace as well as `working_dir` fails at its start.

File tools stay inside the workspace's working directory (unless you pass `unrestricted_filesystem=True`), while `shell` commands only start there and run unrestricted on the host. To isolate the agent instead, swap `LocalWorkspace` for a [sandbox workspace](https://pydantic.dev/docs/ai/core-concepts/workspace/#supported-workspaces) (such as Modal, E2B, Render, Sprites, Daytona, boxd, or Bedrock AgentCore); the rest of the code stays the same.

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

### Search in a sandbox

The Coder extra installs `rg`, where PyPI has a wheel, on the agent host, not in a sandbox image, so install `rg` and `git` in the image for fast search. Prefer the file tools (`grep`, `list_files`, `read_file`) to sending whole files through shell `cat`.

In a workspace without `rg`, `grep` and `list_files` fall back to `git`, `grep`, and `find` where the workspace can run commands, and to a bounded file walk on filesystem-only workspaces. The fallback applies `.gitignore` only when `git` is available, and doesn't support rg-specific regex features. Searches report when output was capped rather than presenting partial results as complete.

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

When you keep `result.workspace` after a run on a sandbox backend that has `aclose()`, call `await result.workspace.backend.aclose()` when you're done with it to release its client session. This closes the client, not necessarily the sandbox; use the provider's deletion API for sandboxes you own.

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
   instructions is replaced by a pointer to the file.
   Pass your own `RepoContext` as `repo_context=` to use it in this one's place, or `repo_context=False` to leave
   it out when the agent already binds its own `RepoContext`, so the
   instruction files are not loaded twice.
   `Coder`'s guidance keeps its sentences about instruction files at every workspace authority. When the workspace's
   authority keeps instruction files out of the instructions (below `'operator'`, or with an `authority` mapping entry
   at another level), a note follows the guidance saying so, as the block `capability:coder_instructions:instruction_files`.
   A change of authority between runs of one conversation appends the new note, or its withdrawal, to the history as an
   `InstructionDeltaPart` instead of rewriting the instructions. [`RepoContext`](https://pydantic.dev/docs/ai/harness/repo-context/)
   describes which files each authority loads.
5. [`Skills`](https://pydantic.dev/docs/ai/harness/skills/)`('.agents/skills', '.claude/skills')`, offering the Agent Skills the project ships. Only the
   workspace's project folders in its working directory are read, so personal folders such as `~/.agents/skills` are
   not; a missing folder is skipped, and when both define a name, `.agents` wins. Bundled-discovery limits
   apply, and none applies to a `Skills` passed as
   `skills=`, which reads what it names without them: a library or `SKILL.md` that
   resolves outside the working directory is skipped (a `.claude/skills` symlinked
   to a shared checkout elsewhere is skipped too; pass it as `skills=` instead). One load looks at no more than
   100 skill directories and reads no more than 8 MiB of `SKILL.md` files, each at most 1 MiB with at most 64 KiB of
   frontmatter; the rest are skipped with a warning. A backend that reports no size reads a file before it can tell,
   so an oversized one is read once, counted, then skipped. An explicit `Skills` with the same capability ID replaces the
   bundled one. For a separate ID, pass `skills=False` to avoid overlapping discovery. Each skill's authority comes from
   its `SKILL.md` in the workspace, so a skill below `'operator'` is offered as data through `list_skills` and
   `load_skill` instead of the catalog the model reads as your instructions. A skill at `'user'` is also listed in the
   conversation, and its instructions arrive as framed data
   ([Skills from the user's files](https://pydantic.dev/docs/ai/harness/skills/#skills-from-the-users-files)). Pass your own `Skills` as `skills=` to use it
   in this one's place, such as to add personal folders by absolute path (`~` is not expanded; for a local workspace,
   `str(Path.home() / '.agents/skills')`), or `skills=False` to leave it out.
6. [`SubAgents`](https://pydantic.dev/docs/ai/harness/subagents/)`(include_self=True)`, so the agent can hand a self-contained
   sub-task to a fresh run of itself (see below). Pass your own `SubAgents` as `sub_agents=` to use it in this
   one's place while keeping `Coder`'s delegation guidance and tool settings, or `sub_agents=False` to leave it out.
   Pass `agent_folders=` (same values as `SubAgents`) to also load disk-defined agents; it defaults to `None`.

Then capabilities that shape the run without adding tools:

7. A private [`CompactionThreshold`](https://pydantic.dev/docs/ai/capabilities/compaction/#compacting-past-a-size-threshold)
   at 70% of the model's context window, or of 200,000 tokens when the model's window is unknown, and
   [`ClearToolResults`](https://pydantic.dev/docs/ai/harness/compaction/)`(min_clear_fraction=0.25)`, the only capability that serves that threshold.

   It waits until clearing old results frees at least a quarter of the history's estimated tokens, so it doesn't
   rewrite the prompt cache for a few results. Past 90% of the window it clears whatever it can, using
   200,000 tokens when the model's window is unknown, as the threshold does. With `Coder` alone, it also serves
   every other compaction request: another threshold's, a manual compaction such as a `/compact` command, and one
   the model asks for.

   When you bind another compaction strategy next to `Coder`, such as a summarizer with a threshold of its own,
   that strategy takes over those other requests and keeps its own threshold. A deferred strategy takes over once
   it's loaded. `ClearToolResults` still clears at its own threshold and when a request overflowed the model's
   context window.

   Order decides what happens when that strategy declines. Listed after `Coder`, it gets the request and
   `ClearToolResults` doesn't clear in its place. Listed before `Coder`, it's asked first and `ClearToolResults`
   clears where it declines. On the `fallback` of a threshold scoped to another strategy that declined,
   `ClearToolResults` clears unless a strategy outside that threshold's scope is listed after `Coder`.
8. A private [`ToolOutputLimits`](https://pydantic.dev/docs/ai/harness/tool-output-limits/) specialization that spills any tool result over 64,000 characters
   to a file in the run's workspace, under `.pydantic-ai-harness/tool-output/`. The model gets a marker naming the
   file and a preview of its start and end, and reads the rest with `read_file` and searches it with `grep`; the marker
   names `read_file` as it is called in the run, prefixed or renamed. The history keeps only the marker, so a run
   continued from stored history reads the same file while the workspace keeps it. If the file can't be written, as in a
   read-only workspace, a warning is emitted and the result is truncated to 64,000 characters instead. It adds no
   `read_tool_result` or `grep_tool_result` tool. Its stable ID, `coder_tool_output_limits`, lets durability
   capabilities bind its inherited operations without colliding with a separately configured `ToolOutputLimits`.
   Under one, the file is written in a durable operation, so a replay reuses the recorded path instead of writing again.
9. [`RepairToolArguments`](https://pydantic.dev/docs/ai/harness/repair-tool-arguments/) repairs malformed JSON tool arguments before normal validation (see below).
10. Once a tool's retries run out while it executes, its last error goes back to the model as a failed tool result
   with a prompt to try a different approach, rather than ending the run. This covers every tool, `delegate_task`
   included, so consecutive delegate failures do not abort the parent. Running out on argument validation
   (see item 9) still ends the run, and usage limits still bound a model that never changes course.
11. [`DetectLoops`](https://pydantic.dev/docs/ai/harness/detect-loops/)`(repeated_call_threshold=None)`, which asks the model to change its approach when it
   repeats the same calls with unchanged results or repeats text without progress (see
   [Loops and usage limits](#loops-and-usage-limits)). It runs outermost, so it comes first in `Coder().capabilities`.
   Pass `detect_loops=False` to leave it out, or your own `DetectLoops` to use it in its place.
12. [`WrapUpAtLimits`](https://pydantic.dev/docs/ai/harness/wrap-up-at-limits/)`()`, which makes the last request a usage limit allows give a final answer
   instead of the run raising `UsageLimitExceeded` (see [Loops and usage limits](#loops-and-usage-limits)). A
   `delegate_task` child shares the parent's budget and can still spend that last request on its own answer, causing
   the parent to raise. It runs inside compactions that make model requests, such as
   `SummarizingCompaction`, wherever they are listed, so it counts what they spent. Pass `wrap_up_at_limits=False` to
   leave it out, or your own `WrapUpAtLimits` to use it in its place.
13. Prompt caching, the same as [`Caching()`](https://pydantic.dev/docs/ai/capabilities/caching/) unless the model, the agent, or a capability listed before
   `Coder` already sets `cache` (see below). Pass `caching=False` to leave it out.
14. Strict mode off for `Coder`'s own tools (see below). Pass `strict=None` to leave it out.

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
tool-output limit, over which a result is spilled to a file the marker names (see item 7). A truncation marker
means more output was omitted, so narrow the search rather than assuming it was complete. A `read_file` window stays under the output limit, so paging by `offset` never skips lines. Use `shell` for `mkdir`, `find`, process inspection, and `kill`. File writes
keep the standalone filesystem's read-only path rules (`.git`, `.env`, keys, and secrets); shell can bypass
these rules. Coder does not include planning or the `run_command` family.

## Sub-agents

With `sub_agents=True` (the default), `Coder` adds [`SubAgents`](https://pydantic.dev/docs/ai/harness/subagents/)`(include_self=True)`,
which gives the agent `delegate_task` and one delegate, `self`: a fresh run of the same agent `Coder` is bound
to. The delegate starts without this conversation, so the agent passes it everything it needs, and it has
everything the agent has: the same model, workspace, instructions, and capabilities, including an approval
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
`sub_agents=False` to drop `delegate_task`, or pass your own [`SubAgents`](https://pydantic.dev/docs/ai/harness/subagents/) as `sub_agents=` for a different roster,
per-delegate budgets, or a model menu while keeping `Coder`'s delegation guidance.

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
supervisor, cleanup, and the `CommandStartedEvent`, `CommandOutputEvent`, `CommandProgressEvent`, and
`CommandFinishedEvent` progress events a UI can subscribe to.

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

Like the rule against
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

- [`DetectLoops`](https://pydantic.dev/docs/ai/harness/detect-loops/) notices when the agent repeats the same tool calls without changing results or
  repeats text without making progress, and adds a reminder to the conversation asking the model to change its
  approach. `Coder` sets `repeated_call_threshold=None` so edit-then-rerun test cycles don't false-positive while
  `repeated_result` still catches stalled calls. A false positive costs one reminder, not the run.
- [`WrapUpAtLimits`](https://pydantic.dev/docs/ai/harness/wrap-up-at-limits/) makes the run's last request a final answer when a `UsageLimits` limit,
  or the run's `timeout=`, is about to stop the run. That request keeps the tool definitions but lets the model
  call none of them, and asks it to answer with what it has and say what is left unfinished. Without it, the run
  raises `UsageLimitExceeded` and its work is lost. `wrapped_up_by(result.new_messages())` names the limit that
  ended a run early. Because `Coder`'s `delegate_task` child shares the parent's usage budget, reaching a limit
  inside a delegation still raises `UsageLimitExceeded` on the parent once the child spends the last request.

Pass your own instance to configure either, or `False` to leave it out. `WrapUpAtLimits` has a default `id`, so a
second `WrapUpAtLimits()` listed after `Coder` [combines into one](https://pydantic.dev/docs/ai/harness/wrap-up-at-limits/#usage) at the later position
(keeping the later custom `prompt` and the larger `timeout_margin`; pass `Coder(wrap_up_at_limits=...)` or
`wrap_up_at_limits=False` to turn off timeout wrap-up with `timeout_margin=None`). `WrapUpAtLimits` runs inside
the compactions that can make model requests (`SummarizingCompaction`, `RelevanceCompaction`, `TieredCompaction`,
`FallbackCompaction`, `ResetCompaction` and `CompactOnRequest`), wherever they are listed, so a summary they spend is counted before it
decides:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import DetectLoops
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.compaction import SummarizingCompaction

agent = Agent(
    'anthropic:claude-opus-5-5',
    capabilities=[
        LocalWorkspace('.'),
        Coder(detect_loops=DetectLoops(action='error')),
        SummarizingCompaction(),
    ],
)
```

[`ReportRemainingBudget`](https://pydantic.dev/docs/ai/harness/report-remaining-budget/) is not bundled: it adds the remaining budget to every
request, which costs tokens on every step of a run that is nowhere near its limits. Bind it next to `Coder` if
the model should plan around its budget.

## How Pax configures `Coder`

[Pax](https://pydantic.dev/docs/ai/pax/) builds this `Coder` with other settings and binds more next to it. These stay Pax's choices, not
`Coder` defaults:

| | `Coder()` | Pax | Why `Coder` differs |
|---|---|---|---|
| Compaction | `ClearToolResults(min_clear_fraction=0.25)`, at 70% of the window | adds `FallbackCompaction` over `SummarizingCompaction` then `SlidingWindowCompaction`, at 85% of the window | Summaries are model requests a library shouldn't spend unasked. |
| `unrestricted_filesystem` | `False` | `True` | Pax runs on your machine for you; `Coder` also runs in sandboxes and servers. |
| `agent_folders` | `None` | `agents`, in the project's and your home's `.agents`, `.claude` and `.codex` | Delegates a repository defines load only when you opt in. |
| `task_control` | `None` | `TaskControl()` | Background tasks add tools and need a host to steer them. |
| `DetectLoops` | `DetectLoops(repeated_call_threshold=None)` | `Coder(detect_loops=False)`, plus `DetectLoops(action='nudge', stream_channels=('thinking',))` from its `detect_loops` plugin | Rerunning tests after an edit repeats a call without looping, so `Coder` flags only calls whose results don't change. |
| Strict mode | off for `Coder`'s tools | off for every tool and output tool that leaves it unset | `Coder` leaves tools bound next to it alone. |

To compact like Pax, bind the chain next to `Coder`, before or after it. Only `Coder`'s `ClearToolResults` serves its private 70% threshold, and the chain gets the 85% threshold first either way, so it compacts there even while `Coder` has old tool results to clear. Listed before `Coder`, as here, the chain also gets old tool results cleared where it declines:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import CompactionThreshold, LocalWorkspace
from pydantic_ai.exceptions import (
    FallbackExceptionGroup,
    ModelAPIError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.compaction import FallbackCompaction, SlidingWindowCompaction, SummarizingCompaction

agent = Agent(
    'anthropic:claude-opus-5-5',
    capabilities=[
        LocalWorkspace('.'),
        CompactionThreshold(fraction=0.85),
        FallbackCompaction(
            fallback_chain=[
                SummarizingCompaction(keep_tokens=50_000),
                SlidingWindowCompaction(keep_tokens=50_000),
            ],
            fallback_on=(ModelAPIError, FallbackExceptionGroup, UsageLimitExceeded, UnexpectedModelBehavior),
        ),
        Coder(),
    ],
)
```

## Agent spec (YAML/JSON)

`Coder` works with Pydantic AI's
[agent spec](https://pydantic.dev/docs/ai/core-concepts/agent-spec/). List a workspace capability next to it, as `Coder` needs one:

```yaml
# agent.yaml
model: anthropic:claude-opus-5-5
capabilities:
  - LocalWorkspace: .
  - Coder:
      autonomy: high
      sub_agents: false
```

```python
from pydantic_ai import Agent

from pydantic_ai_harness import Coder

agent = Agent.from_file('agent.yaml', custom_capability_types=[Coder])
```

A spec sets the same options as the constructor, but turns each bundled part (`repo_context`, `sub_agents`, `detect_loops`, `wrap_up_at_limits`) only on or off: a configured part, or a `task_control`, needs the constructor.

## Durable execution

`Coder` works under Temporal, DBOS, and Prefect: attach it next to the workspace and the durability capability, as the [workspace guide](https://pydantic.dev/docs/ai/core-concepts/workspace/#durable-execution) shows with what works on each engine. On Temporal, `delegate_task` delegates to `self` only; see [delegation on Temporal](https://pydantic.dev/docs/ai/harness/temporal/#harness-workspace-capabilities).

## Upgrading

Recent releases changed these `Coder` defaults and harness-wide conventions. Migration notes for other capabilities are in the release notes.

- **Keyword-only constructors.** Harness capability constructors take only their subject positionally; pass every other argument by keyword. A `@dataclass` subclass that adds non-`KW_ONLY` fields places those fields positionally ahead of the parent's keyword-only fields immediately; add `_: KW_ONLY` before subclass fields to keep them keyword-only too.
- **Extras.** `json-repair` and Pillow moved into the `coder` extra. Without `json-repair`, importing `Coder` raises an `ImportError`; without Pillow, constructing `Coder` raises one. Install `pydantic-ai-harness[coder]`, or pass `Coder(max_image_side=None)` to skip Pillow and keep full-size images.
- **Workspace.** `Coder` fails at run start without a workspace: add `LocalWorkspace('.')`, or `WindowsWorkspace('.')` on Windows, as in [Usage](#usage). `Coder('dir')` is removed; use `LocalWorkspace('./dir')`.
- **Command environment.** Commands get only your `PATH`, `HOME`, `LANG`, `LC_ALL` and `LC_CTYPE`, plus the workspace's `env`. Pass what they need with `LocalWorkspace('.', env={...})` (see [The command environment](#the-command-environment)). `denied_env_patterns` doesn't filter `LocalWorkspace(env=)`, so don't pass all of `os.environ` to the workspace.
- **Repository instructions.** The bundled `RepoContext` is `RepoContext(walk_up='repo_root')`: it loads instruction files from the repository root down to the working directory, and a subdirectory's file the first time the agent works under it. To get close to the old behavior, pass `Coder(repo_context=RepoContext(filenames=('CLAUDE.md', 'AGENTS.md'), nested_traversal=False))`.
- **Working directory.** The instructions name the working directory through [`AnnounceWorkingDirectory`](../announce_working_directory/), which creates the sandbox before the model's first request.
- **Benchmark guidance.** Instructions about self-contained deliverables and using every field of the provided data moved to `BenchmarkInstructions()` (see [Benchmarking](#benchmarking)).
- **Workspace skills.** `Coder` loads the Agent Skills in the workspace's `.agents/skills` and `.claude/skills` by default, where it loaded none before, so a project's skills reach the agent without any setup. Each skill's authority follows its `SKILL.md` in the workspace, so one below `'operator'` is offered as data, not in the operator's catalog. To keep the old behavior, pass `Coder(skills=False)`, or `Coder(skills=Skills(...))` to choose the folders.
- **Prompt caching** is on; pass `caching=False` or set `cache` yourself to turn it off (see [Prompt caching](#prompt-caching)).
- **Loops and usage limits.** `Coder` bundles `DetectLoops(repeated_call_threshold=None)` and `WrapUpAtLimits()`: a run that repeats itself gets a reminder to change its approach, and a run that reaches a usage limit ends with a final answer instead of raising `UsageLimitExceeded` (unless a `delegate_task` child spends the last request from the shared budget). Pass `detect_loops=False` and `wrap_up_at_limits=False` to keep the old behavior (see [Loops and usage limits](#loops-and-usage-limits)). If you already bind `DetectLoops` next to `Coder`, move your instance into `Coder(detect_loops=...)` or pass `detect_loops=False` so both copies don't run and enqueue duplicate reminders. Two `WrapUpAtLimits` on one agent [combine into one](https://pydantic.dev/docs/ai/harness/wrap-up-at-limits/#usage) at the later position (keeping the later custom `prompt` and the larger `timeout_margin`); pass `Coder(wrap_up_at_limits=...)` or `wrap_up_at_limits=False` if you set `timeout_margin=None`, since combining with `Coder`'s default `0.0` keeps timeout wrap-up on.
- **Strict mode** is off for `Coder`'s tools; pass `strict=None` to keep the provider's default (see [Strict tool schemas](#strict-tool-schemas)).
- **Large tool results.** A tool result over 64,000 characters is written to `.pydantic-ai-harness/tool-output/` in the workspace instead of being truncated, and the model gets the file's path and a preview (see [Composition](#composition)). Nothing prunes these files: delete the directory when you no longer need them. Under a durable engine, writing that file is a durable operation. A run in flight across the upgrade that had already returned such a result recorded no operation for it, so it fails to replay on Temporal, DBOS and the other journaling engines, and Prefect runs the model request after it again: let in-flight runs finish or version the deployment first.
- **Durable runs in flight.** The workspace and repository-instruction changes alter what a durable run records at its start, so Temporal and DBOS runs started before the upgrade no longer replay. A Temporal, DBOS or Absurd run recorded before the workspace skills replays without them; on Prefect, Azure Durable Task, Hatchet, AWS Lambda and pgtask, which can't tell such a run apart yet, it doesn't replay. A `Coder` that a capability function or `DynamicCapability` returns isn't covered: pass it `skills=False` until in-flight runs finish. Bundling `DetectLoops` and `WrapUpAtLimits` also runs their hooks during Temporal, DBOS, and Prefect replay, which can enqueue a nudge or wrap-up prompt that an earlier run never sent. Let in-flight runs finish, version the deployment, or pass `Coder(skills=False)` first; see the workspace guide's [Durable execution](https://pydantic.dev/docs/ai/core-concepts/workspace/#durable-execution) section.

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

## Telemetry

`Coder` emits no spans of its own. The capabilities it bundles record theirs: see the Telemetry sections of [FileSystem](https://pydantic.dev/docs/ai/harness/filesystem/#telemetry), [Shell](https://pydantic.dev/docs/ai/harness/shell/#telemetry), [Repo Context](https://pydantic.dev/docs/ai/harness/repo-context/#telemetry), [Sub-agents](https://pydantic.dev/docs/ai/harness/subagents/), [Tool Output Limits](https://pydantic.dev/docs/ai/harness/tool-output-limits/), and [Repair Tool Arguments](https://pydantic.dev/docs/ai/harness/repair-tool-arguments/#telemetry). Its own work is a retry guard that turns an exhausted retry budget into a failed tool call with steering, which shows in core's tool spans, and a `UserWarning` when it is used with a `FallbackModel`.

`BenchmarkInstructions` adds no spans either: on an instrumented run its guidance appears with the other instructions.

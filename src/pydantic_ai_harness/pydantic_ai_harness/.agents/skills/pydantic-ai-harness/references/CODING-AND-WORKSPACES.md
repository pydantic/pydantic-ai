# Coding Agents and Workspaces

Harness capabilities that touch files or run commands (`Coder`, `FileSystem`, `Shell`, `RepoContext`,
`Macroscope`) act in the run's **workspace**, never on a path they pick themselves. Attach the
workspace as its own capability: `LocalWorkspace` for this machine, or `ModalSandbox` / `E2BSandbox` /
`RenderSandbox` / `Agent37Sandbox` / `SpritesSandbox` / `DaytonaSandbox` / `BoxdSandbox` / `BedrockAgentCoreSandbox` / `AzureContainerAppsSandbox` for an isolated cloud machine, `KubernetesSandbox` for a pod on your own cluster, or `SmolSandbox` / `BoxLiteSandbox` for a microVM on this machine, or `DockerContainer` for a container on this machine (it shares your kernel, so it is not a security boundary), or `OpenSandbox` for a sandbox on your own OpenSandbox server. Core workspace semantics (refs, `workspace=`
precedence, `ReadOnlyWorkspace`, continuing from message history) are in the
`building-pydantic-ai-agents` skill's WORKSPACES.md reference; this file covers the harness side.

## Which one do I want?

| Need | Use |
| --- | --- |
| General coding agent: investigate, edit, test, delegate | `Coder()` + a workspace |
| Narrower agent: file tools and/or commands with policy (allowlists, patterns, read-only) | `FileSystem()` and/or `Shell()` + a workspace |
| Files and commands start in a specific directory | `FileSystem` / `Shell` / `Coder(working_dir='./repo')`, `LocalWorkspace('./repo')` (for `env`, `read_only`, `authority`), or `working_dir=` on a sandbox |
| Untrusted model or repo, or no access to this machine | Swap `LocalWorkspace` for `ModalSandbox()` / `E2BSandbox()` / `RenderSandbox()` / `SpritesSandbox()` / `DaytonaSandbox()` / `BoxdSandbox()` / `BedrockAgentCoreSandbox()`; tool capabilities stay the same. For a repo the operator didn't write, add `authority='none'` (every sandbox and `SSHWorkspace` takes `authority`, a level or a mapping of paths to levels, like `LocalWorkspace`) |
| Isolation without a cloud account | `SmolSandbox()`: a smolvm microVM on this machine (macOS Apple silicon, Linux x86_64/aarch64 with KVM) |
| Local microVM with an egress allow-list, or host mounts/ports/secrets | `BoxLiteSandbox(allow_internet_access=True, allowed_hosts=[...])`: a BoxLite micro-VM; `box_options` passes other `boxlite.BoxOptions` |
| A disposable environment on this machine with Docker or Podman, not a security boundary | `DockerContainer(image='python:3.13-slim')`: a local container on your kernel |
| A desktop the agent sees and controls | `DockerContainer(desktop=True)` + `ComputerUse()`: a local container with a display. `desktop=True` also works on `SmolSandbox` and `BoxLiteSandbox` (local micro-VMs, with `allow_internet_access=True`), on `BoxdSandbox`, `DaytonaSandbox`, `E2BSandbox`, `ModalSandbox`, `RenderSandbox` and `SpritesSandbox` in the cloud, on `OpenSandbox(image=...)` self-hosted, and on `KubernetesSandbox(warm_pool=...)` on your cluster |
| Sandboxes on your own server, on Docker or Kubernetes | `OpenSandbox(image='python:3.13-slim')`: an [OpenSandbox](https://open-sandbox.ai) sandbox |
| Work on another machine you can `ssh` to | `SSHWorkspace('user@host', working_dir=...)`; wrap it in `BubblewrappedWorkspace(...)` to confine its commands to the working directory on that host |
| Only your own tools use `ctx.workspace` | A workspace capability alone |

Workspace capabilities (`LocalWorkspace` and the sandboxes) register **no tools**. `allowed_commands`,
`root_dir`, and patterns are guardrails against accidents, not isolation.

## Attach a workspace, or the run fails

```python
from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError

from pydantic_ai_harness import Shell

agent = Agent('test', capabilities=[Shell()])  # no workspace attached
try:
    agent.run_sync('List the files.')
except UserError as e:
    print(str(e).split('.')[0])
    #> `Shell` needs a workspace, but none is attached to this run
```

- Pass `working_dir='.'` to `FileSystem`, `Shell` or `Coder`, add `LocalWorkspace('.')` (from
  `pydantic_ai.capabilities`; `- LocalWorkspace: .` in an agent spec) or a sandbox capability, or pass
  `workspace=` to `run()`. `working_dir=` with any other workspace fails the run at its start, whatever the order.
- Set the directory with `working_dir=` or **on the workspace**: `LocalWorkspace('./repo')`. `Coder('dir')`, `Shell(cwd=)`,
  `FileSystem(cwd=)`, `Macroscope(cwd=)`, `RepoContext(workspace_dir=)` are removed.
- `LocalWorkspace` needs a POSIX host and is not a sandbox.
  Commands inherit only `PATH`, `HOME`, `LANG`, `LC_ALL`, `LC_CTYPE`; pass the rest with
  `LocalWorkspace('.', env={'GH_TOKEN': ...})`. Never pass `os.environ` (leaks LLM API keys to the
  model's commands). Under `uv run`, `python`/`pytest` resolve from the agent's venv via `PATH`.
- For a token the sandbox's commands can use but not read (such as `GH_TOKEN` for `git push`/`gh`), use the
  provider's proxy option, which only shapes a new sandbox. Each provider's docs page has a section on it:
  - E2B: `E2BSandbox(network_options={'rules': {host: [{'transform': {'headers': {...}}}]}})`; HTTPS only.
  - boxd: `BoxdSandbox(secrets=['GH_TOKEN'])`, naming a secret made beforehand with
    `secrets.set(name, value, scope='private-unattached', domains=[...], replace_in=['headers'])`; without
    `domains` the real value is set. Without `replace_in`, boxd also substitutes the URL and body, so a command
    can store the value on a named host (a GitHub issue or gist) and read it back.
  - Daytona: `DaytonaSandbox(secrets={'GH_TOKEN': 'secret-name'})`, mounting an organization Secret created with
    `hosts` (without them it goes to any host); HTTPS headers only, Basic auth included.
  - OpenSandbox: `OpenSandboxBackend(credential_proxy=CredentialProxyConfig(enabled=True), network_policy=...)`
    (backend only), then fill `(await backend.get_sandbox()).credential_vault` before passing the backend as
    `workspace=`. Needs the server's egress sidecar in `dns+nft` mode and a policy allowing every bound host.
- On Windows, use `WindowsWorkspace('.')` (same options, also not a sandbox); `Coder()` without a
  workspace fails as on POSIX. Commands run in PowerShell and paths are Windows paths. `Shell` offers no `run_command` there and refuses `max_file_bytes`; `grep` and
  `list_files` read the files when `rg` is missing.
- **Harness files** (Shell job logs, sticky-`cd` state, tool-output spills) go in
  `.pydantic-ai-harness/` under the working directory, with a `.gitignore` of `*`. Spills are never
  pruned. `FileSystem` keeps that directory read-only.

## Freehand

Minimal coding-agent alternative to `Coder` with zero extra dependencies: a short descriptive prompt, one
`Shell(denied_commands=[], tools=['shell'])` tool, self-managed `transcript.json` inside `ctx.workspace`
(`.pydantic-ai-harness/freehand/<conversation_id>/transcript.json`, git-ignored by default; custom paths are not
git-ignored and should include `{conversation_id}` when multiple conversations share a workspace), a per-turn
`FreehandMeterPart` status meter, spill-on-overflow `ToolOutputLimits` (40,000 chars, no extra spill-query tool), and
prompt caching (`cache=True`). Automatic compaction is off by default.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness import Freehand

agent = Agent(
    'test',  # e.g. 'anthropic:claude-opus-5-5'
    capabilities=[LocalWorkspace('.'), Freehand()],
)
```

Keyword-only options: `working_dir=None`, `instructions=None`, `transcript_path=None`,
`default_timeout=MAX_FOREGROUND_WAIT`, `max_output_chars=40_000`, `meter=True`, `context_window=None`,
`caching=True`, `strict=False`. Also ships as an opt-in Pax built-in plugin (`freehand`, off by default;
enabling it replaces `coder` and `compaction`).

## Coder

Combined capability: default instructions + `FileSystem` + `Shell` + `RepoContext` + `SubAgents` +
`ClearToolResults()` behind a private compaction threshold at 70% of the model's context window (of
200,000 tokens when the window is unknown), a `ToolOutputLimits`
that spills any tool result over 64,000 chars to `.pydantic-ai-harness/tool-output/` in the workspace, for the model to
read with `read_file` and `grep` (no `read_tool_result`; truncated to 64,000 chars, with a warning, when the workspace
can't take the file), `RepairToolArguments`, and
prompt caching (unified `cache=True`).

```bash
uv add "pydantic-ai-harness[coder]"   # installs json-repair, and ripgrep (rg) on the agent host
```

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness.coder import Coder

agent = Agent(
    'test',  # e.g. 'anthropic:claude-opus-5-5'
    capabilities=[
        LocalWorkspace('.'),
        Coder(instructions='Run `make test` before you finish.'),
    ],
)
```

Tools (no content hashes, 50,000 chars per read; `shell` is unrestricted, waits at most 270 s, returns
the last 16,000 bytes of output after `[... output truncated, N earlier bytes omitted]` plus the full
log's path (`.pydantic-ai-harness/shell/<id>/output.log`), and its commands outlive the run;
`delegate_task` has one delegate, `self`):

- `read_file(path, offset=1, limit=None)`, `write_file(path, content)`,
  `edit_file(path, old_text=None, new_text=None, replacements=None)`
- `list_files(path='.', glob=None)`,
  `grep(pattern, path='.', glob=None, file_type=None, ignore_case=False, literal=False, context=0)`
- `shell(command, mode='foreground', timeout=None)` (`mode='background'` too), `delegate_task(agent_name, task)`

Keyword-only options: `instructions=None` (appended to the default guidance), `autonomy='high'`
(`'low'` proposes a plan and waits for approval; `'medium'` asks when a choice really matters; `'high'`
asks only for credentials, approvals, or real ambiguity and measures stated numeric targets; `'max'` never
asks, also deletes its scratch files, and treats an unmet stated criterion as a misreading. This is guidance, not a tool limit; `Permissions` asks before
writes or commands. A delegate finishes on its own and measures numeric targets whatever the level;
the type is `Autonomy`),
`unrestricted_filesystem=False` (`True` sets `FileSystem(root_dir='/', read_only_patterns=[])`),
`repo_context=True` (`RepoContext` walking up to the repository root and surfacing nested instruction
files as the agent reads, inlining up to 32,000 characters of them per conversation before switching to pointers; pass a
`RepoContext` to use it in place of the bundled one, whose settings it replaces entirely), `skills=True` (`Skills` over
the workspace's `.agents/skills` then `.claude/skills`; personal `~/` folders are not read, and a skill below `'operator'`
authority is offered as data through `list_skills`/`load_skill`, and one at `'user'` is also listed in the conversation
with its instructions arriving as framed data; pass a `Skills` to use it in place of the bundled one, or
`False` to leave it out; an explicit `Skills` with the same ID takes precedence), `sub_agents=True` (pass a
`SubAgents` to use it in place of the bundled one while keeping `Coder`'s delegation guidance and tool settings),
`agent_folders=None`, `task_control=None` (a `TaskControl`
is passed to `SubAgents(task_control=...)`; it requires `sub_agents=True`, and both `agent_folders` and `task_control`
are passed on the `SubAgents` instance instead when supplying one), `caching=True`,
`strict=False`, `max_image_side=1024`, `detect_loops=True`, `wrap_up_at_limits=True`.

- **From a spec:** `Agent.from_file(..., custom_capability_types=[Coder])` sets the same options, lists a workspace capability next to `Coder`, and only turns `repo_context`, `sub_agents`, `detect_loops` and `wrap_up_at_limits` on or off. A configured part or a `task_control` needs Python.

- **Bind `Coder` on the `Agent`**: passing it to `run(capabilities=...)` raises `UserError` unless
  `sub_agents=False`. Delegates re-run the bound agent (same model, workspace, and neighbouring
  capabilities such as approval gates), up to 3 levels deep.
- **The rule against unrequested delegation is GPT-only:** `Coder` tells the model not to call
  `delegate_task` unless the user or `AGENTS.md` asks only when the model's profile sets
  `delegates_unprompted` (OpenAI's GPT models, not gpt-oss). After a `ModelFallback` fallback or a later
  run on another model, the new model is sent the instructions it would have had from the start (the
  block rewrites the prefix; no withdrawal note); a `FallbackModel` gets no rule (and a one-time
  `UserWarning`: use the `ModelFallback` capability). To make another
  model hold back, pass `profile={'delegates_unprompted': True}` to its model or say so in `instructions=`.
- **GPT-only `'max'` guidance:** at `autonomy='max'`, three more blocks follow the same per-model pattern:
  `misread` (a classify-first refinement of the inline misread check, for `reinterprets_malformed_inputs`), `handoff` (structured notes, for `omits_handoff_evidence`) and `runtime_constraints` (check what a
  stated runtime allows before writing code, for `ignores_stated_runtime_constraints`). `openai_model_profile` sets
  all three for GPT models, not gpt-oss or the o-series. Evidence is one SWE81 run each (53.2 vs 51.0, within noise; measured with the classify sentence in place of the shared misread check).
- **Lazy sandbox creation:** `RepoContext` reads the workspace at run start, which creates a sandbox
  before any tool call. `Coder(repo_context=False)` defers it (the instructions then stop naming the
  working directory). To use your own `RepoContext`, pass it as `repo_context=RepoContext(...)` rather than
  binding it next to `Coder`, which would load the files twice; that also keeps the project note.
- File tools stay in the working directory with `.git`, `.env*`, keys, and `secrets*` read-only; `shell`
  bypasses all of that. To change a bundled setting (hashes, allowlist, `list_directory`), compose
  `FileSystem`/`Shell` yourself; `RepoContext` and `SubAgents` can be replaced through `repo_context=RepoContext(...)` and `sub_agents=SubAgents(...)`.
- **Prompt caching is on by default** (`cache=True`): a coding run resends the same tools and
  instructions plus a growing conversation on every request, so each request reads back the previous
  one's prefix. What it does per provider and what it costs:
  <https://pydantic.dev/docs/ai/capabilities/caching/#unified-caching-settings>. A `cache` set on
  the model, in `Agent(model_settings=...)`, or by a `Caching` listed before `Coder` wins, as do a later
  capability and run-level `model_settings`: `model_settings={'cache': False}` turns it off,
  `{'cache': '1h'}` keeps it longer. `Coder(caching=False)` leaves the default out.
- **Strict tool schemas are off by default** (`strict=False` on Coder's own tools): unset, OpenAI
  constrains arguments to strict-compatible schemas and Gemini 2.5+ uses `VALIDATED` mode; Coder relies
  on `RepairToolArguments` and validation retries instead. `Coder(strict=True)` forces strict mode,
  `strict=None` leaves it to the provider. Tools bound next to Coder keep their own `strict`, but on
  Gemini a `strict=False` tool keeps the whole request on `AUTO`. See
  <https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#strict-mode>.
- **`DetectLoops` and `WrapUpAtLimits` are on by default**: `Coder` bundles
  `DetectLoops(repeated_call_threshold=None)` (`action='nudge'`; `repeated_call_threshold` is off so
  edit-then-rerun test cycles don't false-positive while `repeated_result` still catches stalled calls)
  and `WrapUpAtLimits()`, so a stalled call or repeating response gets a nudge to change approach and
  the last request a usage limit or `timeout=` allows gives a final answer instead of raising
  `UsageLimitExceeded` (a `delegate_task` child shares the parent's budget, so reaching a limit inside a
  delegation still raises on the parent). Neither adds anything to a request until it acts.
  `Coder(detect_loops=False)` / `Coder(wrap_up_at_limits=False)` leave one out; pass an instance
  (`detect_loops=DetectLoops(action='error')`) to configure it (`DetectLoops` has no default `id`, so a second copy next
  to `Coder` runs twice; a second `WrapUpAtLimits` combines at the later position, taking the later custom `prompt` and
  the larger `timeout_margin`). `ReportRemainingBudget` is not bundled, since it adds a status to every request.
- Your own `CompactionThreshold` / `WarnNearLimits` next to `Coder` run as well (no id clash), each at its
  own threshold. Only `Coder`'s `ClearToolResults` serves its 70% threshold. It waits until clearing
  frees at least a quarter of the history or the history passes 90% of the window.
  - By default, with `Coder` alone, its `ClearToolResults` also serves your threshold, `/compact` and
    model-requested compaction.
  - With your own `TieredCompaction` or `SummarizingCompaction` bound, that strategy takes those over.
    `Coder` still clears at its own threshold and on a context overflow.
  - Order decides what happens when your strategy declines: listed after `Coder`, `Coder` doesn't clear
    in its place; listed before, `Coder` clears there.
- `WrapUpAtLimits` runs inside compactions that make model requests (such as
  `SummarizingCompaction`) wherever they are listed, so it counts what they spent. List your
  `ToolOutputLimits` **after** `Coder` so it sees raw returns; listed before, it sees Coder's spill
  marker for a result over 64,000 chars. For `shell`, bands must sit under ~16,000 chars.

`pydantic_ai_harness.coder:coder_agent` is a model-less `Agent(name='coder')` with
`LocalWorkspace('.')` (cwd at import) and `Coder()`:

```bash
uvx pydantic-ai-pax --agent pydantic_ai_harness.coder:coder_agent -m anthropic:claude-opus-5-5
```

That is Pax, the harness TUI, loading this exported agent: `--agent` takes an import path, loads no plugins, and needs `-m` because the agent carries no model. Plain `uvx pydantic-ai-pax` instead builds its own `Coder`-based agent with Pax's plugins, which is what someone who wants a coding agent rather than this export should run.

### BenchmarkInstructions

For benchmark runs, bind `BenchmarkInstructions()` next to `Coder()`: it adds the benchmark-only guidance
(self-contained deliverables checked from a clean directory, using every field of the provided data)
that `Coder`'s defaults leave out.

### Sharing a workspace across runs and agents

```python {test="skip" lint="skip"}
# Same conversation, same files: the history carries the workspace ref.
result = coder.run_sync('Document it.', message_history=result.all_messages())
# Another agent (no workspace capability of its own), same files.
# ReadOnlyWorkspace (pydantic_ai.workspaces) leaves out shell and edit tools.
review = reviewer.run_sync('Review it.', workspace=ReadOnlyWorkspace(result.workspace))
```

History cannot move a `LocalWorkspace` to another directory. With a sandbox, `agent.to_web()` starts a
new sandbox per message (no ref in the web protocol); the CLI keeps one per session.

## FileSystem

Path-scoped file tools. `tools=` defaults to `read_file`, `write_file`, `edit_file`, `list_directory`,
`search_files`, `find_files`, `create_directory`, `file_info`. Opt-in ripgrep tools `list_files` and
`grep` must be named in `tools` (a sandbox image needs its own `rg`, else a POSIX git/grep/find
fallback runs).

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness import FileSystem

agent = Agent(
    'test',
    capabilities=[
        LocalWorkspace('.'),
        FileSystem(
            tools=['read_file', 'edit_file', 'list_files', 'grep'],
            allowed_patterns=['*.py', '*.toml'],
            denied_patterns=['**/node_modules/*'],
        ),
    ],
)
```

Tool arguments (scripted tests need them; `expected_hash` exists only with `content_hashes=True`, the default):
`read_file(path, offset=1, limit=None)`, `write_file(path, content, expected_hash=None)`,
`edit_file(path, old_text=None, new_text=None, replacements=None, expected_hash=None)`,
`list_directory(path='.')`, `search_files(pattern, path='.', include_glob=None)`,
`find_files(pattern, path='.')`, `create_directory(path)`, `file_info(path)`; `list_files` and `grep`
as under Coder.

`read_file` returns `[header, BinaryContent]` up to `max_media_bytes` (5 MB by default) for an image (PNG, JPEG, GIF, WebP), PDF or
video (MP4, QuickTime, WebM, FLV, MPEG, WMV, 3GP), detected from its leading bytes, not its extension. A
model whose profile says it can't take that kind of file gets a note in its place, or a description when
`FileUnderstanding` is on the agent. Office documents, audio and Matroska stay described, since some
models whose profile admits the kind reject the format. Any other binary file gets a text description
(size, media type and the first 64 bytes in hex); text files come back as a string. With `max_image_side`
set (`Coder` sets 1024; `FileSystem` defaults to `None`), an image longer than that on either side is
downscaled first, in its own format; the header adds a `Shown downscaled from WxH to wxh pixels.` line
and keeps the file's own size and hash; one over 25 megapixels at its decoding scale is described as too
large. It needs Pillow (the `coder` extra); setting `max_image_side` without it raises `ImportError`. A
file over 64 MiB is described by its size instead of read: find the lines with `search_files` or `grep`.
`edit_file` refuses such a file, and an `expected_hash` for one is refused.

`read_file` has the tool kind `READ_FILE_KIND` (`file_system.read_file`). `ToolOutputLimits`'
`read_tool_result` and `grep_tool_result`, `Memory`'s `read_memory` and `RepoContext`'s inventory tool step aside for it when
the files they read are in the run's workspace, also when `FileSystem` is renamed (`FileSystem().prefix_tools('wiki')`).

Parameters: `root_dir` (default the working directory; must be the working directory or an **ancestor**
of it, so `FileSystem(root_dir='data')` under `LocalWorkspace('.')` raises `UserError`: attach
`LocalWorkspace('./data')` instead; `'/'` disables containment), `allowed_patterns` /
`denied_patterns` / `read_only_patterns` (`fnmatch`: `*` spans `/`; a directory pattern covers
descendants; denied and read-only patterns ignore case), `read_only=False` (`True` registers only read tools), `content_hashes=True`
(`expected_hash` concurrency check), `max_read_lines=2000` (also caps a model's `limit`), `max_read_chars=50_000`, `max_*_results=1000`,
`max_line_chars=2000` (cuts a longer line: `read_file` keeps its start, `search_files`/`grep` a window around the match; `None` turns it off; search results start with a `[N matching lines in M files]` count),
`max_image_side=None` and `max_media_bytes=5_000_000` (keyword-only).

- Passing `read_only_patterns` **replaces** the defaults (`**/.git`, `**/.env`, `**/.env.*`, `*.pem`,
  `*.key`, `**/secrets*`, `**/.pydantic-ai-harness/**`).
- Walkers skip dotfiles and dot-directories unless a path or pattern names one explicitly, and filter entries, not the root, by
  `allowed_patterns`. A read-only workspace gets only read tools.
- Veto writes with `@agent.on_event(FileChangeRequestedEvent)` (not `FileChangeRequestEvent`) +
  `event.cancel(reason)` (from `pydantic_ai_harness.file_system`); the event carries a unified `diff`.
- Recognize the file tools by kind, never by name: each declares `tool_kind` `file_system.<tool>`
  (`READ_FILE_KIND`, `WRITE_FILE_KIND`, ... from `pydantic_ai_harness.file_system`; the ACP editor's `write_file` carries `WRITE_FILE_KIND` too), and its calls
  become typed parts (`isinstance(part, ReadFileCallPart)`; `part.typed_args` is `None` until the
  arguments validate). Only `read_file` has a typed return part (`ReadFileReturnPart`, successful
  returns only).


## SmartSearch

Plain-English code search (`.smart_search`, no extra). One tool,
`smart_search(query, directory='.', glob=None, limit=5, candidates=128)`, returns a
`SmartSearchResult` (`matches`, `omitted_matches`, `coverage`, `warnings`). Files are listed with
`rg --files` in the workspace (needs `rg` on the workspace `PATH`; hidden on a workspace that cannot run
commands), cut into line windows (Python: along its `ast`), shortlisted with BM25, and each shortlisted
snippet is judged by a model.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness import SmartSearch

agent = Agent('test', capabilities=[LocalWorkspace('.'), SmartSearch(model='test')])
```

- `model` is **required**: any Pydantic AI model or name. A decision model is recommended: `'system-one:<name>'`
  (or a `SystemOneModel`) for any model behind the System One API (needs `SYSTEM_ONE_BASE_URL`), or
  `'typesafe:jev-latest'`. A named judge gets a 30 s request timeout; an instance keeps its own `settings`.
- `threshold=0.5` (tuned for Jev; retune for another judge), `concurrency=8`, `guidance=None`
  (default discovery instructions; `''` for none).
- `cache_index=False`: on, keeps up to four directories' indexes (per `glob`) in memory for the agent's
  life; later searches re-read files but re-chunk only changed ones (content hash), and parallel searches
  of one directory build it once. A search is capped at 200,000 files (after `glob`), 50M lines and 2 GiB
  (`ModelRetry`).
- Each judged snippet is one request in the run's usage (tokens too), checked against its `UsageLimits`.
  A search judges at most half of what `request_limit` (default 50) has left after one kept for the model's
  next turn (24 on a first search), best-ranked first, and warns; with none left it fails. Raise
  `request_limit` for full searches. A failed judgment fails
  the search as a tool failure the model sees.
- Sends the query, snippets and paths to the judge's provider; `directory` must be inside the working
  directory (symlinks followed), else `ModelRetry`.
- Durable execution records each search's judgments under the default `id` (`smart_search`); keep it stable
  once deployed. Two sharing an `id` become one when they agree and raise `UserError` at build when they
  differ; to keep two, give each its own `id` and wrap them in `PrefixTools`.

## Shell

Default tools `run_command`, `start_command`, `check_command`, `stop_command`; `tools=['shell']`
registers only the persistent `shell` tool instead.

```python
from pydantic_ai_harness import LLM_API_KEY_ENV_PATTERNS, Shell

Shell(allowed_commands=['ls', 'cat', 'rg'])  # allowlist; default denylist is dropped
Shell(denied_commands=[])  # no command-name filtering
Shell(
    env={'PYTHONUNBUFFERED': '1', 'ANTHROPIC_API_KEY': 'sk-...'},
    denied_env_patterns=LLM_API_KEY_ENV_PATTERNS,  # filters Shell(env=) only
)
Shell(tools=['shell'], default_timeout=270)  # persistent commands
```

Tool arguments: `run_command(command, timeout=None)`, `start_command(command)`,
`check_command(command_id)`, `stop_command(command_id)`; `shell(command, mode='foreground', timeout=None)`.

Parameters: `denied_commands` (default `rm`, `rmdir`, `mkfs`, `dd`, `format`, `shutdown`, `reboot`,
`halt`, `poweroff`, `init`), `denied_operators`, `default_timeout=30.0`, `max_output_chars=50_000`
(keeps the **tail**; `shell` already returns at most the last 16,000 bytes), `max_file_bytes=None`
(per-file `ulimit -f`), `max_log_bytes=100_000_000` (see below), `persist_cwd=False` (sticky `cd`),
`allow_interactive=False`, `env`, `denied_env_patterns`, `secret_env` (added like `env`; exact occurrences
masked as `[REDACTED:<name>]` in tool results, so not a value a command encodes or slices, nor logs the
model reads with file tools; short values are masked everywhere).

- `max_log_bytes` bounds `start_command` and `shell` logs, including with `tools=['shell']`: a log past
  it is emptied and gets a `[Log exceeded max_log_bytes=...]` notice while the command keeps running.
  `None` turns it off.
- `ValueError` for: non-positive `max_file_bytes` or `max_log_bytes`; both `allowed_commands` and
  non-empty `denied_commands`; `max_file_bytes` with
  `persist_cwd=True` or `tools=['shell']`; `tools=['shell']` with `default_timeout` outside (0, 270].
- Only the first token is checked: `python`, `git`, `make`, `uv` can spawn anything.
- `denied_env_patterns` does **not** filter `LocalWorkspace(env=)`.
- For output pushed to the model when a command ends, add `BackgroundTools(tools=['run_command'])`.
  Commands get stdin at EOF; there is no tool to send input.
- Background commands **outlive the run**; a later run on the same workspace can check or stop them. Each job is listed on `ctx.in_flight` as `'detach'` work of kind `'shell_job'` until it's seen to exit or is stopped.
  Clean up with `stop_command` or your own code. They need `mv` and `base64` in the workspace, and
  `setsid` for process-group stops.
- `persist_cwd` does not apply to `shell`. A read-only workspace gets no Shell tools.
- Host background-job watching (`pydantic_ai_harness.shell`): `Shell` emits `CommandBackgroundedEvent` (with an in-process `BackgroundShellJob` handle) and `CommandCollectedEvent`. Attach `ShellJobWatcher` (opened around session turns) and `watcher.reports()` to deliver `ShellJobFinishedPart` notices and wake an idle host. `wake()` takes no arguments, is called synchronously, and must schedule a run for the active conversation; `can_wake()` reports whether the host may schedule one now (the watcher calls `wake()` only when it returns `True`). Keep the session loop inside `async with watcher.opened():` and add `watcher.reports()` to each run's capabilities; a notice queued while idle wakes the host and the woken run receives it as `'asap'`. The run's `conversation_id` must match what the watcher's `conversation_id` callable returns, or jobs are not watched.

```python
from pydantic_ai_harness.shell import ShellJobWatcher

conversation_id = ''  # the host's active conversation id


def schedule_run() -> None:
    """Schedule a run for the active conversation; never start one inline."""


watcher = ShellJobWatcher(
    conversation_id=lambda: conversation_id,
    can_wake=lambda: True,
    wake=schedule_run,
)
```

| Export (`pydantic_ai_harness.shell`) | Role |
| --- | --- |
| `CommandBackgroundedEvent` | Stream event emitted when `shell` or `start_command` leaves a job running (carries in-process `job`). |
| `CommandCollectedEvent` | Stream event emitted when `check_command` collects a finished job or `stop_command` stops one. |
| `BackgroundShellJob` | Protocol for a watched job (`job_id`, `command`, `pid`, `launch_tool`, `tool_call_id`, `conversation_id`, `output_path`, `status_path`, `status()`, `is_alive()`). |
| `StoppableShellJob` | A `BackgroundShellJob` with `kill()`, as every job `Shell` starts is. |
| `ShellJobWatcher` | Host-owned watcher polling `status()` and throttled `is_alive()`, queuing notices per conversation and calling `wake()`; `running(conversation_id)` lists watched jobs and `stop(job_id)` kills a `StoppableShellJob`. |
| `ShellJobFinishedPart` | `InstructionCapabilityPart` (`namespace='shell'`, `name='job_finished'`) naming the finished job and where to read its output. |
| `ShellLaunchTool` | `Literal['shell', 'start_command']` naming the launching tool. |
| `ShellJobReports` | `ShellJobWatcher.reports()` delivery capability: enqueues job notices as `'asap'` at run start and `'when_idle'` before a run ends, acknowledges them once the model answers the request that carries them or the run ends without failing, settles jobs on `CommandCollectedEvent`. |

## AnnounceWorkingDirectory

`AnnounceWorkingDirectory()` adds one instruction line naming the workspace's working directory (The working directory is `/repo`.), so the model uses relative paths. `Shell` and `FileSystem` bring it themselves (not when `defer_loading=True`: a deferred one names the directory in its own loaded instructions, starting the workspace at the load (at the run's start under durable execution), and leaves the line out when an always-on announcer is active), and copies merge by its fixed `id`, so the line appears once. Add it yourself when your own tools work in `ctx.workspace`. Asking the workspace starts a sandbox that isn't running before the first request; without a workspace, or with one that is gone, the line is left out.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness import AnnounceWorkingDirectory

agent = Agent('test', capabilities=[LocalWorkspace('.'), AnnounceWorkingDirectory()])
```

## Sandbox workspaces

| | `ModalSandbox` | `E2BSandbox` | `RenderSandbox` | `SpritesSandbox` | `DaytonaSandbox` | `BoxdSandbox` | `BedrockAgentCoreSandbox` | `AzureContainerAppsSandbox` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Extra | `[modal]` | `[e2b]` | `[render]` | `[sprites]` | `[daytona]` | `[boxd]` | `[bedrock-agentcore]` | `[azure-container-apps]` (Python 3.13+) |
| Credentials | `modal token new`, or `MODAL_TOKEN_ID` + `MODAL_TOKEN_SECRET` | `E2B_API_KEY` | `RENDER_API_KEY` + `RENDER_WORKSPACE_ID` | `SPRITE_TOKEN` | `DAYTONA_API_KEY` | `BOXD_API_KEY` | AWS credentials and region, as boto3 finds them | `DefaultAzureCredential` (Container Apps SandboxGroup Data Owner role) + `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP`, `AZURE_CONTAINERAPPS_SANDBOX_GROUP`, and `AZURE_CONTAINERAPPS_SANDBOX_REGION` (or `AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT`) |
| Lifetime | `sandbox_timeout=86_400` (10 to 86,400), optional `idle_timeout`; then terminated | `sandbox_timeout=3_600` (Pro: up to 86,400), optional `idle_timeout`; then **paused**, resumed on attach | `sandbox_timeout=86_400` (1 to 86,400); then terminated | Unlimited: sleeps when idle, persists until deleted | Unlimited: stopped after `idle_timeout` idle seconds (default 15 minutes), started again on attach; archived after 7 days stopped, never deleted | Unlimited: suspended, then hibernated, when idle (organization defaults; `idle_timeout` seconds), woken by the next command; a stopped machine is started on attach; no delete timer unless the organization sets one | `session_timeout=900` (up to 28,800) from the start, not idle time; then ended with its files, never resumed | Unlimited: suspended after `idle_timeout` (default 300) idle seconds (`'Memory'` or `'Disk'`), resumed by the next operation, persists until `destroy(ref)` |
| Default cwd / user | `/root`, `root` | `/home/user`, `user` | home directory, `root` | `/home/sprite`, `sprite` | `/home/daytona`, `daytona` | `/home/boxd`, `boxd` | `/opt/amazon/genesis1p-tools/var`, `genesis1ptools` | image default (`/`), `root` on `ubuntu` |
| `rg` preinstalled | Yes | No | Not documented | No | Yes | Yes | Yes (no git; S3 but no internet on `aws.codeinterpreter.v1`) | No (on `ubuntu`) |
| New-sandbox options | `image`, `app_name`, `create_app_if_missing`, `allow_internet_access`, `client` | `template`, `allow_internet_access`, `network`, `client` | `allow_internet_access`, `client` | `runtime`, `client` | `snapshot`, `idle_timeout`, `allow_internet_access`, `secrets`, `client` | `org`, `snapshot`, `vcpu`, `idle_timeout`, `secrets`, `client` | `code_interpreter`, `session_timeout`; also `region_name`, `session` | `disk`, `disk_id`, `snapshot_id`, `cpu`, `memory`, `idle_timeout`, `auto_suspend_mode`, `client` |

`idle_timeout=None` means no idle limit on Modal and E2B (both reject `0`), but the provider default on Daytona
(15 minutes) and boxd (the organization's), where `0` turns the limit off.

All take `working_dir` (absolute; created on a new sandbox, must exist on an attached one) and `env`
(nothing from your machine is passed through). All reject `defer_loading=True`, and all but `BedrockAgentCoreSandbox`
(which runs boto3 in worker threads, so Trio works too) are asyncio-only.

One sandbox per conversation in a web service: store the ref and the history, reattach each turn,
destroy at the end.

```python {test="skip"}
from dataclasses import dataclass
from typing import Any

from pydantic import TypeAdapter
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Hooks
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.run import AgentRunResult
from pydantic_ai.workspaces import WorkspaceRef, WorkspaceUnavailableError

from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.modal_sandbox import ModalSandbox

REF = TypeAdapter(WorkspaceRef)  # {"provider": ..., "id": ...}; no credentials


@dataclass
class Conversation:  # your DB row
    sandbox_ref: bytes | None = None
    history: bytes | None = None  # result.all_messages_json()


hooks = Hooks()  # a failed run returns no result, so record its ref here


@hooks.on.run_error
async def keep_ref(
    ctx: RunContext[Conversation], *, error: BaseException
) -> AgentRunResult[Any]:
    if ctx.workspace.ref is not None:
        ctx.deps.sandbox_ref = REF.dump_json(ctx.workspace.ref)
    raise error


sandbox = ModalSandbox(working_dir='/root/project', idle_timeout=600)
agent = Agent(
    'anthropic:claude-opus-5-5',
    deps_type=Conversation,
    capabilities=[sandbox, Coder(), hooks],
)


async def turn(conv: Conversation, prompt: str) -> str:
    ref = REF.validate_json(conv.sandbox_ref) if conv.sandbox_ref else None
    history = ModelMessagesTypeAdapter.validate_json(conv.history) if conv.history else None
    try:
        result = await agent.run(prompt, deps=conv, message_history=history, workspace=ref)
    except WorkspaceUnavailableError:  # ModalSandbox raises the parent error (covers gone sandboxes and bad credentials); E2B/Daytona/boxd/Docker split WorkspaceGoneError from WorkspaceAccessError
        result = await agent.run(prompt, deps=conv, message_history=history, workspace='new')
    if result.workspace.ref is not None:
        conv.sandbox_ref = REF.dump_json(result.workspace.ref)
    conv.history = result.all_messages_json()
    return result.output


async def end_conversation(conv: Conversation) -> None:  # or on a TTL sweep
    if conv.sandbox_ref is not None:
        await ModalSandbox().destroy(REF.validate_json(conv.sandbox_ref))
```

- `SandboxProvider` (`backend(ref=None)` + `destroy(ref)`) is currently satisfied by `E2BSandbox`, `DaytonaSandbox`,
  `BoxdSandbox`, `DockerContainer`, and `Agent37Sandbox`; the first four also implement `SupportsSandboxStatus`
  (`status(ref)`) and `SupportsSandboxSleep` (`sleep(ref)` / `wake(ref)`) and split `WorkspaceGoneError` from
  `WorkspaceAccessError`. Other sandbox capabilities still require `ref` in `backend(ref)` and raise the parent
  `WorkspaceUnavailableError` (tracked in [#20609](https://github.com/pydantic/pydantic-ai/issues/20609)).
- **Pydantic AI never terminates the sandbox**: it bills until `await <Sandbox>().destroy(ref)` or its
  lifetime ends. `destroy` acts by ID (any instance works; Modal, E2B, Render, Sprites, Daytona and boxd use the instance's `client=`), does
  not wake the sandbox, returns quietly if it is gone, and raises `ValueError` for another provider's
  ref. `after_run` skips failed runs; one-shot jobs destroy `ctx.workspace.ref` in `run_error`.
- `await BoxdSandbox().fork(ref)` copies a boxd machine, files and running processes included, into a new
  isolated one and returns its ref: pass it as `workspace=` to try another approach from the same state,
  then `destroy` it. It wakes a suspended machine first, and refuses one that isn't isolated or is on a
  named boxd network.
- `BoxdSandbox(desktop=True)` gives the agent the machine's 1280x800 desktop for `ComputerUse()`; `desktop=(w, h)`
  sets another size. It needs a machine on boxd's current default image, not a fork or snapshot of an older one. A
  top panel's Terminal button opens `xterm` and its Chromium button opens agent-browser's Chromium; from a shell,
  `agent-browser open <url>` opens a URL in it. The agent can type any text, emoji included. Anyone in the boxd organization can watch the desktop in the console.
- A `BedrockAgentCoreSandbox` session cannot outlive `session_timeout`: when it ends its files are gone, and
  attaching raises `WorkspaceUnavailableError`. The ref does not record the region, so reattach and `destroy`
  with the same `region_name`.
- `workspace=` wins over the ref in `message_history`, and UI adapters strip refs from client-sent
  history, so keep the ref server-side. Attaching to a gone sandbox raises `WorkspaceUnavailableError`
  (so do rejected credentials); no empty replacement is created unless you pass `workspace='new'`.
- Default images lack project dependencies (even `pytest`). To prepare one up front, build
  `ModalSandboxBackend(working_dir=...)` (or E2B/Render/Sprites/Daytona/boxd/AgentCore), use `Workspace(backend)` (`write_text`,
  `run([...], timeout=300)`), pass `workspace=backend`, destroy `backend.ref` in `finally`; a Sprites,
  Daytona or boxd backend you build needs `await backend.aclose()`.
- `E2BSandbox(desktop=True)` gives a new sandbox a 1280x800 screen for `ComputerUse()`, from E2B's `desktop`
  template (Ubuntu, XFCE, a terminal, Chrome). `desktop=(w, h)` sets another size. The Print key opens XFCE's
  screenshot dialog instead of reaching the app. The agent can type only ASCII. A custom `template` needs `xdotool`,
  `xwininfo`, `scrot`, `setsid`, and Xvfb unless an X server runs, which the first use installs with `apt-get` as
  root or with passwordless `sudo`, plus `startxfce4` for the XFCE desktop.
- `KubernetesSandbox(warm_pool=..., desktop=True)` gives the pod a 1280x800 desktop for `ComputerUse()`, or pass
  `desktop=(w, h)`. Without root or passwordless `sudo` in the pod, the template's image must already have the
  display's programs (listed under "What the display needs" in the `ComputerUse` docs); otherwise every command and
  file operation refuses, naming what is missing.
- `OpenSandbox(image=..., desktop=True)` gives the sandbox a 1280x800 desktop for `ComputerUse()`, or pass
  `desktop=(w, h)`. The first use installs the desktop's programs with `apt-get` when the image's user is root;
  otherwise build them into the image. Use execd 1.2 or later: older versions take about a second per command. On
  the Docker runtime, set the server's `network_mode` to `bridge`. No port or endpoint is opened for the screen.
- `RenderSandbox(desktop=True)` gives the sandbox a 1280x800 desktop (fluxbox, a panel with a terminal button, no
  browser) for `ComputerUse()`, or pass `desktop=(w, h)`. The first use installs the desktop's programs with
  `apt-get`, so a new sandbox with `allow_internet_access=False` raises `UserError`.
- Idempotent per-turn setup goes in a `@hooks.on.before_run` hook: `await ctx.workspace.run('test -d
  repo/.git || git clone <url> repo', shell=True, timeout=300)`. Clone into a subdirectory: `shell`,
  background commands, and output spills create `.pydantic-ai-harness/` in the working directory, so
  `git clone <url> .` fails on later turns (or use `git init` + `git fetch`).
- For an existing native sandbox pass `workspace=ModalSandboxBackend(sandbox=...)` (same for E2B,
  Sprites and Daytona); the capability's settings don't apply to it.
- On E2B and Sprites, a background child that inherits stdout/stderr keeps `run()` waiting: redirect
  its output (`start_command` already does). On Daytona, boxd and AgentCore, `run()` returns when the command exits, without
  what the child prints later.
- `DaytonaSandbox(desktop=True)` gives a new sandbox a 1280x800 XFCE desktop for `ComputerUse()`; `desktop=(w, h)`
  sets another size, fixed at creation. It can't press print screen, pause, scroll lock or the menu key, or type
  characters beyond U+FFFF (most emoji). Its VNC server has no password: anyone with a preview token for its port
  can see and control it, and on a public sandbox anyone with the preview URL can.
  Where Chromium can't run its own sandbox, as in the default snapshot, it adds `--no-sandbox` through a file in
  `/etc/chromium.d/` (as root or passwordless `sudo`) that stays after the run, also on an attached sandbox.
- `ModalSandbox` warns `ModalSandboxNoToolsWarning` when the run has no `Shell`/`FileSystem` tools;
  pass `warn_if_no_tools=False` if only your own tools use it.
- `ModalSandbox(desktop=True)` gives the sandbox a 1280x800 desktop (fluxbox, a panel with a terminal button, no
  browser) for `ComputerUse()`, or pass `desktop=(w, h)`. The default image has the desktop's programs; a custom
  `image` gets them installed on first use. The agent can type only ASCII.
- `SpritesSandbox(desktop=True)` gives the Sprite a 1280x800 screen for `ComputerUse()`, with a window manager, a
  panel and a terminal, whose programs the first use installs with `apt-get`. A cold wake closes the agent's windows. Within the same run, the display restarts on the next screenshot or action, and
  until then a program started from the shell can't open a window; a later run's first command starts it.

### Agent37Sandbox

Use [`Agent37Sandbox`](https://pydantic.dev/docs/ai/harness/agent37-sandbox/) with
`AGENT37_API_KEY` or `api_key=`. It creates an `agent37-base` instance on first use.
Save the ref to reattach and call `destroy(ref)` when finished. Set `metadata` at creation
to label application-owned instances. See [Agent37 auto-sleep](https://www.agent37.com/docs/agents-api/instance-auto-sleep)
and [auto-delete](https://www.agent37.com/docs/agents-api/instance-auto-delete)
before setting `auto_sleep` or `auto_delete_seconds`. Inspect timed-out commands
before rerunning them. See [Agent37 exec timeout behavior](https://www.agent37.com/docs/agents-api/exec#response).

### KubernetesSandbox

`KubernetesSandbox(*, warm_pool, namespace='default', connection='port-forward', sandbox_timeout=86_400,
working_dir=None, env=None, desktop=False)` (backend `KubernetesSandboxBackend`, extra `[kubernetes]`) claims a
pod from a [kubernetes-sigs/agent-sandbox](https://agent-sandbox.sigs.k8s.io) `SandboxWarmPool` on first use.
Credentials are your kubeconfig (or the pod's service account in the cluster); `'port-forward'` also needs
`kubectl`.

- The pool's `SandboxTemplate` must run sandboxd; commands run in that container, so its image decides the
  tools. Commands start in sandboxd's root directory (`/workspace` by default).
- The ref is `WorkspaceRef(provider='kubernetes', id='<namespace>/<claim name>')`. Runs never delete the claim;
  `sandbox_timeout` does, or `await KubernetesSandbox(warm_pool=...).destroy(ref)` (quiet if gone).
- From inside the cluster use `connection='in-cluster-pod-ip'` or `'in-cluster-service'`; the template's
  NetworkPolicy must admit the agent on ports 8080 and 9090. Port-forward does not work on gVisor or Kata.
- File operations go through the sandbox's shell.
- `desktop=True` or `(w, h)` gives the pod a desktop for `ComputerUse()`; see the desktop bullet above for what the
  image needs.

### SmolSandbox

`SmolSandbox(*, image=None, cpus=None, memory_mb=None, allow_internet_access=False,
working_dir='/workspace', env=None, desktop=False)` (backend `SmolSandboxBackend`, extra `[smol]`) boots a local
[smolvm](https://github.com/smol-machines/smolvm) microVM on first use. No credentials; needs macOS on
Apple silicon, or Linux x86_64/aarch64 with glibc 2.34+ and access to `/dev/kvm`.

- Without `image` it runs smolvm's Alpine (BusyBox, root, no Python/git/`rg`), or `debian:bookworm-slim` with
  `desktop`; pass an OCI image such as
  `image='python:3.12-alpine'`. No network unless `allow_internet_access=True`, which is unrestricted
  egress from this machine's network (LAN, metadata endpoints), not internet-only. `working_dir` is created.
- The ref is `WorkspaceRef(provider='smol', id='pydantic-ai-<32 hex>')`; from history, `workspace=ref`,
  `backend(ref)` or `destroy(ref)` any other id raises `ValueError`, so a ref can't reach other tools' VMs.
  A VM on this machine goes in as `workspace=SmolSandboxBackend(sandbox=machine)` (or `ref=` with its name),
  which history doesn't reattach. The name isn't proof of origin (any process of this OS user can use it),
  so only pass refs the app stored. Runs never delete the VM, and VMs have no TTL:
  `await SmolSandbox().destroy(ref)` (boots a stopped VM to delete it; quiet if gone; waits for a boot
  in progress, so a `finally` that destroys `backend.ref` also covers a run cancelled mid-boot).
- Reattaching in the same process works as for the cloud sandboxes. Across processes, smolmachines does
  not flush a VM's disk when the process exits, so stop it first:
  `await (await SmolSandbox().backend(ref).get_sandbox()).stop()`.
- File operations go through the VM's shell, 64 KiB per command; multi-MiB files take seconds.
- `desktop=True` gives the VM a 1280x800 desktop (fluxbox, a panel with a terminal button, no browser) for
  `ComputerUse()`, or pass `desktop=(w, h)`. The first start installs its programs with `apt-get`, which needs
  `allow_internet_access=True`, or an `image` that has them; creating a new VM without either raises `UserError`,
  attaching to one doesn't.

### BoxLiteSandbox

`BoxLiteSandbox(*, image=None, cpus=None, memory_mb=None, allow_internet_access=False, allowed_hosts=None,
working_dir='/workspace', env=None, box_options=None, desktop=False)` (backend `BoxLiteSandboxBackend`, extra
`[boxlite]`)
creates a local [BoxLite](https://github.com/boxlite-ai/boxlite) micro-VM on first use. No credentials or
daemon; needs macOS 14+ on Apple silicon, or Linux x86_64/aarch64 with glibc 2.28+ and access to `/dev/kvm`;
Python up to 3.14.

- Without `image` it runs Alpine (BusyBox, root, no Python/git/`rg`), or `debian:bookworm-slim` with `desktop`;
  pass e.g. `image='python:3.12-slim'`.
  No network unless `allow_internet_access=True`; `allowed_hosts=['pypi.org', ...]` limits egress to those
  hosts, IPs or CIDRs. `working_dir` is created.
- `box_options` passes other `boxlite.BoxOptions` arguments to a new box (`volumes`, `ports`, `secrets`,
  `disk_size_gb`, `user`); the ones the named settings own raise `UserError`. Runtime-wide settings
  (registry logins, home dir) go to `boxlite.Boxlite.init_default(boxlite.Options(...))` before first use.
- The ref is `WorkspaceRef(provider='boxlite', id='pydantic-ai-<32 hex>')`; from history, `workspace=ref`,
  `backend(ref)` or `destroy(ref)` any other id raises `ValueError`. An existing box goes in as
  `workspace=BoxLiteSandboxBackend(sandbox=box)` (or `ref=` with any name), which history doesn't reattach.
  Runs never delete the box: `await BoxLiteSandbox().destroy(ref)` (quiet if gone; waits for a creation in
  progress). A box stops, keeping its disk, when the process lets go of it; its ref boots it
  again. One process at a time can use a BoxLite home (`~/.boxlite` or `BOXLITE_HOME`); another gets
  `WorkspaceUnavailableError`.
- Output is read while the command runs and for at most 2 s after it exits, so a background job never holds
  a command open; output past 10 MiB stops the command with `WorkspaceOutputLimitError`.
- `desktop=True` gives the box a 1280x800 desktop (fluxbox, a panel with a terminal button, no browser) for
  `ComputerUse()`, or pass `desktop=(w, h)`. The first start installs its programs with `apt-get`, which needs
  `allow_internet_access=True` (with `deb.debian.org` in any `allowed_hosts`), or an `image` that has them;
  creating a new box without either raises `UserError`, attaching to one doesn't. For a browser, pass `box_options={'disk_size_gb': 4}`.

### DockerContainer

`DockerContainer(*, image=None, working_dir='/workspace', env=None, allow_internet_access=True, docker_args=(), executable='docker', desktop=False)`
(backend `DockerContainerBackend`) runs commands and file operations in a local container through the
`docker` CLI (`executable='podman'` works). No extra, no SDK.

- The first operation creates the container; the image needs a POSIX `sh`, and its own entrypoint and
  command don't run. Creating the container (and pulling) is not bounded by a command's `timeout`. Without `image` the
  capability only attaches and removes by ref, and leaves a run without a ref to other workspace capabilities,
  unless `desktop=True`: then it builds the desktop image (below).
  `working_dir=None` uses the image's `WORKDIR`; a missing `working_dir` is created on first use, in an attached container too.
- The ref is `WorkspaceRef(provider='docker', id='pydantic-ai-<hex>')`; attaching starts a stopped container,
  so it comes back. The container outlives the run: `await DockerContainer().destroy(ref)`.
  Leftovers carry the label `ai.pydantic.workspace=true`: `docker ps --all --filter label=ai.pydantic.workspace=true`.
- Network on Docker's default bridge (internet plus LAN and host services); `allow_internet_access=False`
  adds `--network none`, which Docker refuses next to a `--network` in `docker_args`. `docker_args`:
  `['--memory', '2g']`, `['--volume', f'{project}:/workspace']` to work on a host directory.
- A missing `working_dir` is created as the container's user: with `--user`, use a mount or
  `working_dir=None`.
- New containers get `--pids-limit 2048`; a `--pids-limit` in `docker_args` replaces it (`-1` removes it).
- With Docker, a background child holding stdout/stderr open keeps `run()` waiting: redirect it.
  With Podman, `run()` returns when the command exits.
- `desktop=True` gives the container a 1280x800 screen for `ComputerUse()`.
  Without `image`, the first run builds one from `DESKTOP_DOCKERFILE` (Debian, xterm, Firefox), and later runs reuse
  it. A custom `image` needs `xdotool`, `xwininfo`, `scrot`, `setsid`, Xvfb unless an X server runs, and `fluxbox`,
  `tint2` and `xterm` for the desktop, which the first use installs with `apt-get` as root or with passwordless
  `sudo`. Under durable execution, build the image before the first run and pass it as `image`.

### OpenSandbox

`OpenSandbox(*, image=None, connection=None, resource=None, allow_internet_access=True, network_policy=None, secure_access=False, sandbox_timeout=None, working_dir='/workspace', env=None)`
(backend `OpenSandboxBackend`, extra `[opensandbox]`) runs commands and file operations in a sandbox on
your own OpenSandbox server, which runs it as a Docker container or a Kubernetes pod.

- The server is found through `OPEN_SANDBOX_DOMAIN` (default `localhost:8080`) and `OPEN_SANDBOX_API_KEY` if it
  needs one, or `connection=ConnectionConfig(...)`; on Kubernetes without the ingress gateway,
  `ConnectionConfig(use_server_proxy=True)`. It needs execd 1.1.1 or later (the server's `execd_image`).
- Requests use plain HTTP unless the domain starts with `https://`. Without `connection`, an `https://`
  `OPEN_SANDBOX_DOMAIN` sends every request over HTTPS. A `ConnectionConfig` you pass is used as given; it needs
  both an `https://` domain and `protocol='https'`, because the SDK sends command and file requests with
  `protocol`. Command and file requests carry commands, file contents and `env` values.
- The first operation creates the sandbox; the image needs a POSIX `sh`. Without `image` the capability only
  attaches and destroys by ref. The ref is `WorkspaceRef(provider='opensandbox', id=<sandbox id>)`; the sandbox
  outlives the run: `await OpenSandbox().destroy(ref)`, or `sandbox_timeout=` to have the server delete it
  after that many idle seconds (renewed by use; a single command must finish within it).
- `resource={'cpu': '500m', 'memory': '1Gi'}` sizes a new sandbox (default one CPU, 2 GiB).
- Each command takes about 0.2 s and file operations run as commands, so large files are slow (seconds per MiB).
- `allow_internet_access=False` asks the server for a deny-all egress policy on a new sandbox; the default
  sends none, so the server's configuration applies. The server's egress sidecar enforces it: its default `dns`
  mode filters DNS lookups only, and `dns+nft` also blocks direct IP connections. asyncio only.
- `network_policy=` takes the SDK's `NetworkPolicy` for a new sandbox, passed through unchanged; it cannot be
  combined with `allow_internet_access=False` (`UserError`; `ValueError` on the backend).
- `secure_access=True` asks the server to turn on Secure Access for a new sandbox (Kubernetes with the ingress
  gateway; Docker rejects it). The gateway and server proxy then require the sandbox's token, which the SDK
  fetches with the server API key and sends automatically. Requests that reach the pod directly are not checked.
- Without the server proxy, the SDK does not send the server API key to a sandbox's endpoint; the endpoint checks
  only what the server configures for it. Attaching never changes `allow_internet_access`, `network_policy` or `secure_access`.

## Remote hosts and bubblewrap

### SSHWorkspace

`SSHWorkspace(destination, *, working_dir=None, read_only=False, env=None, ssh_args=())` (backend
`SSHWorkspaceBackend`) runs commands and file operations on a remote host through your `ssh` client,
so keys, ports and jump hosts come from `~/.ssh/config` and `ssh-agent`. No extra, no SDK.

- Key auth only: `ssh` runs with `BatchMode=yes`, so a password or passphrase prompt fails at once.
- No isolation: commands have the remote user's full authority. The host needs a POSIX `sh`.
- `working_dir` defaults to the login directory and must exist. `env` adds to the remote login
  environment; nothing from your machine is passed through.
- The ref is `WorkspaceRef(provider='ssh', id='user@host:/dir')`; the capability accepts only its own,
  and `SSHWorkspace(...).backend(ref)` attaches without connecting. Nothing to destroy.
- Every operation is a connection: turn on `ControlMaster auto` + `ControlPersist` for speed.
- A background child holding stdout/stderr open keeps `run()` waiting (sshd waits for the output):
  redirect it, as in `server > server.log 2>&1 &`.

### BubblewrappedWorkspace

`BubblewrappedWorkspace(wrapped_capability, *, allow_internet_access=False, bwrap_args=())` runs the wrapped workspace
capability's commands in a Linux `bwrap` wrapper on that workspace's host:
`BubblewrappedWorkspace(SSHWorkspace('dev@box', working_dir='/srv/app'))` or
`BubblewrappedWorkspace(LocalWorkspace('.'))`. The host needs `bwrap` and user namespaces.

- Best-effort convenience to keep a trusted agent from accidentally changing files outside its working
  directory; **not a security boundary** and **not a sandbox for untrusted code or untrusted agents**
  (commands share the host kernel and run as the host user; for untrusted agents use a VM or
  microVM-backed sandbox).
- Read-only host, writable working dir, private `/tmp`, empty `/run` (no daemon sockets), required user
  namespace, no capabilities. `bwrap_args` come after the defaults (`['--bind', p, p]`, `['--tmpfs', p]`).
- `allow_internet_access=False` (default): no network, plus a Codex-style seccomp filter: no socket connect/bind/listen
  (host Unix sockets and the wrapper's own loopback included), no Unix datagram sockets, no
  `ptrace`/`io_uring`. Tests that start a local server, and Python 3.14's default `forkserver`
  multiprocessing (use `get_context('spawn')`), need `allow_internet_access=True`: host network and ports, no filter.
- File methods (and the `FileSystem`/`Coder` file tools) run in the wrapper as shell commands, so a
  swapped-in symlink can't lead a write outside the working dir.
- Do **not** set `working_dir` to `~` (or a directory containing it): only the default startup locations
  (`~/.ssh`, `~/.pam_environment`, `~/.bashrc`, `~/.bashrc.d`, `~/.cargo/env`, `~/.local/bin/env`,
  `~/.zshenv`, `~/.cshrc`, `~/.tcshrc`, `~/.config/fish`) are mounted read-only (created if missing; a
  symlink there is unavailable), while interactive login files (`~/.profile`, `~/.bash_profile`) and
  configuration under a non-default `$XDG_CONFIG_HOME` remain writable. Always pass a project `working_dir`.
- The host PID namespace is shared, so `Shell` background jobs survive the call (and the run), and
  wrapped commands can see and signal the host user's processes.
- Commands read everything the host user can (hide `~/.ssh` with `--tmpfs`), and files they write
  (Git hooks, `Makefile`) run outside the wrapper if you run them later.
- The ref and `backend` are the wrapped workspace's. `BubblewrapWorkspace` is the wrapper for building
  a `workspace=` directly: `BubblewrapWorkspace(Workspace(SSHWorkspaceBackend('dev@box', working_dir='/srv/app')))`.

## Durable execution

Put the workspace, harness capabilities, and `TemporalDurability()` / `DBOSDurability()` /
`PrefectDurability()` on the agent at construction, with a `name`. The run records its workspace ref;
every activity reattaches to that environment.

| Feature | Temporal | DBOS | Prefect |
| --- | --- | --- | --- |
| File tools, background jobs, `persist_cwd`, `FileChangeRequestedEvent` | Yes | Yes | Yes |
| `run_command`, `shell` | Yes, within the activity timeout | Yes | Yes |
| Live tool events | File-change request and write events only | Yes | Yes |
| `delegate_task` | To `self` only | Yes | Yes |

- Temporal activities get 60 s; `run_command` and `shell` get 300 s. Longer `run_command` timeouts need
  `SetToolMetadata(tools=['run_command'], temporal=ActivityConfig(start_to_close_timeout=...))`; for
  longer work use `start_command` or `shell(mode='background')`. Approval listeners re-run on replay.
- A worker dying between sandbox creation and ref recording leaves an orphan sandbox. Adding or
  removing capabilities changes replay history: drain workflows or version workers first.

## RepoContext

Loads one instruction file per directory (the first of `filenames`, `AGENTS.md` then `CLAUDE.md`) into
instructions at run start (stable within a run; a change between runs of a conversation is appended
rather than rewritten). With `tools=['inventory_agent_context']` it exposes `inventory_agent_context()`
(locates `.claude`/`.agents`/`.codex`/`.grok` skills, agents, hooks), which is left out when
`FileSystem` is on the agent and its asset roots are inside the working directory (the defaults are;
`unless_tool_kind=READ_FILE_KIND`).

```python
from pydantic_ai_harness import RepoContext

RepoContext()  # loads the ancestors up to the nearest `.git` too
```

`walk_up='repo_root'` (the default) walks up to the nearest directory holding one of `root_markers`
(`('.git',)`); `None` scans only the working directory; `'all'` walks every ancestor.
`home_dir` walks up to that ancestor, in place of `walk_up`'s stopping point. It is a workspace path (on E2B, `/home/user`, not `Path.home()`); `~` raises
`UserError`.
`exclude_files` names workspace files the walk-up and nested traversal skip (after symlinks), such as a home's
`.claude/CLAUDE.md` that the application loads as a user-global file instead.
Use keyword-only `autoload_symlink_roots=()` to authorize shared instruction
targets for autoload only; the default is empty. Authorize only a directory of
trusted instructions, not `/` or all of home; repository links can select readable
files beneath it. See
[Repo Context](https://pydantic.dev/docs/ai/harness/repo-context/#shared-instruction-symlinks)
for resolution, labels, and backend requirements.
Below `'operator'` workspace authority, each walk-up or extra-source file is read at `authority_of(path)` (an
ancestor or out-of-workspace extra source: its `authority` mapping entry's level, else the workspace's), and only
`'operator'` files go in the instructions: the working directory's own file is named for the model to read with its
file tools, and an ancestor's or extra source's lowered file is sent once as a workspace-sourced `ContextFilePart`
(again when it changes; a compaction during the run keeps it, with `CompactionSurvival(lifetime='run')`).
Pass keyword-only `extra_sources=()` with workspace paths or `ContextSource(path, position='before' | 'after', label=None)`
(from `pydantic_ai_harness.repo_context`) to load extra instruction files before the walk-up (default
`position='before'`, framed so repository files below override them when trusted) or sub-repository directories after
it (`position='after'`, not repeated by nested traversal); `AgentContextInventory.loaded_files` reports the autoloaded
display labels.

`nested_traversal=True` (the default) surfaces the instruction files between the working directory and
whatever `FileSystem` reads, lists, writes or edits in, shallowest first, in message history so the cached prefix
stays stable. With `nested_inject='contents'` (the default) each file is keyed state from `get_state()`: a
`ContextFileState` (from `pydantic_ai_harness.repo_context`) keyed `repo_context/<directory>`, such as
`repo_context/src`, with the file as written and its `WorkspaceSource`, so its voice follows the file's own
authority (`Workspace.authority_of`): a `<pyai:context>` element in the application's voice at `'operator'`, else
`<pyai:data kind="repo_context.context_file_state">` data naming its author (a file whose text looks like a framework
frame is data too, and a file in a nested clone is stated at `'none'`). A run's first traversal of a stated file's
directory reads it again, so a change is sent as a change and a deleted file is withdrawn; each run's start withdraws
one whose directory is now excluded or walk-up loaded and lowers one whose file lost authority; Pydantic AI states
every file again after a compaction. Read the latest with `ContextFileState.current(messages, key)`. A directory whose path no key can
hold (`docs/Design Notes`) is keyed `repo_context:sha256:<digest>`, with a description naming it, at `'operator'`.
`'pointer'`, and such a directory below `'operator'`, enqueue a `ContextFilePathPart`
(`<pyai:data kind="repo_context.context_file_path">`) event instead, once while it is in the conversation. With it on, the
instructions also gain one static sentence: each instruction file applies to its subtree, the deeper file
wins, and the user's direct instructions win over all of them.
`nested_max_chars` (32,000 by default) caps the characters of the nested files a conversation states, whatever their
authority; a compaction frees no room, as they're stated again after it. A file that would go past it becomes a
pointer, and a stated file that grew past it is withdrawn for one; `None` removes the cap. It doesn't apply with
`nested_inject='pointer'`.
`nested_exclude` (`('node_modules', '.venv', 'venv', 'site-packages', 'vendor', 'third_party')` by default) lists
`fnmatch` patterns for directory names below the working directory whose instruction files nested traversal never
surfaces, nor anything beneath them; a directory holding a `.git` file (a submodule or linked worktree) is skipped
too, and the working directory never is.

To pin files a user accepted (instruction files, `SKILL.md`, sub-agent definitions), record
`file_digest(workspace, path)` at acceptance and pass the digests to
`await pin_accepted_files(workspace, accepted, changed='none')` (both from `pydantic_ai_harness.repo_context`)
before each run: a changed file is capped at `changed` in `authority_of` until its new digest is recorded.

Two on one agent, such as one of your own beside `Coder`'s, share the default `id` `'repo_context'` and combine into one: list options are unioned and any other option both set takes the later value; one passed to a run replaces the agent's.

## ReportStaleFiles

Tells the model when a file a `FileSystem` tool read or wrote has since changed or been deleted in the
workspace, by someone else (a user, another agent, a build step). It records each file's content hash from
`FileReadEvent` / `FileWrittenEvent` and, before each model request, reads the recorded files through
`ctx.workspace`; the mismatches are stated as a `StaleFilesState` (a `StatePart` under the key `stale_files`, with
the workspace's authority, its kind's `description` telling the model what the files are), listed under
`Changed:` and `Deleted:`, sent when the set of stale files changes and withdrawn once none is, and stated again
after a compaction. A file stays stale until the model reads or writes it again. The model's own writes and edits
refresh the record. Records are per conversation and workspace, in memory on the instance, so
a continued run hears about changes made between runs.

```python
from pydantic_ai_harness import FileSystem, ReportStaleFiles

capabilities = [FileSystem(), ReportStaleFiles(max_tracked_files=100, max_reported_files=20, max_checked_bytes=8 << 20)]
```

Before every request, each recorded file costs a sequential `realpath`, `stat` and read, most recent first, up to
`max_checked_bytes`; lower `max_tracked_files` on a slow remote workspace. A file whose real path changed since it
was read is skipped. Not supported under durable execution: the run fails at its start.

Two on one agent share the default `id` `'report_stale_files'` and combine into one, so each notice is sent once; one passed to a run replaces the agent's.

## Macroscope

`run_macroscope_review(base=None)` runs `macroscope codereview --raw` in the workspace and returns a
`MacroscopeReview` of `MacroscopeIssue` findings; the agent fixes them with its other tools. No extra,
but the `macroscope` CLI must be installed and signed in **inside the workspace**. Options: `base`,
`command='macroscope'`, `timeout=600.0`, `guidance` (`None` default text, `''` none), `id='macroscope'`
(keyword-only; capability and toolset id, so two with the same `id` merge or raise, and it works under
durable execution; a Temporal activity gets `timeout` + 30s). A review the CLI stopped early still returns
its findings, with `status='timed_out'` or `'interrupted'`. Pair with `Coder`
or `FileSystem`/`Shell`: `Agent(..., capabilities=[LocalWorkspace('.'), Coder(), Macroscope(base='main')])`.

## LocalStack

AWS CLI against emulated AWS. It does **not** use the run workspace: `aws` and `docker` run on the
agent's host. No extra. Tools: `aws_cli` (command without `aws` or `--endpoint-url`; argv, no shell)
and `localstack_health`.

`LocalStack(allowed_services=['s3', 'dynamodb'])` connects to an instance you started;
`LocalStack(manage_container=True)` starts a fresh Docker container per run on the `endpoint_url` port, so
concurrent runs must share one inside `async with agent:`. `allowed_services`/`denied_services` are mutually
exclusive. The default image needs `LOCALSTACK_AUTH_TOKEN` (forwarded automatically). The AWS CLI can read
and write host files (`file://`, `s3 cp`), but gets its own empty AWS config and credentials files instead of
`~/.aws/config` and `~/.aws/credentials`.

## See also

- https://pydantic.dev/docs/ai/harness/coder/
- https://pydantic.dev/docs/ai/harness/filesystem/
- https://pydantic.dev/docs/ai/harness/shell/
- https://pydantic.dev/docs/ai/harness/modal-sandbox/
- https://pydantic.dev/docs/ai/harness/e2b-sandbox/
- https://pydantic.dev/docs/ai/harness/render-sandboxes/
- https://pydantic.dev/docs/ai/harness/sprites-sandbox/
- https://pydantic.dev/docs/ai/harness/daytona-sandbox/
- https://pydantic.dev/docs/ai/harness/boxd-sandbox/
- https://pydantic.dev/docs/ai/harness/bedrock-agentcore-sandbox/
- https://pydantic.dev/docs/ai/harness/azure-container-apps-sandbox/
- https://pydantic.dev/docs/ai/harness/smol-sandbox/
- https://pydantic.dev/docs/ai/harness/boxlite-sandbox/
- https://pydantic.dev/docs/ai/core-concepts/workspace/#durable-execution
- https://pydantic.dev/docs/ai/harness/repo-context/
- https://pydantic.dev/docs/ai/harness/report-stale-files/
- https://pydantic.dev/docs/ai/harness/macroscope/
- https://pydantic.dev/docs/ai/harness/localstack/
- https://pydantic.dev/docs/ai/core-concepts/workspace/

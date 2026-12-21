# Pax

[![CI](https://github.com/pydantic/pydantic-ai/actions/workflows/ci.yml/badge.svg?event=push)](https://github.com/pydantic/pydantic-ai/actions/workflows/ci.yml?query=branch%3Amain)
[![PyPI](https://img.shields.io/pypi/v/pydantic-ai-pax.svg)](https://pypi.python.org/pypi/pydantic-ai-pax)
[![versions](https://img.shields.io/pypi/pyversions/pydantic-ai-pax.svg)](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_pax)
[![license](https://img.shields.io/github/license/pydantic/pydantic-ai.svg)](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/LICENSE)
[![Join Slack](https://img.shields.io/badge/Slack-Join%20Slack-4A154B?logo=slack)](https://logfire.pydantic.dev/docs/join-slack/)

A coding agent TUI built on the [Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/)
SDK's [`Coder`](https://pydantic.dev/docs/ai/harness/coder/), ready to run as it comes or
with a harness of your own. Pax is also a terminal
[interface](https://pydantic.dev/docs/ai/overview/interfaces/) for any
[Pydantic AI](https://pydantic.dev/docs/ai/) agent.

Pax is in beta, on the road to 1.0 alongside the Harness. If you try it out, please let us know
what you think in [our Slack](https://logfire.pydantic.dev/docs/join-slack/) or in a
[GitHub issue](https://github.com/pydantic/pydantic-ai/issues).

Pax reads your code, edits files, and runs commands, and you see every step as it
happens. Use the model you like: sign in with your ChatGPT or GitHub Copilot
subscription, or bring an API key for OpenAI, Anthropic, or another provider Pydantic AI
supports.

Pax is batteries included, and most of what it ships is the Harness's
[`Coder`](https://pydantic.dev/docs/ai/harness/coder/), already composed:

- [`FileSystem`](https://pydantic.dev/docs/ai/harness/filesystem/) for reading, writing and editing files, with
  [`Shell`](https://pydantic.dev/docs/ai/harness/shell/) for running commands
- [`SubAgents`](https://pydantic.dev/docs/ai/harness/subagents/) so the agent can delegate a task and keep its own context clear
- [`RepoContext`](https://pydantic.dev/docs/ai/harness/repo-context/) and [`AnnounceWorkingDirectory`](https://pydantic.dev/docs/ai/harness/announce-working-directory/) so it knows
  the repository it is working in
- [`ClearToolResults`](https://pydantic.dev/docs/ai/harness/compaction/) to keep a long session inside the context window
- [`ToolOutputLimits`](https://pydantic.dev/docs/ai/harness/tool-output-limits/) and [`RepairToolArguments`](https://pydantic.dev/docs/ai/harness/repair-tool-arguments/) for the
  rough edges of real tool use

Pax adds what a terminal session needs around that: the TUI and its plugins, sessions you can resume, and
model and account switching. Two defaults are worth knowing. **Pax runs in `/permissions auto` by default**
(backed by harness [`Permissions`](https://pydantic.dev/docs/ai/harness/permissions/)): file edits and most
commands run without asking, while commands that delete, push, rewrite history, use `sudo`, reach the
network, or install packages, and changes to Pax's own settings or the web orchestrator's state, ask first (a convenience rather than a
sandbox; `/permissions read-only` asks before every file write and command, and `/permissions full` runs
everything without asking). And Pax works in the directory you started it in until you run
[`/workspace`](https://pydantic.dev/docs/ai/pax/#sandboxes), which starts a conversation somewhere isolated
instead: a micro-VM on your own machine with [smol](https://pydantic.dev/docs/ai/harness/smol-sandbox/), or
a cloud sandbox with [Modal](https://pydantic.dev/docs/ai/harness/modal-sandbox/).


Everything in Pax is a plugin, the coding agent included, so you can add tools,
commands and menus without forking anything, or swap any piece out. Sandboxes and
workspaces are plugins too, so where the agent runs and where it works are yours to
choose. To run an agent of your own instead, use `pax --agent my_module:agent`, which
loads that agent on its own without Pax's plugins, unless you name some with `-x`.

![Pax in a terminal running anthropic:claude-opus-5-5: the PAX banner, a question about how a forecast is fetched, the tool calls it made with counts, a three-step answer, and the status row with the model, its context meter at 12k of 1m tokens and the cost](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/hero.png)


**Contents:** [Why Pax](#why-pax) · [Pydantic AI, the harness SDK, `Coder`, and Pax](#pydantic-ai-the-harness-sdk-coder-and-pax) · [Install](#install) · [First run](#first-run) · [Plugins](#plugins) · [Working with Pax](#working-with-pax) · [Sessions](#sessions) · [Sandboxes](#sandboxes) · [Models and accounts](#models-and-accounts) · [Pax Web](#pax-web-alpha) · [Pax in your own code](#pax-in-your-own-code) · [Make it yours](#make-it-yours) · [Reference](#reference)

## Why Pax

- **Your agent, in a coding terminal.** `pax --agent my_module:agent` runs an agent you wrote,
  with Pax's sessions and models around it; its file and shell tools use the workspace it brings.
  When it behaves, deploy the same object.
- **Everything is a plugin, the coding agent included.** Add tools, commands and menus without
  forking anything, or swap any piece out. Sandboxes and workspaces are plugins too.
- **Any model, any account.** Switch models mid-conversation, sign in to several accounts, and
  let a fallback chain move on to the next model when one fails with an error.
- **Run it in a sandbox.** `/workspace` starts a conversation inside a micro-VM on your machine or
  a hosted sandbox, with the same file and shell tools either way.
- **Fewer model turns with code mode.** The model calls many tools from one Python snippet
  instead of one per turn, and Pax runs each statement as the model writes it. Turn on
  speculative execution and it starts the read-only calls before the model reaches them.
- **Nothing gets lost.** Every conversation is saved: resume it, fork it into the background, or
  rewind it to an earlier prompt. `pax --resume-claude` and `pax --resume-codex` continue a
  Claude Code or Codex session, tool calls and sub-agents included, on any model.

Pax runs commands and edits files as you, outside any sandbox: by default,
[`/permissions auto`](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#permissions)
asks before commands that delete, push, rewrite history, use `sudo`, reach the network, or install
packages, and before changes to Pax's own settings or the web orchestrator's state, a convenience rather than a sandbox. Run it in a
project you trust, or in a [sandbox](#sandboxes).

## Pydantic AI, the harness SDK, `Coder`, and Pax

An agent on its own is a loop calling a model and tools. A **harness** is everything around that loop that makes it hold up on real work: the workspace it acts in, the tools, context management, recovery, guardrails, and the interface you steer it through. Four layers carry that idea; start with the one that matches what you are doing:

| Layer | What it is | Start here when |
|---|---|---|
| [Pydantic AI](https://pydantic.dev/docs/ai/) (`pydantic-ai`) | The agent framework: the agent loop, models from every major provider, tools, structured output, and the capability system | You are building an agent, or an LLM feature in your own application |
| [Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/) (`pydantic-ai-harness`) | The SDK you build a harness of your own from: workspaces, file and shell tools, memory, sub-agents, context management, and ready-made agents like `Coder` | Your agent needs to edit files, run commands, remember, delegate, or keep working through long runs |
| [`Coder`](https://pydantic.dev/docs/ai/harness/coder/) | A ready-made coding agent in one capability: file and shell tools, task delegation, repo instructions and context management. You supply the workspace it runs in, and any guardrails | You want a coding agent in your own code, to run, extend or swap parts of |
| [Pax](#install) (`pydantic-ai-pax`) | The TUI in front of `Coder`, and a terminal interface for any Pydantic AI agent; everything in it is a plugin, the coding agent included | You want to use a coding agent rather than build one, or run your own agent in a terminal |

Each package installs the one it is built on: `pydantic-ai-harness` installs `pydantic-ai-slim`, and `pydantic-ai-pax` installs `pydantic-ai-harness`. `Coder` supplies the tools, context management and recovery; you choose the workspace it runs in and any guardrails, and Pax is the interface in front of it. That is why either works without the other: build on `Coder` and never open Pax, or point Pax at an agent that is entirely your own. Neither is [`clai`](https://pydantic.dev/docs/ai/integrations/cli/), the legacy CLI that ships with Pydantic AI.

## Install

Pax needs Python 3.11 or newer. Install it with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install pydantic-ai-pax
```

This gives you the `pax` command (and `pydantic-ai-pax`, which does the same).
If `pax` doesn't start Pax right after installing, open a new terminal (or run `rehash`).
Some systems (including macOS and the BSDs) ship a `pax` archiver that can come first on your `PATH`:
if `pax` prints archiver errors or waits for input, run `pydantic-ai-pax` instead,
or the full path to the installed binary (`uv tool dir --bin` prints its directory).
That is a `uv tool install` of an application, not a library you add to a project. To try Pax
without installing it, run `uvx pydantic-ai-pax`.

**Faster first start (optional).** `uv tool install --compile-bytecode pydantic-ai-pax` spends
a little longer installing so the first start is quicker; `/update now` always installs this way whichever way you installed, and
`UV_COMPILE_BYTECODE=1` does the same for `uvx`.

Pax comes with the OpenAI, Anthropic, and Google SDKs. Every other model provider has a Pax
extra of the same name as its `pydantic-ai-slim` extra, such as `bedrock`, `groq`, or `typesafe`
(TypeSafe's Jev), and `/model` tells you which one when you pick the model. `all` installs every
provider and every `/workspace` provider but `local`:

```bash
uv tool install 'pydantic-ai-pax[groq]'
```

## First run

Open a terminal in your project and start Pax:

```bash
cd my-project
pax
```

You get the Pax banner, a prompt at the bottom, and a status row under it with the
model, the folder, and how much context the conversation uses. Type what you want and
press <kbd>Enter</kbd>.

The default model is `openai-codex:gpt-6-astra`, which runs on a [ChatGPT subscription](https://pydantic.dev/docs/ai/models/openai-codex/). Run
`/login openai-codex` to sign in, or pick another model with `/model`
([see below](#models-and-accounts)).

A few keys to know:

| Key | What it does |
|---|---|
| <kbd>Enter</kbd> | Send. While Pax works, <kbd>Enter</kbd> steers your message into the running turn at its next model request. |
| <kbd>Alt</kbd>+<kbd>Enter</kbd> (<kbd>Option</kbd>+<kbd>Enter</kbd>; <kbd>Ctrl</kbd>+<kbd>Enter</kbd> on [Windows](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#windows-terminal)) | Follow-up: while Pax works, queue your message as a separate turn after the current one. |
| <kbd>Esc</kbd> or <kbd>Ctrl</kbd>+<kbd>C</kbd> | Stop the current turn. Your draft stays; queued messages run next with a hand-over line, and a stray <kbd>Esc</kbd> within 1.5s warns instead of cancelling them. With nothing queued, automated wake-ups pause until you press <kbd>Enter</kbd> or send a prompt. |
| <kbd>Up</kbd> | Edit a queued message. <kbd>Esc</kbd> stops editing; clear it to remove it. |
| <kbd>Ctrl</kbd>+<kbd>N</kbd> | Steer the oldest queued message into the running turn, keeping your draft. |
| <kbd>Esc</kbd> <kbd>Esc</kbd> | Rewind to an earlier prompt ([see below](#rewind-a-conversation)). |
| <kbd>Ctrl</kbd>+<kbd>J</kbd> | Insert a newline, including when Shift+Enter arrives as plain Enter. On Windows it steers. |
| <kbd>F2</kbd> | With `input.questions=composer`, review a pending question or approval without losing your draft (configurable in `/input`). |
| <kbd>F4</kbd> | Queue actions: Edit, Remove, Steer, and persistent busy delivery mode (configurable in `/input`). |
| <kbd>Ctrl</kbd>+<kbd>V</kbd> | Paste an image from the clipboard. |
| <kbd>Ctrl</kbd>+<kbd>O</kbd> | Show or hide the full output of commands. Output already in the terminal's scrollback is shown on the alternate screen, which stays for the session. |
| <kbd>@</kbd> then <kbd>Tab</kbd> | Complete a file path. |
| <kbd>Ctrl</kbd>+<kbd>D</kbd> or `/exit` | Quit, and print the command that resumes the session. Pax lists unsaved queued messages as it quits. It reports undelivered steering when the turn ends. |

Run `/input` to configure send, steer, newline, question, and queue keys and choose Mac, PC, or neutral
labels. `/input test` safely shows the keys your connection actually reports; Ctrl+G
closes the test. Labels cannot recover modifiers lost over SSH. The defaults above
stay unchanged unless you remap them. Mac hints use Return and Option.

While a turn runs, Enter steers your message into it at the **next checkpoint**, after current
tool work and before the next feasible model request; older queued entries keep their own timing.
Alt+Enter (the steer key) queues the message as a follow-up **after the turn** instead. If the run
can no longer take steering, the message is queued after the turn and the footer says why;
nothing is dropped and no menu opens. Commands and `!` lines keep their own routing.
After an interrupted turn, Pax announces `Interrupted. Sending N queued message(s)...` and sends
consecutive plain queued prompts in one turn as separate user parts, stopping at a command,
`!` line, `$MODEL`/`+EFFORT` override, held edit, or hook cancellation. A stray Esc within 1.5
seconds of starting that queued turn warns (`Sending queued message(s). Press Esc again to cancel.`)
instead of cancelling it, and any cancelled turn preserves its submitted prompts in history.
F4 (configurable in `/input`) then `m` swaps the two keys' timing persistently. Held edits say
**Editing - won't send while you edit it** and do not count as pending.
See [Prompt area](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#prompt-area)
for queue ordering, Save/requeue, and Stop editing.

Type `/` to see every command, or `/help` for the full list.

Pax reads `AGENTS.override.md`, `AGENTS.md`, `CLAUDE.md`, or `.claude/CLAUDE.md` (the first that exists) from the folder you start it in and the folders above
it, then a subfolder's as it works there, and follows what they say (not yet on Windows). If
the folder has a `.env` file and you trust the folder, Pax loads it as its own configuration, such as API keys for its models (see
[API keys and environment variables](#api-keys-and-environment-variables)).

The first time you start Pax in a folder, it asks whether you trust the files in it, and lists
the instruction files and skills it found there. Answer **Yes** for your own
projects. **No**, the default, keeps the folder untrusted: the agent still reads, edits, and runs
code there, and instruction files and skills reach the model as the repository's, not yours
(your own files in your home, such as `~/AGENTS.md`, `~/AGENTS.override.md` and your
`~/.agents/skills`, stay yours; the folder's own agent folders are not loaded at all). Pax remembers
the answer for the whole repository, and `/trust` shows or changes it. The status row says `trusted`
or `untrusted`. See
[folder trust](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#folder-trust)
in the reference. Even in a trusted folder, Pax gives dependency folders such as `node_modules` and `vendor`, and git
submodules, no authority; `workspace.untrusted_paths` adds your own
([details](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#code-in-a-trusted-folder-that-is-not-yours)).

## Plugins

The coding tools are a plugin, and so are the integrations. `/plugins` lists them all:
press <kbd>Space</kbd> to turn one on or off, <kbd>c</kbd> to configure it, <kbd>r</kbd> to reload it, and <kbd>d</kbd> to
remove it. Changes apply from your next prompt, with no restart.

![The /plugins menu listing built-in plugins](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/plugins.png)

These are on from the start:

- `coder`: the file and shell tools, delegating tasks to sub-agents (on any saved `/model` model
  whose account or profile has credentials, or a configured sub-agent model menu), Agent Skills, and
  conversation search over saved sessions
  (`search_conversation_history`). A turn that reaches `run.request_limit` in the
  main run ends with a final answer instead of an error (reaching the limit inside a `delegate_task`
  child still raises). Separately enable a read-only `Review`
  specialist to review another directory; see [sub-agent models](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#sub-agent-models-and-review-directory).
- `ask_user`: questions from the model
- `repo_context`: reads `AGENTS.override.md`, `AGENTS.md`, `CLAUDE.md`, or `.claude/CLAUDE.md` from the folder, its parents, and subfolders
- `compaction`: summarises older messages, `/compact`, and `/auto-compact`
- `current_time`: tells the model today's date in your time zone
- `label_cross_model_history`: tells the model which earlier answers another model wrote, after `/model` or an import
- `refinement`: `/refine`, which has the model review and revise its last answer, and `/reflect`,
  which turns session and repo-history friction into proposed `AGENTS.md`, skill, hook, or plugin edits
- `system_one`: with `/set run.decision_model system-one:NAME`, the `system_one` tool and `smart_search`, judged by that decision model
- `detect_loops`: a nudge to change approach when the model repeats the same tool calls or responses
- `plugin_loading`: `load_plugin`, so the model can write a drop-in plugin and use its tools in the same run (asks first unless `/permissions full` with plan mode off)
- `diffs`: `/diffs`, a Git diff browser with review checkpoints and line notes for the prompt draft
- `persistence`: extra checkpoints so an interrupted session can recover
- `mcp`: MCP servers, managed with `/mcp`
- `notifications`: desktop or OSC 9 terminal notification when a turn finishes or input is needed
- `terminal_status`: OSC 7501 status reports, OSC 0 tab titles, and OSC 9;4 tab progress
- `observability`: traces to [Logfire](https://pydantic.dev/logfire), when you set a token

Turn on more when you need them, such as `planning` (a todo list the model keeps for the
conversation), `memory` (notes the model keeps for later sessions in the
same project), `github`, `linear`, `notion`, `slack`, `google_workspace`, `logfire_mcp`,
`web_search` (keyless web search; your queries go to [Keenable](https://keenable.ai)),
`browser` (drives your installed Chrome or Chromium via Chrome DevTools Protocol),
`macroscope` (local Macroscope code review with `/review`), `spend_limits`, which caps what
a run or a conversation spends, `advisor`, which lets the model consult a second model you
choose, and `pydantic_ai_docs` (Pydantic AI's docs on demand, from your checkout's `docs/` when
you work on Pydantic AI itself).
`pax --minimal` starts with only `coder`, `ask_user`, and `persistence`, for one launch. At
startup, Pax names each plugin it doesn't ship and the tools it adds.

To install a plugin, clone it from Git, name a plugin or a harness capability by its import
path, or drop a file in `~/.config/pydantic-ai-pax/plugins/`:

```text
/plugins add https://github.com/your-org/my-plugin.git
/plugins add exa pydantic_ai_harness.exa:ExaSearch '{"max_results": 8}'
```

The second line adds web search from
[Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/). It needs the `exa` extra and an `EXA_API_KEY`:

```bash
uv tool install pydantic-ai-pax --with 'pydantic-ai-harness[exa]'
export EXA_API_KEY=...
```

Plugins are Python code that runs as you, so only install ones you trust.

To write your own, read the [plugin authoring guide](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/writing-plugins.md).
Or ask Pax: it has a guide to its own plugin API, so you can ask it to "make a plugin
that adds a `/standup` command".

## Working with Pax

### Tool calls and diffs

Each tool call gets one line: the tool and what it worked on, as in the screenshot at
the top. When Pax edits or writes a file, you see the diff. A shell command adds one row
with its exit code and line count, such as `⎿ exit 0 · 23 lines`, in red when the
command fails. A failed or refused call of any tool gets a red row with the reason.
The rest of the shell output stays out of the way: press <kbd>Ctrl</kbd>+<kbd>O</kbd> to
show it under the row, or `/set display.tool_output true` to always print a preview; the
model always gets the full output. Consecutive file reads, searches, and listings share one
line, such as `● Explored 3 files, 2 searches`, and <kbd>Ctrl</kbd>+<kbd>O</kbd> lists each
call under it. To list fewer lines, `/set display.tool_calls grouped` counts calls in a row
instead, such as `● shell 4, grep 2`. That style prints no result rows. To keep your prompt
visible above the final reply on multi-step turns, `/set display.transcript compact` folds
thinking, intermediate text, tool calls, and file diffs into a bounded process summary that
<kbd>Ctrl</kbd>+<kbd>O</kbd> expands in full.

When a background shell command started by the model (`shell` in background mode or after a
foreground timeout, or `start_command`) finishes while Pax is idle, Pax starts one automated
turn that arrives unprompted and costs tokens, notifying the model so it can read the output
through its normal tools. Switching away with `/new` and returning with `/resume` in the same
process keeps the watch and delivers pending notices on resume; a restart or `/reload` drops
in-memory watches, after which the model inspects surviving jobs itself.

Press <kbd>Ctrl</kbd>+<kbd>B</kbd> during a turn to move a slow foreground tool call (or
foreground delegated tasks, all moved at once; a picker opens when a tool call qualifies alongside
other work) to the background
without restarting it. The turn finishes so queued prompts run right away, and the result is
delivered automatically when the call completes (waking an idle session). Open `/tasks` to
check status or stop a backgrounded tool call with <kbd>Ctrl</kbd>+<kbd>X</kbd> or `/tasks stop ID`
(which notifies the model). Closing or switching conversations cancels still-running calls and
writes unresolved or undelivered tool outcomes into saved history so resumed sessions see them.

A background delegated task's report that arrives after its turn ended, or while Pax is idle, also
starts one automated turn that arrives unprompted and costs tokens, with or without a terminal
(`--web` too). A report still undelivered 30 seconds after its task finished shows
`! N undelivered task reports` in the live panel until it is delivered. `/tasks` marks undelivered
rows and shows their report; a child's report whose parent task already finished reaches that
parent only when it is resumed.

### Questions from the model

When a task could go more than one way, the model can ask you instead of guessing. Pick
an answer with the arrow keys and <kbd>Enter</kbd>, or press its number. **Other** lets you type
your own answer. <kbd>Esc</kbd> declines; the model is told, and carries on with a choice it states.

To keep typing while questions and approvals wait, set `input.questions` to `composer` in `/input`.
Press <kbd>F2</kbd> (configurable in `/input`) to review a waiting question's choices; <kbd>F2</kbd> returns to your draft. Sending
your draft while a question waits offers **Answer this question** or **Queue follow-up**, with a
remember-my-choice option. It never approves tools: approvals require explicitly focusing their choices.

![The model asking which CI service to use, with three numbered choices](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/ask-user.png)

### Run a shell command: `!`

Start a line with `!` to run it as a shell command, without asking the model. The command and
its output are saved, so the model sees them on your next prompt. In a `/workspace` conversation it runs in
the sandbox. The prompt stays usable while it runs, with a row above it showing the command, its time and
latest output: <kbd>Esc</kbd> or <kbd>Ctrl</kbd>+<kbd>C</kbd> stops it, and <kbd>Ctrl</kbd>+<kbd>B</kbd> moves it to the
background. A `!` line typed during a turn starts at once and runs as in the background, so <kbd>Esc</kbd> and
<kbd>Ctrl</kbd>+<kbd>C</kbd> still stop the turn. A line running in the background shows its ID in its row, such as
`sh1`: `/tasks stop sh1` stops it. A line
that ran out of the transcript prints its last output lines when it ends. Keys go to Pax, not the command, except
at a password prompt such as `sudo`'s; a full-screen program such as `!vim` still gets the terminal, and `!!` gives
interactive programs, such as `!!python`, the whole terminal from the start.

![Running git log and the project's CLI with !](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/shell.png)

### Code mode and speculative execution

Code mode is on by default. The model writes one short Python snippet that calls many
tools, and Pax runs each statement as soon as it arrives, so a slow test run starts
before the model has finished writing.

Press <kbd>Ctrl</kbd>+<kbd>X</kbd> <kbd>Ctrl</kbd>+<kbd>S</kbd> to turn on speculative execution as well. Pax then starts file
reads and searches the moment their line appears. A row above the status line counts how
many early starts paid off, and the time they saved.

Install Pax with the `ipython` extra and run `/set run.code_mode_backend ipython` to use a
persistent local IPython kernel instead of the Monty sandbox. It runs Python on your machine with
your own permissions, not in a sandbox, so it requires `/permissions full`.

![A run_code call reading files, with the Speculative Execution row showing hits](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/code-mode.png)

### Rewind a conversation

Between turns, press <kbd>Esc</kbd> twice to open **Rewind conversation**. Pick an earlier prompt
and press <kbd>Enter</kbd>. Pax removes it and everything after it from the conversation, and puts
it back in the editor so you can change it. Rewinding does not undo changes to files.

![The rewind picker listing earlier prompts](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/rewind.png)

### Review changes: `/diffs`

`/diffs` opens a full-screen Git diff browser for the session's repository, during or between
turns. Cycle **All**, **Uncommitted**, and **Since review** with <kbd>Ctrl+V</kbd>, press
<kbd>Ctrl+A</kbd> to record a persistent review checkpoint so later openings show only new edits,
and press <kbd>Ctrl+N</kbd> on any diff line or file heading to leave a note. Closing `/diffs`
inserts each note into your prompt draft with its `path:line` anchor and surrounding diff context.

![The /diffs review browser showing changed files and an inline review note](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/diffs.png)

### Usage, cost, and `/compact`

`/usage` shows the tokens and cost of each turn, and `/cost` the total. Costs come from
public price data; a model without a price, like the scripted one in these screenshots,
shows `unknown`. Both answer at once, even while a turn runs, and cover the turns that
have finished.

When a response omits usage, `/usage` and `/cost` label known totals as lower bounds,
and the status row prefixes a known cost with `>=`.

When the conversation nears the model's context limit, Pax summarises older messages
for you. Run `/compact` to do it now, and add a note to say what the summary must keep,
such as `/compact keep the API decisions`. To choose when it happens, run `/auto-compact` and
press Space to step through the levels, or type it: `/auto-compact 70%` or `/auto-compact 150k`.

![/usage table, /cost line, and /compact reporting the tokens it saved](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/usage.png)

### Your own instructions: `/system-prompt`

`/system-prompt` shows what the model is told: Pax's instructions, your project's
`AGENTS.md`, and what your plugins add. Add instructions of your own and Pax sends them
with every prompt, in this and later sessions.

![The /system-prompt menu](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/system-prompt.png)

## Sessions

Every conversation is saved as you go, so you can leave one and come back to it, branch it, or
bring one over from another tool.

### Pick up where you left off: `/resume`

`/resume` opens a browser with your projects on the left
and their sessions on the right. Pax names sessions in the background so you can find
them, using your current model or a smaller `sessions.naming_model`; `/set sessions.naming false`
keeps the titles taken from each session's first prompt. Press <kbd>/</kbd> to search, <kbd>→</kbd> to read a transcript, and <kbd>Enter</kbd> to resume.
<kbd>a</kbd> archives a session you are done with, hiding it without deleting anything, and <kbd>h</kbd> shows archived ones.

![The /resume session browser with projects and named sessions](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/resume.png)

From your shell, `pax --resume` opens the same browser, and `pax --continue` (`-c`)
restores the most recent session in the current directory. `/resume claude` and
`/resume codex` continue a session you started in Claude Code or Codex, in the folder
it ran in. What that harness added to the session itself, such as Claude Code's
`<system-reminder>` blocks or Codex's environment context, comes in as data from an
`ImportedSource`: the model is told that harness
added it, and it isn't sent as instructions (see
[capability parts](https://pydantic.dev/docs/ai/capabilities/custom/#capability-parts)). Text you typed stays your prompt, even when it
starts with one of those tags. A session an older Pax imported and continued gets the same
treatment when you resume it.

When you quit, Pax prints the command that reopens the session you were in:

```text
Resume this session with:
pax --resume SESSION-ID
```

With `/web` running, the browser can open other sessions while this one runs. `/resume`
of one of them shows it here, even mid-turn, instead of copying it; the session you
left keeps running in the browser.

On Unix, `pax sessions` lists live sessions across your terminal tabs and processes,
including idle sessions and those waiting for an answer. It shows unique session-ID
prefixes and folder names without opening a session or starting a turn.
`pax sessions --json` prints each session's status, model, open wait and queue as one versioned record for scripts and supervisors.
`pax sessions send TARGET TEXT` messages one as a peer, never as you.
`pax sessions prune --older-than DAYS` deletes the step data of runs that finished more than DAYS ago,
keeping every saved conversation resumable; conversation search then no longer finds messages compaction
dropped from those runs. `pax sessions compact` stores the repeated parts of checkpoints saved before 0.81 once, as
newer ones do. See
[Sessions](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#sessions).

### Forking a conversation: `/fork`

`/fork` with no arguments opens a picker to branch the current conversation from any turn
into a new independent saved session while keeping the original resumable with `/resume`.
`/fork PROMPT` runs a copy of the conversation in the background while you keep working.
Add `@MODEL` to use a different model for it. When it finishes, Pax prints its answer
and the session to resume if you want to continue it.

![The answer of a background fork, printed when it finished](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/fork.png)

## Sandboxes

By default Pax works in the directory you started it in, as you. `/workspace` starts a new
conversation somewhere else instead: a micro-VM on your own machine, with [smol](https://pydantic.dev/docs/ai/harness/smol-sandbox/) or [BoxLite](https://pydantic.dev/docs/ai/harness/boxlite-sandbox/), or
a hosted sandbox with [E2B](https://pydantic.dev/docs/ai/harness/e2b-sandbox/), [boxd](https://pydantic.dev/docs/ai/harness/boxd-sandbox/), [Daytona](https://pydantic.dev/docs/ai/harness/daytona-sandbox/), [OpenSandbox](https://pydantic.dev/docs/ai/harness/opensandbox-sandbox/), [Modal](https://pydantic.dev/docs/ai/harness/modal-sandbox/), [Render](https://pydantic.dev/docs/ai/harness/render-sandboxes/), [Sprites](https://pydantic.dev/docs/ai/harness/sprites-sandbox/) or [Kubernetes](https://pydantic.dev/docs/ai/harness/kubernetes-sandbox/). The file and shell tools are the same either way, and `!`
runs your command inside the sandbox rather than on your machine.

The sandbox stands in for the launch directory for that conversation, and `/workspace delete`
removes it when you are done. A conversation stays in the sandbox its first turn ran in, and
forked, resumed and background copies open that same sandbox.

Some hosted sandboxes have a lifetime. Modal and Render sandboxes are terminated, with their files,
24 hours after they start. An E2B sandbox pauses after an hour, the longest E2B's Hobby plan allows:
a turn still running then fails, and the next turn resumes the sandbox with its files.

The sandbox's files take the folder trust of the folder you ran `/workspace` from: in an untrusted
folder, the copy's instruction files and skills reach the model as the repository's, not yours, and
its agent folders are not loaded, as they would not be on this machine. Once a sandbox conversation has run a turn, `/trust yes` does not raise its trust, for the rest of that
conversation, including resumes and forks; `/trust no` lowers it, and a new `/workspace` picks up the new decision.

The sandbox gets your branch, its unpushed commits and your uncommitted changes, untracked files
included. Your own checkout is not changed: the uncommitted files go into a commit made with a
temporary index that no branch points to. If your checkout is on GitHub, the sandbox clones from
GitHub signed in as you and only the commits that clone lacks are sent; any other checkout travels
whole.

`git` and `gh` inside the sandbox act as your `gh` login, and where that token sits depends on the
provider. With E2B, boxd, Daytona and OpenSandbox, the provider's proxy adds the token to GitHub
requests from outside the sandbox, which holds only a stand-in. With local smol and BoxLite, Modal,
Render, Sprites and Kubernetes, the token is saved in the sandbox, where anything run there can read
it, until the sandbox is deleted. Pax tells you which of the two you have when the sandbox starts.
If your origin is not on GitHub, pushing from the sandbox needs credentials the sandbox does not
have. For what a sandboxed workspace can and cannot reach, and for
running your own agent the same way, see [the workspace docs](https://pydantic.dev/docs/ai/core-concepts/workspace/#run-it-in-a-sandbox).

On Linux, `/workspace bubblewrap` is the lighter option: it keeps your conversations where they are and
runs the agent's commands and file tools in a [bubblewrap](https://pydantic.dev/docs/ai/harness/bubblewrap-sandbox/) wrapper around the folder,
where they can write only inside it. It needs the `bwrap` command, and is best effort, not a security
boundary: commands still run as you, can read your files, and share your network. `/workspace bubblewrap off`
turns it off. In `/permissions auto`, the status row says `auto mode (no sandbox)` while neither is in place.

## Models and accounts

### Pick a model: `/model`

`/model` lists the models you have added, with details for the highlighted one. Press
<kbd>Enter</kbd> to switch. The next prompt uses the new model, and the conversation carries on.

![The /model picker listing saved models](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/model.png)

You can also type a model name directly, such as `/model anthropic:claude-sonnet-4-6`.
<kbd>Tab</kbd> completes names. Highlight a model and press <kbd>Ctrl</kbd>+<kbd>D</kbd> to remove it from the list.

### Find a new one: `/model add`

`/model add` lists every provider, then that provider's models, with the context size and
price of each. Press <kbd>/</kbd> to search. Press <kbd>Enter</kbd> to use a model, or <kbd>Tab</kbd> to change its
settings first, such as reasoning effort or thinking.
Choose **Custom model...** to enter a provider, its model ID, and an optional display label,
then configure its endpoint, API key, and request settings in the same flow.

![/model add showing Anthropic models with context size and prices](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/model-add.png)

Each model keeps its own settings. Change them, or its display label, later with
`/model settings`. In `/model`, <kbd>Ctrl+E</kbd> opens model settings, <kbd>Ctrl+R</kbd>
changes the display label, and <kbd>Ctrl+Y</kbd> copies a model's saved settings to a new
model under a new ID, keeping its provider and account; a pooled (`@*`) model cannot
be copied, and another provider or account means adding the model by hand. Or use the
shortcuts: `/effort high` sets reasoning effort, and `/fast` picks the speed of Codex
models, ultrafast by default on the models that offer it.

To override the model or reasoning effort for one prompt only, include `$PROVIDER:MODEL`,
`$PROVIDER:MODEL+EFFORT`, or a bare `+EFFORT` (for example,
`$anthropic:claude-sonnet-4-6+high review this diff` or `+high explain this`). A bare `+EFFORT`
counts only as the first or last word of the prompt unless a `$MODEL` word is also present. The
override words are stripped before the prompt reaches the model, and your session model and saved
settings stay unchanged. Words that do not resolve (such as `$PATH` or `+1`) are left as text,
but a `$PROVIDER:MODEL` word for a provider Pax knows whose credentials are missing or signed out
fails the turn instead of passing through.

Pax also includes `orcarouter`, `refuseless`, `synthetic` (synthetic.new), and
`deepinfra`. Use `/login PROVIDER` for an API key, then `/model PROVIDER:MODEL_ID`,
or set the service's `PROVIDER_API_KEY` environment variable. See the
[hosted provider reference](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#orcarouter-refuseless-synthetic-and-deepinfra)
for endpoints, named accounts, and per-model overrides.

### Sign in: `/login` and `/accounts`

`/login openai-codex` signs in with your ChatGPT subscription. `/login github-copilot`
signs in with GitHub Copilot. Neither needs an API key.

`/accounts` shows every account you are signed in to, grouped by provider, with usage
limits where the provider reports them. Press `a` to add an account, `r` to rename one,
`[` and `]` to change the order, and `d` to sign out. To share the accounts, their order,
and fallback chains with a team or CI, set `accounts.list` and `models.chains` instead.

![/accounts listing signed-in accounts by provider](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/accounts.png)

A second account of the same provider is a profile, written `PROVIDER@PROFILE`:

```text
/login openai-codex@work        # a second ChatGPT account
/login openai@work              # an OpenAI API key, saved for this profile
/model openai-codex@work:gpt-6-astra
/model openai-codex@*:gpt-6-astra   # every signed-in Codex account, in /accounts order
```

A plain `PROVIDER:MODEL` runs on the provider's default account. With `PROVIDER@*:MODEL`,
or `/set accounts.pool true`, a model runs on the first account and moves to the next when it
hits a rate or usage limit.

### Fallback chains

A fallback chain tries several models in order, such as Codex first and Claude after it.
Make one in the `/model` picker with **New fallback chain...**, then select it like any
other model. It shows up as `chain:NAME`.

Pax streams every turn in a session, so a chain moves on when a model fails with an error,
while a refusal or an answer cut off at the token limit arrives as it is: a stream's finish
reason is only known once it has been streamed.

A task Pax delegates to another model falls back the same way. Chains are built on
[`ModelFallback`](https://pydantic.dev/docs/ai/capabilities/model-fallback/).

### API keys and environment variables

For providers that use an API key, set the usual environment variable before you start
Pax, such as `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. You can also put them in a `.env`
file in the folder you start Pax in: it is Pax's own configuration, and Pax loads it only when that folder is
trusted (for a repository, its main checkout), whatever the session's workspace is: at startup for a folder saved
as trusted, or right after you answer **Yes** at the trust question for an undecided one (which lists the `.env`'s
variable names, never their values). Otherwise it is not loaded, with a notice.
Trust in your home folder or the filesystem root is never saved, so a `.env` there loads only after a **Yes** in a
terminal session started there; set its variables in your environment to have them in every run.
Only that folder's own `.env` is read, never a parent's, nor one in a folder `--worktree` or `--resume` moves to; to
use another `.env`, source it before starting Pax. Variables already set in your shell win, and a `.env` cannot
move Pax's own folders, pick its browser or set its telemetry endpoint, so its `XDG_CONFIG_HOME`, `XDG_STATE_HOME`,
`HOME`, `USERPROFILE`, `HOMEDRIVE`, `HOMEPATH`, `CHROME_PATH` and `LOGFIRE_BASE_URL` are ignored.
`PYTHON_DOTENV_DISABLED=1` skips `.env` files entirely.

Commands the model starts, such as the agent's shell commands, don't inherit variables Pax loaded
from a `.env`, nor the API keys of OpenAI, Anthropic, Google, OpenRouter, Pydantic AI Gateway, OrcaRouter, Refuseless,
Synthetic and DeepInfra, wherever they come from. Other keys you export before starting Pax, such as
`MISTRAL_API_KEY`, pass through. The same goes for `!` lines that
run in a conversation's sandbox or other workspace. Commands you type yourself, a local `!` or `!!` line
and your `$EDITOR`, run as you and see the full environment.

`/keys` keeps named API keys in an encrypted store. OpenAI- and Anthropic-compatible server and OpenRouter connections,
`/login PROVIDER@PROFILE`, a model's `api_key` in `/model settings`, and plugins such as
Linear and Notion can use a saved key by name, so you change it in one place. The names are labels: Pax does not set them as
environment variables. Press <kbd>a</kbd> to add a key, <kbd>Enter</kbd> to replace one, <kbd>r</kbd> to rename, and
<kbd>d</kbd> to delete. Values are never shown.

In `/model settings`, choose **API Key** to select a saved key or **Add an API key**
to name and enter a new one. Creating a key selects it for that model. Press
<kbd>Esc</kbd> to keep the current choice, or reset the row to use the default credential.

![/keys listing saved API key names](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/keys.png)

See [Models and their settings](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#models-and-their-settings),
[Several accounts and fallback chains](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#several-accounts-and-fallback-chains),
and [Environment variables](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#environment-variables)
in the reference for everything else, including compatible servers and OpenRouter.

## Pax Web (alpha)

Pax Web is in alpha: it changes faster than the terminal and some things do not work yet.

`pax --web` drives Pax from your browser. Click any session in the sidebar and it
opens live, even while others run: each works in its own folder, with its own queued
prompts and running turn, and a dot shows which ones are running or waiting for you.
Esc stops only the session you are looking at. A session left idle for an hour
closes; it stays saved, so click it to pick it up again. See
[Several sessions in the web UI](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#several-sessions-in-the-web-ui-alpha).

## Pax in your own code

- `pax "Explain this repository"` (or `pax -p ...`) runs one prompt and prints only the answer, as JSON when the output is not a string.
- `pax --agent my_module:agent` chats with your own Pydantic AI agent, with the agent and deps a
  factory function returns, or with an [agent spec](https://pydantic.dev/docs/ai/core-concepts/agent-spec/) file (`pax --agent agent.yml`);
  add `--web` to chat with it in your browser.
- `pax acp` serves Pax's coding agent to an editor such as Zed over the Agent Client Protocol.
- `open_stock_agent(...)` gives your Python code Pax's coding agent, without the terminal.
- `chat(agent, deps=...)` opens the Pax terminal on any agent.

You can also skip Pax and use what it is built on. [`Coder`](https://pydantic.dev/docs/ai/harness/coder/) is a capability like any
other, so adding it to an agent of your own gives that agent the same file, shell and context
tools Pax drives, with no terminal involved:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import Coder

agent = Agent(
    'anthropic:claude-sonnet-5-5',
    capabilities=[LocalWorkspace('.'), Coder()],
)
```

See [Using Pax from code](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#using-pax-from-code)
in the reference.

## Make it yours

### Settings: `/set`

`/set` lists every setting with its value, its default, and what it does. Changes save
and apply right away. You can also type one directly, such as
`/set display.thinking false`.

![The /set menu](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/set.png)

### Colours: `/theme`

`/theme` previews each palette on a sample conversation before you pick it. `default`
keeps Pax's usual colours and leaves your terminal's palette alone. On a light terminal
background it uses darker shades that stay readable on it.

![The /theme picker previewing tokyo_night](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/theme-tokyo-night.png)

![The /theme picker previewing github_light](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/theme-github-light.png)

### The working animation: `/spinner`

`/spinner` picks the animation that runs while Pax works, with a live preview. Use `-`
and `+` to change its speed. Add your own in `spinners.json`; `/spinner init` writes a
starter file.

![The /spinner picker](https://raw.githubusercontent.com/pydantic/pydantic-ai/main/src/pydantic_ai_pax/docs/images/spinner.png)

## Reference

The [reference](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md)
covers everything in detail:

- [Commands](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#commands),
  [command-line options](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#command-line-options),
  [settings](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#settings),
  [environment variables](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#environment-variables-at-a-glance),
  and [files](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#files)
- [Models and accounts](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#models-and-accounts):
  per-model settings, Codex, Copilot, compatible servers, OpenRouter, and saved keys
- [The prompt](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#the-prompt):
  keys, images, history, and `!` commands
- [Sessions](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#sessions):
  `/resume`, `/fork`, and Git worktrees
- [Plugins and integrations](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#plugins-and-integrations):
  MCP, notifications, herdr, Agent of Empires, and telemetry
- [The plugin guide](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/PLUGINS.md):
  installing, managing, and the built-in plugins
- [Writing plugins](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/writing-plugins.md):
  every plugin method, event, and rule

The screenshots are real Pax sessions. Every shot but the hero at the top uses a scripted model
(`demo:tour`), so they need no account and cost nothing: run
`src/pydantic_ai_pax/scripts/screenshots/capture.sh` to make them again. The hero shows a real
`anthropic:claude-opus-5-5` turn; the top of `capture.sh` says how to re-render it.

### Where Pax keeps things

Your settings, saved sessions, and plugins live in `~/.config/pydantic-ai-pax/`, or in
`$XDG_CONFIG_HOME/pydantic-ai-pax/` if you set `XDG_CONFIG_HOME`:

- `config.db`: settings, saved models, plugin choices, and which folders you trust
- `sessions.db`: saved conversations
- `plugins/`: plugins you drop in
- `input-history`: what you typed, for the <kbd>↑</kbd> arrow

Bookkeeping that isn't a preference, such as your workspaces and which Pax processes are running, lives in
`~/.local/state/pydantic-ai-pax/`, or `$XDG_STATE_HOME/pydantic-ai-pax/`.

Sign-ins and API keys are encrypted, with the key kept in your system keychain. Without a
keychain, they are saved unencrypted in a file only you can read. A
repository can also pin settings for everyone who works in it with a
`.pax/settings.json` file. See [files](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#files)
and [project settings](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#project-settings)
in the reference.

Under `/permissions auto` or `read-only`, the agent asks you before it changes your Pax folder, the web
orchestrator's chat file or workspace registry, a project's `.pax/` folder, your Git config, or a repository's `.git/hooks/` or Git config, by a file edit or a shell command that names
them, and before it runs `pax config set` or `pax plugins enable`. This is a best-effort check, not a
sandbox: see [permissions](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#permissions)
in the reference.

### Updating

Run `/update` to see whether a newer Pax is out, and choose **Update…** to install it.
`/update now` installs without asking, and `pax update` (or `pax --update`) does it from your shell and exits
(on Windows, use `/update now` instead).
Pax installs the newest build, then restarts into it with the same conversation open.
In the web UI, **Update…** in Settings › About installs from any session's page, and the
restart reopens the session the terminal shows, or under `pax --web`, the one Pax started with.
While other live sessions run turns, as ones the browser opened can, `/update now`
and `/reload` ask you to try again when they finish; bare `/update` still shows the
menu. Installs and reloads restart Pax in the folder it started in, or the one a resumed
Claude Code or Codex session moved it to, so a session from another folder shown in the
terminal cannot run them. While another `pax` process
runs from the same install, updating would break it, so Pax asks you to quit it first.

When a newer build is out, the status row tells you, for example
`update 0.76.0: /update`. Pax checks once at startup and again when you change channel.
It shows nothing when you are offline. On `stable`, a `uv tool` install asks Pydantic AI's
[version check](https://pydantic.dev/docs/ai/production/network-requests/#the-version-check) at most once a day, and PyPI when the check can't answer.
With `PYDANTIC_AI_NO_VERSION_CHECK` or `DO_NOT_TRACK` set, Pax never checks on its own.

There are two channels. Pick one with `/set updates.channel`:

- `stable` (the default): the newest release on PyPI.
- `main`: the newest build of the `main` branch, for trying fixes and features before
  they are released. The status row names the build by its commit.

```text
/set updates.channel main
/update now
```

`/update now` works when Pax was installed with `uv tool install`. On Windows, Pax closes
first and installs in a new PowerShell window; start `pax` again when it is done.
`/update now` reinstalls `pydantic-ai-pax` with the extras you installed it with, but without
`--with` packages, so add those again afterwards. See
[Updating](https://github.com/pydantic/pydantic-ai/blob/main/src/pydantic_ai_pax/docs/reference.md#updating)
in the reference for the details.

## Legacy CLI

Pydantic AI also ships `clai`, pronounced "clay", the command line interface that came before Pax.
It is deprecated and will be removed in Pydantic AI v3. Pax replaces it: `pax --agent module:agent --web`
serves your agent in the browser like `clai web`, `agent.to_cli_sync()` opens Pax when it is installed,
and `pax "..."` or `pax -p ...` runs one prompt and prints only the answer.

Run it without installing anything:

```bash
uvx clai
```

It starts an interactive session, or answers a single prompt if you pass one. Its slash commands,
streaming behaviour and flags are on the reference page below.

Where Pax differs: Pax is a coding agent with a workspace, permissions, sub-agents and sessions,
and it runs any agent you write with `pax --agent`. `clai` is a chat prompt with tools. If you are
choosing between them for something new, choose Pax.

**[The Legacy CLI page](https://pydantic.dev/docs/ai/integrations/cli/) is the reference**: every flag, choosing a model, loading MCP
servers from a configuration file, running a custom agent, and reusing message history.

---
title: Shell
description: Give a Pydantic AI agent shell command execution with allow/deny controls, environment scrubbing, and managed background processes.
---

# Shell

`Shell` gives an agent the ability to run shell commands, with allow/deny
controls, environment scrubbing, and managed background processes. It exposes
command-execution tools that run in the agent's workspace, with background
processes that keep running across the runs of a conversation.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/shell/)

```mermaid
flowchart TB
    accTitle: Shell: run commands in the workspace, with guardrails
    accDescr: The model calls Shell tools, such as run_command and start_command, and gets results. Before a command runs, the capability checks the executable, shell operators and interactive commands. A passing command runs as a process in the workspace, with its working directory and environment, and one in denied_commands, such as rm by default, is rejected and the model gets a retry.
    model(["model"])
    shell["Shell()<br/>run_command,<br/>start_command"]:::capability
    checks["checks the executable,<br/>shell operators and<br/>interactive commands"]:::capability
    process["workspace process<br/>its working directory<br/>and environment"]:::external
    rejected["denied_commands,<br/>such as rm by default:<br/>the model gets a retry"]:::blocked
    model <-->|"tool call, result"| shell
    shell -->|"before it runs"| checks
    checks -->|"runs"| process
    checks -.-x|"rejects"| rejected
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## The problem

Agents frequently need to run a build, a test suite, a linter, or a quick
`grep`. Doing that well takes subprocess handling: streaming output, timeouts,
truncation, killing runaway process groups, and tracking background jobs across
runs.

`Shell` handles all of this in one [capability](../capabilities/overview.md):
configurable allow/deny lists, output truncation tuned to keep the useful tail,
optional sticky working directory, environment control that can keep host
secrets out of spawned commands, and background processes the model can check
and stop by ID.

## Usage

Pass `Shell` to an `Agent` via the `capabilities` parameter, with the directory
the commands run in:

```python
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai_harness import Shell

Path('./workspace').mkdir(exist_ok=True)
agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[Shell(working_dir='./workspace', allowed_commands=['ls', 'cat', 'rg'])],
)

result = agent.run_sync('List the Python files and summarize the largest one.')
print(result.output)
```

`Shell()` alone works, with the built-in destructive-command denylist on.

## Where commands run

Commands run in the run's [workspace](https://pydantic.dev/docs/ai/core-concepts/workspace/):
on your machine with `LocalWorkspace`, or in a sandbox. A run without a
workspace fails at its start. Commands start in the workspace's working
directory. To run them in a subdirectory, pass `Shell(working_dir='./repo')`:
shorthand for adding `LocalWorkspace('./repo')` (`WindowsWorkspace` on Windows)
next to `Shell()`. Use the workspace capability instead to set its `env`,
`read_only` or `authority`, or to use a sandbox: a run that has another
workspace as well fails at its start rather than picking one. A read-only
workspace can't run commands, so `Shell` offers no tools for that run.

[Why the workspace is a separate capability](../workspace.md#why-the-workspace-is-a-separate-capability) explains why none is picked for you.

## Tools

`Shell` contributes four tools by default, plus the opt-in persistent `shell` tool:

| Tool | Purpose |
|---|---|
| `run_command` | Run a command synchronously and return labelled stdout/stderr plus exit code. Honors a per-call or default timeout. |
| `start_command` | Launch a long-running command (server, watcher) in the background; returns an ID. |
| `check_command` | Report the status and accumulated output of a background command. |
| `stop_command` | Terminate a background command and return its final output. |
| `shell` | Opt-in: run a command in `foreground` (wait up to `timeout`, then hand back the still-running process) or `background` mode. Returns the PID and the paths of its output log and JSON status file. |

`run_command` accepts an optional `timeout` argument that overrides
`default_timeout` for a single call. `check_command` and `stop_command` take the
`command_id` string returned by `start_command`.

Output is labelled with `[stdout]` / `[stderr]` markers and an `[exit code: N]`
line on non-zero exit. When it exceeds `max_output_chars` the **tail** is kept
(the head is dropped), so errors, stack traces, and the `[stderr]` section,
which all land at the end, survive truncation. Background command status and
exit metadata follow the captured output so they remain in the retained tail.

## Command controls

Two mutually exclusive lists decide which executables may run, plus filters for
shell operators and interactive commands:

| Field | Effect |
|---|---|
| `allowed_commands` | If non-empty, only these executables may run (allowlist). |
| `denied_commands` | These executables are always rejected (denylist). |
| `denied_operators` | Shell operators (e.g. `>`, `>>`, `\|`) that are rejected when present. |
| `allow_interactive` | If `False` (default), commands that expect a TTY (`vi`, `sudo`, `ssh`, ...) are blocked. |

`allowed_commands` and `denied_commands` are mutually exclusive: set one, not
both. Setting non-empty values for both raises a `ValueError` when the toolset
is constructed. `denied_commands` defaults to a list of destructive commands
(`rm`, `rmdir`, `mkfs`, `dd`, `format`, `shutdown`, `reboot`, `halt`,
`poweroff`, `init`). The executable name is extracted with `shlex`, so arguments
don't bypass the check.

An empty `allowed_commands` collection does not select allowlist mode: the
configured `denied_commands` (by default the built-in denylist) remain active.
Pass `denied_commands=[]` to disable command-name filtering.

A denied command is returned to the model as a
[`ModelRetry`](../tools-advanced.md#tool-retries), not a hard error:
the run continues and the model can pick an allowed command instead. So does
every other failure the model can act on:

- a working directory an earlier command deleted or replaced with a file
- a command the operating system refuses to spawn because it holds a NUL byte or
  a character the operating system cannot encode
- a command too long for the operating system to start (on a local workspace the
  model is asked to write it to a file and run that instead; a remote one passes
  on the shell's own error)

Failures the model can do nothing about abort the run:

- a host that cannot allocate a process
- an application-supplied `env` too large to start even a short command
- an invalid character in an application-supplied `env`
- a workspace that is gone

A command that runs past its timeout returns its output so far, ending in
`[Command timed out after Ns]`.

!!! warning "Best-effort, not a security boundary"
    `allowed_commands` is a guardrail against accidents.
    Validation checks only the first token, and allowlisted commands such as
    `python`, `git`, `uv`, and `make` can spawn arbitrary processes. A model that
    wants to work around the allowlist can. For untrusted work, give the run an
    isolated workspace, such as a [Modal sandbox](modal-sandbox.md) or a container,
    so commands run there instead of on the agent's machine.

## Limit files written by commands

Set `Shell(max_file_bytes=10_000_000)` to bound the size of each regular file
written by `run_command` and `start_command`, including redirected output and
background stdout/stderr logs. `None` (the default) adds no limit. This is
separate from `max_output_chars`, which bounds the returned tool result.

The limit covers the command and every process it starts, rounded up to whole
512-byte or 1 KiB blocks. If the workspace's own limit is lower, the command
fails with `Unable to apply max_file_bytes.` It can't be combined with
`persist_cwd=True` or `tools=['shell']`.

A process killed by the file-size signal gets a diagnosed tool result; other
nonzero exits include the configured limit as context because programs can
catch the write error and choose their own exit code. The agent can reduce its
output and retry. Background failures appear in `check_command` or
`stop_command`. Commands that handle the error and exit successfully cannot be
diagnosed from their exit status. Results still obey `max_output_chars`.

This is a per-file bound, not a disk quota or a sandbox: it does not remove
partial files, shrink existing files, or prevent creating many smaller files.
Use filesystem quotas or OS isolation for aggregate disk protection and
untrusted commands. No additional telemetry spans are emitted; the existing
tool-call result carries the failure and limit context.

## Limit command logs

The output logs of `start_command` and `shell` commands are bounded by
`Shell(max_log_bytes=...)`, 100 MB by default. Each log is checked once a
second while a command runs and once more when it ends; a log past the limit
is emptied and gets the notice
`[Log exceeded max_log_bytes=<n>; earlier output was cleared.]`. The command
keeps running, so a dev server that logs a lot is not stopped, and later output
is logged as usual. Pass `max_log_bytes=None` to turn it off.

This also stops a command that reads its own log, such as
`cat .pydantic-ai-harness/shell/*/output.log | grep failed`. Its output is
appended to a log it is still reading, so without a limit it never reaches the
end and the log grows until the disk is full. Once the log is emptied, the
command reads to the end and exits.

Unlike `max_file_bytes`, this works with `tools=['shell']` and only applies to
the logs, not to files the command writes. A log can grow by up to one second
of output past the limit before it is emptied. No telemetry spans are emitted
for a clear: it shows as the notice in the log and, when it happens while a
`shell` call waits, as `truncated=True` on its finished event.

## Environment control

A command gets the workspace's environment plus `Shell(env=...)`.
`LocalWorkspace` passes on your `PATH`, `HOME`, `LANG`, `LC_ALL` and `LC_CTYPE`
and nothing else; a sandbox has whatever its provider configures. Three fields shape what `Shell` adds:

| Field | Effect |
|---|---|
| `env` | Variables added to every command's environment, on top of the workspace's own. |
| `denied_env_patterns` | Glob patterns (`fnmatch`) for variable names dropped from `env`. Mirrors `denied_commands`. |
| `secret_env` | Secrets added like `env`, with their values masked in what the tools return, or a function of the run context that returns them. |

`denied_env_patterns` filters `Shell(env=)` only, not `LocalWorkspace(env=)`, so
you can build `env` from a larger mapping and drop sensitive names on the way in.
Leaving both unset adds nothing.

```python
from pydantic_ai_harness import LLM_API_KEY_ENV_PATTERNS, Shell

# Add only the variables commands need.
Shell(env={'PYTHONUNBUFFERED': '1'})

# Or start from a larger mapping and drop LLM credentials from it (other secrets still pass).
app_env = {'PYTHONUNBUFFERED': '1', 'ANTHROPIC_API_KEY': 'sk-...'}
Shell(env=app_env, denied_env_patterns=LLM_API_KEY_ENV_PATTERNS)
```

`LLM_API_KEY_ENV_PATTERNS` covers common provider prefixes (`ANTHROPIC_*`,
`GATEWAY_*`, `GEMINI_*`, `GOOGLE_*`, `OPENAI_*`, `OPENROUTER_*`) plus
`PYDANTIC_AI_GATEWAY_API_KEY`. It targets LLM credentials only; it does not
cover other host secrets (a `LOGFIRE_TOKEN`, a GitHub token, cloud credentials),
and its prefixes are coarse, so `GOOGLE_*` also strips non-credential vars like
`GOOGLE_APPLICATION_CREDENTIALS`. Treat it as a starting point and add your own
patterns.

`secret_env` is for credentials the application injects for commands to use, such as a per-job
token. Each value reaches commands like `env`, unfiltered by `denied_env_patterns`, and is
replaced with `[REDACTED:<name>]` in tool results and retry or failure messages before the model
sees them:

```python
from pydantic_ai_harness import Shell

Shell(secret_env={'DEPLOY_TOKEN': 'tok-...'})
```

When each run needs its own secrets, such as each user's token, pass a function that takes the
run context and returns them. It can be sync or async:

```python {names="defined" run_agent="agent"}
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import Shell


@dataclass
class Deps:
    deploy_token: str


def secret_env(ctx: RunContext[Deps]) -> dict[str, str]:
    return {'DEPLOY_TOKEN': ctx.deps.deploy_token}


agent = Agent(
    '{{ anthropic:large }}',
    deps_type=Deps,
    capabilities=[LocalWorkspace('.'), Shell(secret_env=secret_env)],
)
```

The function is called on each tool call, so keep it cheap, and return the same values for the
whole run: when a run checks on a background command, its output is masked with that run's values.
Runs that share one agent each get their own secrets. Under [durable execution](../durable_execution/overview.md)
the function runs with the tool call, so on Temporal it runs in the activity, with the run context
rebuilt there: read only what that context carries, such as `ctx.deps`. A function can't be set from an [agent spec](../agent-spec.md).

Masking replaces exact occurrences of each value in what the tools return. It guards against a
secret printed by accident, not against a command that transforms it (`base64`, `rev`, `cut`, JSON
escaping) or splits it between stdout and stderr. That includes a command the model writes on
purpose to reveal it. A short or common value, such as `1` or `true`, is masked everywhere it
appears. A command can also put a secret where the model reads it unmasked, such as a file or a
`shell` log it opens with a file tool. The `shell` tool's output events are masked like its
result, but the command in its start event is not. In three cases the events can leave out text
at the end that may be the start of a secret: the command is still running at its timeout, its
output passes the event limit, or its log is cleared. Empty values are not masked.

None of these is a security boundary: with `LocalWorkspace`, a command can still read
your process's environment and your files. Use a sandbox for untrusted commands.

## Background processes

`start_command` starts the command in the background inside the workspace and
returns an ID. Its output is logged under `.pydantic-ai-harness/shell/` in
the working directory, which is git-ignored. Use `check_command(command_id)` to
poll and `stop_command(command_id)` to terminate and collect final output: the
whole process group gets `SIGTERM`, then `SIGKILL` after a grace period. A
command stopped by `SIGTERM` reports `[exit code: 143]`.

A background command is not tied to the run: a conversation spans several
runs, so a later run on the same workspace can check or stop it by its ID. It
keeps running until it exits, `stop_command` stops it, or the workspace ends.

Each job a run starts, with `start_command` or the `shell` tool, is listed on the run's
[in-flight work](../capabilities/custom.md#in-flight-work) as `'detach'` work of kind `'shell_job'`,
under its command ID, so a UI or capability can show it. A `shell` job's command ID is the name of its job
directory, the parent folder of the `Output:` and `Status:` paths in the result. The run never waits for it
or cancels it. The entry settles when `check_command` or a foreground `shell` call sees the job exit, or when `stop_command`
stops it. A job checked or stopped by a later run isn't settled on the earlier run's list, and a `shell` job
still running when its call returns stays listed until the run ends. Nothing is listed when the tool runs
inside a durable unit, such as a Temporal activity, or anywhere else `ctx.in_flight` isn't available.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import Shell

agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[
        LocalWorkspace('./app'),
        Shell(allowed_commands=['npm', 'curl']),
    ],
)

result = agent.run_sync(
    'Start the dev server with `npm run dev`, wait for it to boot, '
    'then curl http://localhost:3000/health and report the status.'
)
print(result.output)
```

`stop_command` signals the entire process group, including children left after
the wrapper exits, then removes the job's output files. When the command took
write permission away from `.pydantic-ai-harness/shell/` (as `chmod -R a-w .`
does), the job's directory stays behind and the result ends with
`[job directory not removed: permission denied]`. In a workspace without
`setsid` where the job cannot get a process group of its own, only the wrapper
process is signalled, which does not stop the command or its children.

To have a command's output sent to the model when it ends, instead of the model polling, run
`run_command` in the background with [`BackgroundTools`](background-tools.md):

```python
from pydantic_ai_harness import BackgroundTools, Shell

capabilities = [Shell(), BackgroundTools(tools=['run_command'])]
```

The model gets a started message at once and the command's output as a follow-up
message when it exits, within its `timeout`; the run waits for it. To hear
when a process prints something, have the command wait for it, such as
`until grep -m1 ERROR server.log; do sleep 1; done`. Commands read stdin at end of
file: there is no tool to write to a running command's input.

Background commands and the `shell` tool keep their status and output in files, which needs `mv` and `base64` on the workspace's `PATH`. Without them the call fails at once and names the missing tool.

### Watching background jobs from a host

`Shell` does not wake an agent on its own when a background command exits. Instead, `Shell` emits `CommandBackgroundedEvent` (carrying an in-process `BackgroundShellJob` handle, excluded from serialization) whenever `start_command` or `shell` (in background mode or after a foreground timeout) leaves a job running, and `CommandCollectedEvent` when `check_command` collects a finished job or `stop_command` stops one.

A host (such as a CLI or session runner) can attach `ShellJobWatcher` from `pydantic_ai_harness.shell` (also exported from `pydantic_ai_harness`) and its `ShellJobWatcher.reports()` delivery capability:

| Export | Role |
|---|---|
| `CommandBackgroundedEvent` | Stream event emitted when `shell` or `start_command` leaves a job running (`job_id`, `command`, `pid`, `launch_tool`, `output_path`, `status_path`, and in-process `job`). |
| `CommandCollectedEvent` | Stream event emitted when `check_command` collects a finished job or `stop_command` stops one (`job_id`). |
| `BackgroundShellJob` | Protocol for a watched job (`job_id`, `command`, `pid`, `launch_tool`, `tool_call_id`, `conversation_id`, `output_path`, `status_path`, `status()`, and `is_alive()`). |
| `ShellJobWatcher` | Host-owned watcher polling `status()` (with throttled `is_alive()` checks via `liveness_check_interval`), queuing notices per conversation, and calling an injected `wake()` when idle. |
| `ShellJobFinishedPart` | `InstructionCapabilityPart` (`namespace='shell'`, `name='job_finished'`) telling the model a job exited so it reads output through its normal tools (`check_command` or reading the log), keeping all `after_tool_execute` hooks and guardrails in the path. |
| `ShellLaunchTool` | `Literal['shell', 'start_command']` naming which tool launched the job. |
| `ShellJobReports` | `ShellJobWatcher.reports()` delivery capability: enqueues job notices as `'asap'` at run start and `'when_idle'` before a run ends, acknowledges them on `EnqueuedMessagesEvent`, settles jobs on `CommandCollectedEvent`. A notice the run's `message_history` already holds, as a failed run's saved request does, is settled rather than queued again. |

`wake()` takes no arguments and is called synchronously (including from inside an ending run), so it must schedule a run for the active conversation rather than starting one inline; `can_wake()` reports whether the host may schedule one now, and the watcher only calls `wake()` when it returns `True` for that conversation. A notice queued while a run is active is delivered into that run; one queued while the host is idle wakes it, and the woken run receives the notice as `'asap'`. The run's `conversation_id` must match what the watcher's `conversation_id` callable returns, or jobs are not watched.

```python {test="skip - illustrative host loop: this page is not run by tests/test_examples.py, and the scripted model cannot start a background job that finishes"}
from contextlib import suppress

import anyio

from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace

from pydantic_ai_harness.shell import Shell, ShellJobWatcher

conversation_id = 'task-1'
wake_ups, woken = anyio.create_memory_object_stream[None](1)


def wake() -> None:
    with suppress(anyio.WouldBlock):  # one pending wake-up is enough
        wake_ups.send_nowait(None)


watcher = ShellJobWatcher(
    conversation_id=lambda: conversation_id,
    can_wake=lambda: True,
    wake=wake,
)
agent = Agent(
    '{{ openai:medium }}',
    capabilities=[LocalWorkspace('.'), Shell(), watcher.reports()],
)


async def main() -> None:
    async with watcher.opened():
        result = await agent.run('Start the tests in the background.', conversation_id=conversation_id)
        # A job that finishes during a run is reported in that run; one that finishes while idle wakes us.
        async for _ in woken:
            # No new prompt: the job notice queued for the woken run is its input.
            result = await agent.run(conversation_id=conversation_id, message_history=result.all_messages())


anyio.run(main)
```


## Persistent commands

Name `shell` in `tools` to register the persistent tool instead of the four
tools above:

```python
from pydantic_ai_harness import Shell

Shell(tools=['shell'])
```

`shell(command, mode='foreground', timeout=None)` starts the command under a
small supervisor that writes its combined output to a log and its exit status to
a JSON file (`{"pid": ..., "exit_code": ...}`, `exit_code` null while it runs).
The tool returns the PID and both paths, so the model reads progress with its
file tools and stops the command with the `kill` command the result names.

- **Foreground** waits up to `timeout` seconds (default `default_timeout`, at
  most 270) for the command to exit, then returns the tail of the log followed
  by the handles, even if the command is still running. Its exit code comes
  from the launcher's wait on the process, as `run_command`'s does, so a write
  to the status file does not change it. A command still running when the wait
  ends reports `exit_code` null, even if it exits a moment later. So does a call that a durable retry attached to a
  job launched by an earlier attempt, since no launcher in that call waited on the command.
- **Background** returns the handles at once.

The exit code of a background command, and the one `check_command` and
`stop_command` report, is read from the status file, a file in the workspace
that the command itself can write. Do not treat it as a verification result:
run a check whose outcome must be trusted with `run_command` or a foreground
`shell` call. `RequireVerification` does not count a background `shell` call,
`start_command`, `check_command` or `stop_command` as a passing check.

A job that can ptrace the harness's own processes, or on Windows end them with
an exit code of its choosing, is outside this protection. On POSIX a signal can
only make the call fail, report no exit code, or report a non-zero one.

The handles come last so that `max_output_chars`, which keeps the tail of an
over-long result, can't drop them. The 270-second cap keeps a tool call shorter
than typical provider request timeouts, so a long build or test run doesn't
stall the conversation: the model gets the handles back, does other work, and
polls the status file.

The command outlives the agent run and the event loop, so a server the model
starts keeps serving for as long as the workspace does. `Shell` does not wake the agent
when the command finishes on its own; the model polls, uses `run_command` with
`BackgroundTools`, or relies on a host using `ShellJobWatcher.reports()` (above). Cancelling a foreground call kills the command. Logs
that were handed back are never deleted: clean them up yourself, and keep
verbose commands' output bounded.

`allowed_commands`, `denied_commands`, `denied_operators`, `allow_interactive`,
`env`, `denied_env_patterns`, and `secret_env` apply to `shell` exactly as to
`run_command`. `persist_cwd` does not: every `shell` command starts in the
workspace's working directory, whatever `run_command` has tracked. Commands and logs live in the workspace; the
workspace calls that start and poll them are not replay-safe.

Each `shell` call emits progress events in the `shell` namespace, so a UI can
show output as it arrives without parsing the tool result. Under DBOS, a foreground call emits its output once the
command ends or the wait does (see [Telemetry](#telemetry)):

| Event | Dispatch | Payload |
|---|---|---|
| `CommandStartedEvent` | stream | `command`, `pid` |
| `CommandOutputEvent` | stream | `text`: a chunk of the combined log, decoded incrementally |
| `CommandProgressEvent` | stream | `log_bytes`: the log's size. Once the output events' budget is spent, the log is checked at most every 5 seconds, and an event is sent when it grew or `max_log_bytes` cleared it since the last report |
| `CommandFinishedEvent` | stream | `pid`, `output_path`, `status_path`, `exit_code`, `truncated`, `line_count` |
| `CommandBackgroundedEvent` | stream | `job_id`, `command`, `pid`, `launch_tool`, `output_path`, `status_path` (plus in-process `job` handle) |
| `CommandCollectedEvent` | stream | `job_id` |

Output events are emitted only while a foreground call waits, and cover the
start of the log; after that, progress events say the log is still growing; a background call emits only the started and finished events.
`CommandFinishedEvent` means the tool stopped waiting, not that the command
exited: `exit_code` is `None` until the command has exited, `truncated` says the
log held more than the events showed, and `line_count` is `None` for very large
or cleared logs. A cancelled call may emit no finished event. Events carry
command text and output, so treat them as untrusted when rendering. They add no
telemetry spans; core already traces the tool call. `total_lines` is the
deprecated name of `line_count`; it still reads, with a warning, and a payload
saved under it still loads.

`ShellToolset.shell` returns a [`ToolReturn[str]`][pydantic_ai.messages.ToolReturn] whose `metadata` is
`{'exit_code': ...}`: the command's exit code, as `CommandFinishedEvent` reports it, or `None` while it is still running or when the call attached to a job it did not launch. It is kept on the saved [`ToolReturnPart.metadata`][pydantic_ai.messages.BaseToolReturnPart.metadata] and not
sent to the model, so a UI can show a reloaded command's outcome without parsing its text. Hooks (`after_tool_execute`,
`wrap_tool_execute`) and result guards see the `ToolReturn[str]`; read the text from `.return_value`. For text result
guards, wrap a text detector with [`for_tool_result_text`](guardrails.md#tool-calls) so `metadata` survives redaction.

A result `max_output_chars` cut without leaving room for the `[... output truncated` marker is a bare tail that reads as
the command's own output, so it comes back as a `ToolReturn` with `truncated: True` added to its `metadata` (alone, for the
tools that return text). It is not the `truncated` of `CommandFinishedEvent`.

## Working directory

By default each command runs in the workspace's working directory and `cd` has
no lasting effect. Set
`persist_cwd=True` to make `cd` sticky across calls: each command is wrapped so
that after it runs, its final working directory is recorded to a private file
inside the workspace, and that directory is carried into subsequent calls. The path is only
updated when the command finishes with status `0`, checked before any `EXIT` trap it set runs, and
not for a path that contains a newline. The update happens in the workspace as the command finishes,
in the same workspace call, so if the call fails after that (a dropped connection, a cancelled run),
the directory may already have moved, like any file the command wrote. If the recorded directory disappears, the next command reports a retry and resets to the workspace working directory. The record is written out-of-band (not
to stdout) so command output can't change the tracked directory, and the paths it writes can't be reassigned. A command
can still write the record itself, which only changes its own run's directory, as `cd` would.

The instructions name the working directory through [`AnnounceWorkingDirectory`](announce-working-directory.md), which states it once however
many capabilities bring it, and starts a sandbox that isn't running to ask for it. With `defer_loading=True`, the
working directory is named in the capability's own instructions when the model loads it instead, so the sandbox starts
at the load rather than at the start of the run (unless an always-on `AnnounceWorkingDirectory` states it already).
Under durable execution, the workspace is started at the start of the run anyway.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai_harness import Shell

agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[LocalWorkspace('.'), Shell(persist_cwd=True, allowed_commands=['cd', 'ls', 'pwd'])],
)
```

Each run gets a fresh toolset instance, so the tracked directory is isolated
between concurrent runs and always starts back at the workspace's working
directory.

The model sees a capped preview of command output. For large output, redirect it to a file in the workspace, then use `grep` or `tail` to inspect bounded portions rather than printing the whole file.

## Windows workspaces

On a Windows workspace (`WindowsWorkspace`), `shell` and the background-command
tools run PowerShell, and the `shell` tool's description tells the model so.
Stopping a job runs the `stop.ps1` script its `shell` result names, which ends
the process tree with `taskkill` and records the exit code. `max_log_bytes`
applies there too. `run_command` is not offered, since it wraps commands in
`sh`, so `persist_cwd` has no effect, and `max_file_bytes` needs a POSIX
workspace.

## Configuration

Every field of `Shell` with its default:

```python {names="defined"}
from pydantic_ai_harness import RUN_SCOPED_TOOL_NAMES, Shell

Shell(
    allowed_commands=[],           # allowlist (mutually exclusive with denied)
    denied_commands=[...],         # denylist (defaults to destructive commands)
    denied_operators=[],           # blocked shell operators
    default_timeout=30.0,          # seconds, per run_command
    max_output_chars=50_000,       # output cap returned to the model
    max_file_bytes=None,           # per-file size limit for commands (None = no limit)
    max_log_bytes=100_000_000,     # background and `shell` log size limit (None = no limit)
    persist_cwd=False,             # make cd sticky across calls
    allow_interactive=False,       # allow TTY-style commands
    env=None,                      # variables added to the workspace's environment
    denied_env_patterns=[],        # glob patterns dropped from env
    secret_env=None,               # secrets added to env and masked in tool results
    tools=RUN_SCOPED_TOOL_NAMES,   # which tools to register ('shell' for persistent commands)
)
```

With `tools=['shell']`, `default_timeout` is also the foreground wait and must be
greater than zero and at most 270 seconds; that is checked at construction.

## Agent spec (YAML/JSON)

`Shell` works with Pydantic AI's
[agent spec](../agent-spec.md), so you can declare it in a
config file instead of Python:

```yaml
# agent.yaml
model: {{ anthropic:large }}
capabilities:
  - Shell:
      allowed_commands: ['ls', 'cat', 'rg', 'pytest']
```

```python
from pydantic_ai import Agent
from pydantic_ai_harness import Shell

agent = Agent.from_file('agent.yaml', custom_capability_types=[Shell])
```

Pass `custom_capability_types` so the spec loader knows how to instantiate
`Shell`, and attach a workspace to the run (`workspace=` on the run method, or a
workspace capability in Python).

## Durable execution

`Shell` works under Temporal, DBOS, and Prefect, including background jobs and `persist_cwd`, and runs its `shell` tool under [Azure Durable Task](azure-durable-task.md) and [Render Workflows](render-workflows.md); the [workspace guide](../workspace.md#durable-execution) shows what works on each engine. A sticky `cd` is kept in the workspace under `.pydantic-ai-harness/shell/run-state/`, so a new worker continues in the same directory. A retried `start_command` or `shell` call reattaches to its job instead of starting a second process. If a launch failed partway and recorded no handle, the retry waits briefly for one and then fails the call with an error rather than asking the model to call the tool again (Temporal retries the activity under its retry policy); once the process has stopped, remove its files under `.pydantic-ai-harness/shell/`. On Temporal a command runs within its activity's timeout, 300 seconds for `run_command` and `shell`; see [command timeouts](temporal.md#harness-command-timeouts) to raise it. A foreground `shell` call returns the command's handles before that timeout, and when Temporal gives up on an attempt that timed out or whose worker shut down and its retry policy has an attempt left, the command keeps running and the retry reattaches to it. Cancelling the run stops the command, unless its workflow closes only after the attempt's start-to-close timeout has passed: Temporal reports that as it does a timed-out attempt, so the command is left running with no retry to reattach to it.

## Telemetry

`Shell` emits no spans of its own. Each of its tool calls (`shell`, `run_command`, `start_command`, `check_command`, `stop_command`) is recorded in core's tool spans, and a command's duration, output limits, and failures are in its result. A command the policy denies reaches the model as a retry. A background command outlives the call that started it, and its progress after the call ends is not traced. `ShellJobReports` emits none either: the notices it enqueues and the automated turns they start are in core's run spans, so an operator sees why a run was extended or a turn started.

Each `shell` call emits `CommandStartedEvent`, `CommandOutputEvent`, `CommandProgressEvent`, and `CommandFinishedEvent` in the `shell` namespace, so a UI can show output as it arrives (see [Persistent commands](#persistent-commands)). Under DBOS, which runs the `shell` tool in the workflow and records each workspace call as a step, a foreground call emits the output once the command ends or the wait does, so recovery replays the same steps; a `CommandProgressEvent` there says the log grew, not that the command is still running. The events carry command text and command output.

## Further reading

- [Pydantic AI capabilities](../capabilities/overview.md)
- [Toolsets](../toolsets.md)

## API reference

::: pydantic_ai_harness.Shell

---
title: Require Verification
description: "Send a Pydantic AI coding agent back to run its tests, lint, type checks, or build when it tries to finish after editing code without a passing check."
---

# Require Verification

Send a coding agent back to verify its work when it tries to finish after editing code without a passing check since its last edit. Use it on agents that edit code, where a claim of finished, verified work should rest on a check that ran after the final edit.

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

## Usage

```bash
pip/uv-add pydantic-ai-harness
```

```python
from pydantic_ai import Agent
from pydantic_ai_harness import FileSystem, RequireVerification, Shell

agent = Agent('{{ anthropic:large }}', capabilities=[FileSystem(), Shell(), RequireVerification()])
```

`RequireVerification` records what the agent's tool calls do during a run:

- An **edit** is a successful [`FileSystem`](filesystem.md) `write_file`, `edit_file`, `delete_file`, `move_file`, or `copy_file` call, or an ACP editor `write_file` call, recognized by its tool kind whatever it is named, or a shell command matching `edit_commands`, such as `ruff format .` (but not `ruff format --check .`), `sed -i`, `git checkout`, `mv`, `rm`, an `sh -c`, `python -c`, or `node -e` script, or a `>` redirect. Edits that these tools make to files matching `exempt_paths` don't count; a move counts unless both its paths match. Shell edit commands always count, since the file they touch isn't known.
- A **check** is a shell command matching `verification_commands`, such as `pytest`, `uv run --no-sync pyright`, `.venv/bin/pytest`, `ruff format --check .`, `pnpm -r test`, or `cargo build`. The [`Shell`](shell.md) tool's result tells whether it passed.

Each edit makes every earlier check result stale. When the run would end after an edit, it is sent back unless at least one check has run since then and the latest run of each passed: an instruction carrying `instructions` is added to the conversation and the model answers again, with its tools available. After `max_attempts` of these redirects in one run, the run ends anyway and reports it with a `CompletionUnverifiedEvent`.

```mermaid
flowchart TB
    accTitle: Require Verification: send an unverified run back
    accDescr: The agent edits code and tries to finish. RequireVerification checks that a check has run since the last edit and the latest run of each passed. If so, the run ends. If not, an instruction sends the agent back to run its checks before it tries to finish again. Once max_attempts redirects are used, or the agent answers a redirect without calling a tool, the run ends unverified and emits a CompletionUnverifiedEvent.
    edit["agent edits code"]
    finish["agent tries to finish"]
    rv{"RequireVerification()<br/>checks since last edit,<br/>all passing?"}:::capability
    done["run ends"]
    redirect["instruction:<br/>run your checks"]:::capability
    check["agent runs checks"]
    unverified["run ends unverified<br/>CompletionUnverifiedEvent"]:::blocked
    edit --> finish --> rv
    rv -->|"yes"| done
    rv -->|"no, attempts left"| redirect --> check --> finish
    rv -.-x|"no, max_attempts used"| unverified
    redirect -.-x|"answered with<br/>no tool call"| unverified
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

| Field | Default | Meaning |
|---|---|---|
| `max_attempts` | `2` | How many times per run the agent is sent back to verify |
| `instructions` | `DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS` | What the agent is told each time it is sent back, including how to run a check so it counts |
| `verification_commands` | `DEFAULT_VERIFICATION_COMMANDS` | Regular expressions for the commands that count as checks |
| `edit_commands` | `DEFAULT_EDIT_COMMANDS` | Regular expressions for the commands that count as edits |
| `exempt_paths` | `('*.md', '*.mdx', '*.rst')` | Glob patterns for the files whose edits need no check |

```python
from pydantic_ai_harness import RequireVerification

RequireVerification(
    max_attempts=1,
    instructions='Run `just ci` and report its result before you finish.',
    verification_commands=[r'just\s+ci\b'],
)
```

## Recognizing commands

- A command is read from the argument a tool's metadata names with `code_arg_name`, on tools whose metadata sets `code_arg_language='shell'`, as `Shell`'s `run_command` and `shell` tools do. A tool whose metadata sets `starts_background_command=True` only starts its command, so its call never counts as a check and clears the earlier result of the same command, as `Shell`'s `start_command` does. It is not the `background` key `BackgroundTools` reads.
- A command counts as a check when one of the `&&`-joined steps of its last statement starts with a `verification_commands` match, after any leading `NAME=value` assignments. `cd pkg; pytest`, `make build && pytest` and `CI=1 pytest` count, and `pytest; echo done` does not.
- A probe such as `pytest --version`, or `pytest -V` or `-VV`, with options or test paths around it, is not a check; `mvn -V verify` is, since `-V` there also builds. Neither is a command whose exit status can hide a failed check, such as one with a pipe, `||`, a background `&`, or `--exit-zero` (`2>&1` is fine).
- A command counts as an edit when an `edit_commands` pattern matches anywhere in it outside quoted strings. The default `>` pattern skips `->`, `>&`, and redirections to `/dev/null`. An edit command is not also a check, so `ruff check --fix` makes earlier checks stale and leaves the run with none.
- A check passed when `run_command` reports no `[exit code: N]`, timeout, or file-size limit notice, or when the `shell` tool reports an `exit_code` of `0`. ACP's `run_command` results are read too. A custom shell tool must end a failed command's result with `[exit code: N]`, `[exited with code N]` or `[terminated by signal S]`, or its failures count as passes.
- A command run in the background (`start_command` or the `shell` tool's background mode), or still running when its tool returns, never counts as a check and clears the earlier result of the same command. Run checks in the foreground. A result whose start `max_output_chars` cut, keeping too little to hold a failure trailer (under 200 characters), is no evidence of a pass either way, and neither is a cap too small to leave the `[... output truncated` marker, which leaves a bare tail: set `max_output_chars` high enough to keep both.
- Results are kept per command text, not per working directory. With `Shell(persist_cwd=True)`, a later run of the same command in another directory replaces the earlier result. Use a command that names its directory, such as `cd pkg && pytest`, when the directory matters.
- Results are read before [Tool Output Limits](tool-output-limits.md) truncates, spills, or summarizes them, wherever it is listed.
- Calls from one model response run in parallel. A check that started before an edit in another call finished records no result, as it may have checked the code from before the edit.
- Commands outside `edit_commands` are not edits. Extend it with the commands your agent uses to change files, such as a code generator.

## Ending unverified

- The first time the run would end unverified after every redirect is used, it emits a [`CompletionUnverifiedEvent`](#api-reference) with the number of `attempts` and the `failed_commands`, the checks whose latest run since the last edit failed. Listen for it with [`Hooks`](../hooks.md) to fail a CI job or flag the result:

```python
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Hooks
from pydantic_ai_harness import FileSystem, RequireVerification, Shell
from pydantic_ai_harness.require_verification import CompletionUnverifiedEvent

unverified: list[CompletionUnverifiedEvent] = []
hooks = Hooks[None]()


@hooks.on.event(CompletionUnverifiedEvent)
async def record(ctx: RunContext[None], event: CompletionUnverifiedEvent) -> None:
    unverified.append(event)


agent = Agent('{{ anthropic:large }}', capabilities=[FileSystem(), Shell(), RequireVerification(), hooks])
```

- The event is dispatched immediately, so listeners get it before the run returns. It is emitted at most once per run, even when another capability, such as `RefineOutput`, continues the run after it. It is not recorded in the message history.
- With `max_attempts=0` the agent is never sent back, and an unverified run only emits the event.

## Redirects

- A redirect costs at least one more model request, more when the model runs checks during it, and counts toward [`UsageLimits`][pydantic_ai.usage.UsageLimits] like any other request.
- The instruction is a `VerificationRequiredPart`, an [`InstructionCapabilityPart`][pydantic_ai.messages.InstructionCapabilityPart] kind (a [capability part](../capabilities/custom.md#capability-parts) in the application's voice) whose `attempt` field holds the redirect number and never reaches the model. It keeps the default conversation scope, so it stays in the message history. Find redirects by `isinstance(part, VerificationRequiredPart)` (from `pydantic_ai_harness.require_verification`), not by their text.
- Edits, check results, and attempts are kept per run, so each run starts with none and compaction does not reset them.
- A run resumed after a pause for [deferred tools](../deferred-tools.md), such as an approval, still knows about the successful `FileSystem` edits made earlier in the same turn (not denied or failed ones): they are read from the message history. So are shell edit commands, for tools offered in the resumed run. Check results from before the pause are not, so the resumed run is sent back if it edited code earlier in the turn and has not run a check since resuming.
- A model that answers a redirect without calling a tool, such as by explaining a blocker, is not sent back again: the run ends and emits the `CompletionUnverifiedEvent`.

Three kinds of run end without a redirect or an event:

- A run that pauses for [deferred tools](../deferred-tools.md) and returns [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests], or ends while the provider is still processing a model request and returns [`PendingModelResponse`](../batch.md#ending-a-run-while-it-waits).
- A run whose output did not come from a model request, recognized by a response with no `model_name`.
- [`Agent.run_stream()`][pydantic_ai.agent.Agent.run_stream], which ends at the first output it streams. Use [`Agent.run()`][pydantic_ai.agent.Agent.run] with an `event_stream_handler`, or [`Agent.iter()`][pydantic_ai.agent.Agent.iter].

## Durable execution

Under [durable execution](../durable_execution/overview.md), the tool hooks that record edits and checks and the hook that redirects the run (`after_node_run`) run in workflow code. When Temporal, DBOS, or Prefect replays a run, they run again in the same order over the journaled tool results and model responses, and send the run back the same way.

## Telemetry

Each redirect records a zero-duration `verification required` span with `require_verification.attempt`. A run that ends unverified records a `completion unverified` span with `require_verification.attempts`. Neither carries command text.

## Composition

- Any edit makes every earlier check stale, including checks of code the edit cannot affect. Telling them apart would need each check's full dependency closure (fixtures, configuration, imports), and a wrong guess would let unverified work through, so the capability prefers an extra check.
- Edits made through other tools, such as a custom file tool, are not recorded.
- [Refine Output](refine-output.md) asks the agent to review its answer. `RequireVerification` asks it to run checks, and only after it edited code. With both on one agent, each sends the run back for its own reason.
- [Wrap Up at Limits](wrap-up-at-limits.md) makes the final request answer without tools; `RequireVerification` does not send that response back, ending the run with it and emitting `CompletionUnverifiedEvent`.
- [Permissions](permissions.md) may ask a person before a check runs. A denied check is not a check result.
- With `defer_loading=True` on its own, `RequireVerification` does nothing until the model loads it, and it warns about that. Keep it always on, or defer it inside the `CombinedCapability` of the tools it guards.

See the [source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/require_verification/).

## API reference

::: pydantic_ai_harness.RequireVerification

::: pydantic_ai_harness.require_verification.CompletionUnverifiedEvent

::: pydantic_ai_harness.require_verification.VerificationRequiredPart

::: pydantic_ai_harness.require_verification.DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS

::: pydantic_ai_harness.require_verification.DEFAULT_VERIFICATION_COMMANDS

::: pydantic_ai_harness.require_verification.DEFAULT_EDIT_COMMANDS

# Plan Mode

Explore and plan with read-only tools and bundled `Planning` until a person approves the plan, then continue implementing in the same run under normal permissions.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/plan_mode/)

## Overview

`PlanMode` is a combined capability pairing a planning tool filter (`PlanModeGuard`) with [`Planning`](https://pydantic.dev/docs/ai/harness/planning/). While active:

- **Denies while active**: checks and denies `FileSystem` writes (`write_file`, `edit_file`, `create_directory` by tool kind) and the ACP editor's `write_file`, shell commands (tools with `code_arg_language='shell'` and `code_arg_name`), `IPythonCodeMode` cells, `DynamicWorkflow` workflows, `CapabilityCreation`'s `author_capability` and `disable_authored_capability`, `LocalStack`'s `aws_cli` commands, and `SubAgents` delegations (plus `message_task` and `answer_task` calls) targeting delegates not marked `read_only=True`. Custom tools, MCP tools, and custom `CodeMode` `os_access` or `external_modules` handlers are not classified automatically (see below).
- **Code Mode mounts**: downgrades `CodeMode` `'read-write'` mounts to `'read-only'` on every feed while active (`'overlay'` mounts stay writable for ephemeral scratch), and keeps `exit_plan_mode` native outside `run_code`.
- **Planning**: bundles `Planning()` by default, which a configured `Planning` elsewhere on the agent or run replaces, so `Agent(capabilities=[Planning(store=...)])` with a run-level `PlanMode()` keeps that store. Or pass a configured `Planning(...)`, or `planning=False`.
- **Cache-safe instructions**: states `DEFAULT_PLAN_MODE_INSTRUCTIONS` via an append-only dynamic `InstructionPart` (`on_change='append'`) and withdraws them cleanly when plan mode exits, leaving the earlier prompt-cache prefix intact.
- **In-run approval**: registers `exit_plan_mode(summary='')` (`sequential=True`), which raises `ApprovalRequired`. Approving it leaves plan mode, so the same run continues immediately under normal permissions. For static `PlanMode()`, approval holds for the rest of the conversation and is recorded in history metadata for follow-up turns and durable replay (see [Dynamic toggling and `Permissions`](#dynamic-toggling-and-permissions) for dynamic `active=` callbacks). Declining stays in plan mode and forwards optional feedback so the model can revise.

> [!WARNING]
> **Best effort, not a security boundary.** `PlanMode` denies the tool kinds and commands listed above while it's active, by what each call declares. It keeps an agent that's planning from changing things by accident, but it doesn't stop one that works around it, for example through a tool it doesn't classify. For work you don't trust, run the agent in a [sandboxed workspace](https://pydantic.dev/docs/ai/core-concepts/workspace/#your-machine-or-a-sandbox).

## Quick start

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import HandleDeferredToolCalls, LocalWorkspace
from pydantic_ai_harness import FileSystem, PlanMode, Shell
from pydantic_ai_harness.plan_mode import (
    PlanApprovalDecision,
    PlanApprovalRequest,
    plan_approval_ask,
)


async def approve(request: PlanApprovalRequest) -> PlanApprovalDecision:
    answer = input(f'Approve plan?\n{request.summary}\n[y/N] ')
    return PlanApprovalDecision(approved=answer.lower() == 'y')


agent = Agent(
    'anthropic:claude-sonnet-4-6',
    capabilities=[
        LocalWorkspace('.'),
        FileSystem(),
        Shell(),
        PlanMode(),
        HandleDeferredToolCalls(plan_approval_ask(approve)),
    ],
)
```

Without a `HandleDeferredToolCalls` handler, the run pauses and returns the `exit_plan_mode` call as a `DeferredToolRequests` output, which requires `DeferredToolRequests` in `output_type` (extractable with `plan_approval_requests(requests)`; see [deferred tools](https://pydantic.dev/docs/ai/deferred-tools/)). In durable engines without external event support (such as DBOS or Prefect; see [Engines](https://pydantic.dev/docs/ai/capabilities/handle-deferred-tool-calls/#engines)), use the two-parameter handler `HandleDeferredToolCalls(lambda ctx, requests: ask_plan_approval(requests, approve))`.

## Dynamic toggling and `Permissions`

Pass a callable to `active` and an optional `on_approve` callback to drive plan mode from session state (as Pax does with `/plan` and `Shift+Tab`), allowing a conversation to re-enter plan mode on later turns:

```python
from pydantic_ai import RunContext
from pydantic_ai_harness import PlanMode

state = {'planning': True}


def leave_plan_mode(ctx: RunContext[None]) -> None:
    del ctx
    state['planning'] = False


plan_mode = PlanMode(
    active=lambda ctx: state['planning'],
    on_approve=leave_plan_mode,
)
```

`PlanMode` orders itself outside [`Permissions`](https://pydantic.dev/docs/ai/harness/permissions/) so active plan-mode denials happen before permission prompts, and normal permissions take over automatically once approved.

How approval persists depends on `active` and `on_approve`:

- **Static `PlanMode()` (`active=True`)**: approval holds for the rest of the run (even across mid-run compaction), is remembered in-process per `conversation_id` for the capability instance's lifetime (long-lived multi-conversation servers should prefer dynamic `active=` + `on_approve` backed by session state), and is recorded under `ModelRequest.metadata['__pydantic_ai__']['plan_mode_approved']` for trusted server-side follow-up runs and durable replay (`sanitize_messages` strips that namespace from untrusted client-supplied history).
- **Dynamic `active=` with a flag-clearing `on_approve`**: your state owns approval (including across durable replay), and `PlanMode` writes no marker so the same run can re-enter plan mode later.
- **Dynamic `active=` without `on_approve` (or with an observer-only callback that leaves `active` truthy)**: `PlanMode` falls back to run-scoped approval with a `run_id`-scoped `plan_mode_approved` marker for the rest of that run.

When combining static `PlanMode()` with compaction that drops or replaces the `ModelRequest` carrying `plan_mode_approved` across separate runs without `conversation_id` (or in durable workflows), use the dynamic `active=` + `on_approve` form above so dropping or replacing that request does not re-arm plan mode.

`PlanMode` guards `FileSystem` writes, the ACP editor's `write_file`, shell-declared commands, `CodeMode` `'read-write'` mounts, `IPythonCodeMode`, `DynamicWorkflow`, `CapabilityCreation` authoring, `LocalStack`'s `aws_cli`, and non-read-only `SubAgents` delegations. Custom tools, MCP tools, and custom `CodeMode` `os_access` or `external_modules` handlers with their own side effects are not classified automatically; gate them with `requires_approval=True`, `Permissions` rules, a `ToolGuardrail`, or a read-only workspace when hard isolation is required.

## Telemetry

`PlanMode` opens no spans of its own. When it denies a call or approves leaving plan mode, it records attributes on core's `execute_tool` span for that call. A run that is not instrumented records nothing:

| Attribute | Values |
|---|---|
| `pydantic_ai.plan_mode.decision` | `'deny'` or `'approve'` |
| `pydantic_ai.plan_mode.action` | `'write'`, `'command'`, `'delegate'`, or `'exit'` |

## Agent spec (YAML/JSON)

`PlanMode` works with Pydantic AI's [agent spec](https://pydantic.dev/docs/ai/agent-spec/):

```yaml
# agent.yaml
model: anthropic:claude-sonnet-4-6
capabilities:
  - PlanMode: {}
```

```python
from pydantic_ai import Agent
from pydantic_ai_harness import PlanMode

agent = Agent.from_file('agent.yaml', custom_capability_types=[PlanMode])
```

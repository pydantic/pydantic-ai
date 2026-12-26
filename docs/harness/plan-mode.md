---
title: Plan Mode
description: Explore and plan with read-only tools and bundled Planning until a person approves the plan, then continue implementing in the same run.
---

# Plan Mode

Explore and plan with read-only tools and bundled [`Planning`](planning.md) until a person approves the plan, then continue implementing in the same run under normal permissions.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/plan_mode/)

## Overview

`PlanMode` is a combined capability pairing a planning tool filter (`PlanModeGuard`) with [`Planning`](planning.md). While active:

- **Denies while active**: checks and denies [`FileSystem`](filesystem.md) writes (`write_file`, `edit_file`, `create_directory` by tool kind) and the ACP editor's `write_file`, [`Shell`](shell.md) commands (tools declaring `code_arg_language='shell'` and `code_arg_name`), [`IPythonCodeMode`](ipython-code-mode.md) cells, [`DynamicWorkflow`](dynamic-workflow.md) workflows, [`CapabilityCreation`](capability-creation.md)'s `author_capability` and `disable_authored_capability`, [`LocalStack`](localstack.md)'s `aws_cli` commands, and [`SubAgents`](subagents.md) delegations (plus `message_task` and `answer_task` calls) targeting delegates not marked `read_only=True`. Custom tools, MCP tools, and custom `CodeMode` `os_access` or `external_modules` handlers are not classified automatically (see below).
- **Code Mode mounts**: downgrades [`CodeMode`](code-mode.md) `'read-write'` mounts to `'read-only'` on every feed while active (`'overlay'` mounts stay writable for ephemeral scratch), and keeps `exit_plan_mode` native outside `run_code`.
- **Planning**: bundles `Planning()` by default, which a configured `Planning` elsewhere on the agent or run replaces, so `Agent(capabilities=[Planning(store=...)])` with a run-level `PlanMode()` keeps that store. Or pass a configured `Planning(...)`, or `planning=False`.
- **Cache-safe instructions**: states `DEFAULT_PLAN_MODE_INSTRUCTIONS` via an append-only dynamic `InstructionPart` (`on_change='append'`) and withdraws them cleanly when plan mode exits, leaving the earlier prompt-cache prefix intact.
- **In-run approval**: registers `exit_plan_mode(summary='')` (`sequential=True`), which raises [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired]. Approving it leaves plan mode, so the same run continues immediately under normal permissions. For static `PlanMode()`, approval holds for the rest of the conversation and is recorded in history metadata for follow-up turns and durable replay (see [Dynamic toggling and `Permissions`](#dynamic-toggling-and-permissions) for dynamic `active=` callbacks). Declining stays in plan mode and forwards optional feedback so the model can revise.

!!! warning "Best effort, not a security boundary"
    `PlanMode` denies the tool kinds and commands listed above while it's active, by what each call declares. It keeps an agent that's planning from changing things by accident, but it doesn't stop one that works around it, for example through a tool it doesn't classify. For work you don't trust, run the agent in a [sandboxed workspace](../workspace.md#your-machine-or-a-sandbox).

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
    '{{ anthropic:medium }}',
    capabilities=[
        LocalWorkspace('.'),
        FileSystem(),
        Shell(),
        PlanMode(),
        HandleDeferredToolCalls(plan_approval_ask(approve)),
    ],
)
```

Without a [`HandleDeferredToolCalls`](../capabilities/handle-deferred-tool-calls.md) handler, the run pauses and returns the `exit_plan_mode` call as a [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output, which requires `DeferredToolRequests` in `output_type` (extractable with `plan_approval_requests(requests)`; see [deferred tools](../deferred-tools.md)). In durable engines without external event support (such as DBOS or Prefect; see [Engines](../capabilities/handle-deferred-tool-calls.md#engines)), use the two-parameter handler `HandleDeferredToolCalls(lambda ctx, requests: ask_plan_approval(requests, approve))`.

## Dynamic toggling and `Permissions`

Pass a callable to `active` and an optional `on_approve` callback to drive plan mode from session state (as [Pax](pax.md) does with `/plan` and `Shift+Tab`), allowing a conversation to re-enter plan mode on later turns:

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

`PlanMode` orders itself outside [`Permissions`](permissions.md) so active plan-mode denials happen before permission prompts, and normal permissions take over automatically once approved.

How approval persists depends on `active` and `on_approve`:

- **Static `PlanMode()` (`active=True`)**: approval holds for the rest of the run (even across mid-run compaction), is remembered in-process per `conversation_id` for the capability instance's lifetime (long-lived multi-conversation servers should prefer dynamic `active=` + `on_approve` backed by session state), and is recorded under `ModelRequest.metadata['__pydantic_ai__']['plan_mode_approved']` for trusted server-side follow-up runs and durable replay (`sanitize_messages` strips that namespace from untrusted client-supplied history).
- **Dynamic `active=` with a flag-clearing `on_approve`**: your state owns approval (including across durable replay), and `PlanMode` writes no marker so the same run can re-enter plan mode later.
- **Dynamic `active=` without `on_approve` (or with an observer-only callback that leaves `active` truthy)**: `PlanMode` falls back to run-scoped approval with a `run_id`-scoped `plan_mode_approved` marker for the rest of that run.

When combining static `PlanMode()` with [compaction](compaction.md) that drops or replaces the `ModelRequest` carrying `plan_mode_approved` across separate runs without `conversation_id` (or in durable workflows), use the dynamic `active=` + `on_approve` form above so dropping or replacing that request does not re-arm plan mode.

`PlanMode` guards `FileSystem` writes, the ACP editor's `write_file`, shell-declared commands, `CodeMode` `'read-write'` mounts, `IPythonCodeMode`, `DynamicWorkflow`, `CapabilityCreation` authoring, `LocalStack`'s `aws_cli`, and non-read-only `SubAgents` delegations. Custom tools, MCP tools, and custom `CodeMode` `os_access` or `external_modules` handlers with their own side effects are not classified automatically; gate them with `requires_approval=True`, [`Permissions`](permissions.md) rules, a [`ToolGuardrail`](guardrails.md), or a read-only workspace when hard isolation is required.

## Telemetry

`PlanMode` opens no spans of its own. When it denies a call or approves leaving plan mode, it records attributes on core's `execute_tool` span for that call. A run that is not instrumented records nothing:

| Attribute | Values |
|---|---|
| `pydantic_ai.plan_mode.decision` | `'deny'` or `'approve'` |
| `pydantic_ai.plan_mode.action` | `'write'`, `'command'`, `'delegate'`, or `'exit'` |

## Agent spec (YAML/JSON)

`PlanMode` works with Pydantic AI's [agent spec](../agent-spec.md):

```yaml
# agent.yaml
model: {{ anthropic:medium }}
capabilities:
  - PlanMode: {}
```

```python {test="skip - loads agent.yaml from disk"}
from pydantic_ai import Agent
from pydantic_ai_harness import PlanMode

agent = Agent.from_file('agent.yaml', custom_capability_types=[PlanMode])
```

## API reference

::: pydantic_ai_harness.PlanMode

::: pydantic_ai_harness.plan_mode.PlanModeGuard

::: pydantic_ai_harness.plan_mode.PlanApprovalRequest

::: pydantic_ai_harness.plan_mode.PlanApprovalDecision

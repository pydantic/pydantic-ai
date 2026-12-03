# Plan Mode

Explore and plan with read-only tools and bundled `Planning` until a person approves the plan, then continue implementing in the same run under normal permissions.

> [!NOTE]
> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](https://pydantic.dev/docs/ai/harness/#version-policy).

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/plan_mode/)

## Overview

`PlanMode` is a combined capability pairing a read-only planning guard with [`Planning`](https://pydantic.dev/docs/ai/harness/planning/). While active:

- **Read-only enforcement**: denies `FileSystem` writes (`write_file`, `edit_file`, `create_directory` by tool kind), shell commands (tools with `code_arg_language='shell'` and `code_arg_name`), and `SubAgents` delegations (or `message_task` calls) targeting delegates not marked `read_only=True`.
- **Planning**: bundles `Planning()` by default (or accepts a configured `Planning(...)`, or `planning=False`).
- **Cache-safe instructions**: states `DEFAULT_PLAN_MODE_INSTRUCTIONS` via an append-only dynamic `InstructionPart` (`on_change='append'`) and withdraws them cleanly when plan mode exits, leaving the earlier prompt-cache prefix intact.
- **In-run approval**: registers `exit_plan_mode(summary='')` (`sequential=True`), which raises `ApprovalRequired`. Approving it turns plan mode off and lets the same run continue immediately under normal permissions; declining stays in plan mode and forwards optional feedback so the model can revise.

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
    answer = input(f'{request.reason}\n{request.summary}\nApprove? [y/N] ')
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

Without a `HandleDeferredToolCalls` handler, the run pauses and returns the `exit_plan_mode` call in `DeferredToolRequests` (extractable with `plan_approval_requests(requests)`). In durable engines without external event support (such as DBOS or Temporal), use the two-parameter handler `HandleDeferredToolCalls(lambda ctx, requests: ask_plan_approval(requests, approve))`.

## Dynamic toggling and `Permissions`

Pass a callable to `active` and an optional `on_approve` callback to drive plan mode from session state (as Pax does with `/plan` and `Shift+Tab`):

```python
state = {'planning': True}

plan_mode = PlanMode(
    active=lambda ctx: state['planning'],
    on_approve=lambda ctx: state.__setitem__('planning', False),
)
```

`PlanMode` orders itself outside [`Permissions`](https://pydantic.dev/docs/ai/harness/permissions/) so active plan-mode denials happen before permission prompts, and normal permissions take over automatically once approved.

`PlanMode` checks `FileSystem` writes, shell-declared commands, and `SubAgents` delegations. Custom tools with their own side effects are not inspected automatically; gate them with `requires_approval=True`, a `ToolGuardrail`, or a read-only workspace when hard isolation is required.

## Telemetry

On the open `execute_tool` span, `PlanMode` records:

| Attribute | Values |
|---|---|
| `plan_mode.active` | `True` when a guard decision fires |
| `plan_mode.decision` | `'deny'`, `'ask'`, or `'approve'` |
| `plan_mode.action` | `'write'`, `'command'`, `'delegate'`, or `'exit'` |

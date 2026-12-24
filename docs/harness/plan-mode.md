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
- **Cache-safe instructions**: states `DEFAULT_PLAN_MODE_INSTRUCTIONS` when plan mode is switched on and withdraws them when it is switched off, both appended to message history, leaving the earlier prompt-cache prefix intact.
- **In-run approval**: registers `exit_plan_mode(summary='')` (`sequential=True`), which raises [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired]. Approving it switches plan mode off, so the same run continues under normal permissions from its next model request. The approval is recorded in message history, so plan mode stays off for the rest of the conversation, compaction included. Declining stays in plan mode and forwards optional feedback so the model can revise.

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

## Switching plan mode on and off

Plan mode is on while `PlanModeGuard` is loaded. The guard is an [on-demand capability only your code loads](../capabilities/on-demand.md#host-only): the model can't switch plan mode on or off itself. `PlanMode` loads the guard as a run starts, so a new conversation starts in plan mode, and approving `exit_plan_mode` unloads it. Both are recorded in message history, so a conversation resumed from its history is in plan mode exactly when it was before, also after [compaction](compaction.md), and [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] drops them from untrusted client-supplied history. A conversation approved with an earlier version of `PlanMode`, which recorded a `plan_mode_approved` marker under `ModelRequest.metadata['__pydantic_ai__']` instead, stays approved.

To switch plan mode back on, or off, while you drive the run with `agent.iter()`, call [`AgentRun.load_capability()`][pydantic_ai.run.AgentRun.load_capability] or [`unload_capability()`][pydantic_ai.run.AgentRun.unload_capability] with the guard's `id`, `'plan_mode'` by default. A change made while the model is answering also applies to the tool calls it answers with:

```python
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness import PlanMode

agent = Agent('{{ anthropic:medium }}', capabilities=[PlanMode()])


async def plan_again(history: list[ModelMessage]) -> str:
    async with agent.iter('Rework the plan before changing anything else.', message_history=history) as agent_run:
        # The user switched plan mode back on.
        agent_run.load_capability('plan_mode')
        async for _ in agent_run:
            pass
    assert agent_run.result is not None
    return agent_run.result.output
```

`PlanMode(active=False)` starts a conversation with plan mode off, for your code to switch on. `PlanModeGuard` on its own, without `PlanMode`, is never loaded unless your code loads it, so it enforces nothing until then. Pass `PlanModeGuard(active=False)` to say your code loads it: a guard on its own with `active` set emits a `HarnessDeprecationWarning` as each run starts, since nothing reads `active` without `PlanMode`, and will raise an error in the next major version of Pydantic AI Harness.

To drive plan mode from your own session state instead (as [Pax](pax.md) does with `/plan` and `Shift+Tab`), pass a function as `active` and clear that state in `on_approve`:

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

`PlanMode` reads the function as each run starts and before each model request, switching plan mode on while it returns `True` and off while it returns `False`. Switching it off reaches the next model request: the tool calls of a response the model was already answering still run under plan mode. Switching it on denies right away: until plan mode loads, a tool call made while the function returns `True`, such as one of the response it started returning `True` during, is denied as plan mode would deny it.

An approval switches plan mode off. If the function still returns `True` once `on_approve` has run, plan mode stays off for the rest of that run, compaction included, and the next run switches it on again. If `on_approve` made it return `False`, as `leave_plan_mode` above does, plan mode switches back on when the function next returns `True`, in the same run too.

`PlanMode` orders itself outside [`Permissions`](permissions.md) so active plan-mode denials happen before permission prompts, and normal permissions take over automatically once approved.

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

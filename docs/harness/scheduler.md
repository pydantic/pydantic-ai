---
title: Scheduler
description: "Let an agent schedule deferred wake-up timers for one-shot and recurring check-ins."
---

# Scheduler

Let an agent schedule deferred wake-up timers for itself instead of polling or running shell `sleep` commands. Use [Scheduler][pydantic_ai_harness.scheduler.Scheduler] for one-shot check-ins ("check CI in 5 minutes") or recurring polls with an optional maximum fire count.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/scheduler/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

## Single-run usage

With no `timers` argument, [Scheduler][pydantic_ai_harness.scheduler.Scheduler] manages timers inside a single `agent.run()`. If the model finishes its response while timers are pending, `after_node_run` waits for the next timer to fire and enqueues a [ScheduleFiredPart][pydantic_ai_harness.scheduler.ScheduleFiredPart] so the run continues automatically.

```python {test="skip"}
from pydantic_ai import Agent
from pydantic_ai_harness import Scheduler

agent = Agent('{{ anthropic:large }}', capabilities=[Scheduler()])
result = agent.run_sync('Check the deployment status in 5 minutes and report back.')
print(result.output)
```

The capability gives the model three tools:

- `schedule_timer(prompt, delay_seconds=None, interval_seconds=None, max_fires=None)` -- schedule a one-shot timer (`delay_seconds`) or a recurring check-in (`interval_seconds`, with optional initial `delay_seconds` and `max_fires` cap).
- `list_timers()` -- list pending timers for this conversation with their IDs, remaining time, and prompts.
- `cancel_timer(timer_id)` -- cancel a pending timer by ID.

## Multi-turn hosts

In a multi-turn host such as Pax, a timer should outlive the turn that scheduled it so the user stays in control while the timer waits. Create a [ScheduledTimers][pydantic_ai_harness.scheduler.ScheduledTimers] owner, open it for the session lifetime, and pass it to `Scheduler(timers=..., conversation_id=...)`:

```python {test="skip"}
from pydantic_ai import Agent
from pydantic_ai_harness import Scheduler
from pydantic_ai_harness.scheduler import ScheduledTimers


def on_wakeup(conversation_id: str | None) -> None:
    ...  # Trigger an automated turn (`agent.run(None, ...)`) in the host


timers = ScheduledTimers(on_wakeup=on_wakeup)


async def run_session() -> None:
    async with timers.opened():
        agent = Agent(
            '{{ anthropic:large }}',
            capabilities=[Scheduler(timers=timers, conversation_id='conv-1')],
        )
        # Turn 1 ends right away while the timer stays active in `timers`.
        await agent.run('Check CI in 5 minutes.')
```

When an external [ScheduledTimers][pydantic_ai_harness.scheduler.ScheduledTimers] is passed, `keep_run_alive` defaults to `False`: the turn finishes cleanly, and when a timer fires between turns `ScheduledTimers` queues its [ScheduleFiredPart][pydantic_ai_harness.scheduler.ScheduleFiredPart] and calls `on_wakeup(conversation_id)`. When the host starts the automated wake-up turn (`agent.run(None, ...)` with `Scheduler(..., priority='asap')`), the queued `ScheduleFiredPart` enters the first model request with no synthetic user prompt. If a timer fires while a run is already active, `Scheduler` delivers it into that run via `ctx.enqueue()`.

## Wake-up framing

Fired timers are delivered as [ScheduleFiredPart][pydantic_ai_harness.scheduler.ScheduleFiredPart], a [capability part](../capabilities/custom.md#capability-parts) on the user channel wrapped in `<scheduled_wakeup timer_id="..." fire_count="..." schedule="...">...</scheduled_wakeup>` with `ModelSource('scheduler')`. Because the model authored the prompt text, it carries no user or application authority and cannot grant tool approval.

## Limits, telemetry, and scope

- `max_timers` (default `10`), `max_recurring_fires` (default `10`, or `None` for uncapped), `min_delay_seconds` (default `1.0`), and `max_delay_seconds` (default `86400.0`) bound what the model can schedule.
- Undelivered wake-ups for the same timer coalesce in the pending queue so an inactive conversation cannot accumulate an unbounded backlog.
- `clock` and `sleep` can be injected on `Scheduler` or `ScheduledTimers` for deterministic testing without real waits.
- `Scheduler` adds no extra OpenTelemetry spans: core's instrumentation already spans every tool call (`schedule_timer`, `list_timers`, `cancel_timer`) and every model request, and delivery is observable via [EnqueuedMessagesEvent][pydantic_ai.messages.EnqueuedMessagesEvent].
- `Scheduler` does not support durable execution because in-process timers are not recorded across replay or process boundaries. Combining it with any [durable execution](../durable_execution/overview.md) capability raises [UserError][pydantic_ai.exceptions.UserError] at agent construction.

## API reference

::: pydantic_ai_harness.scheduler.Scheduler

::: pydantic_ai_harness.scheduler.ScheduledTimers

::: pydantic_ai_harness.scheduler.ScheduledTimer

::: pydantic_ai_harness.scheduler.ScheduleFiredPart

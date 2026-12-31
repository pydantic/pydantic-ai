---
title: Timers
description: "Let an agent schedule deferred wake-up timers for one-shot and recurring check-ins."
---

# Timers

Let an agent schedule deferred wake-up timers for itself instead of polling or running shell `sleep` commands. Use [Timers][pydantic_ai_harness.timers.Timers] for one-shot check-ins ("check CI in 5 minutes") or recurring polls with an optional maximum fire count. For durable wall-clock schedules in a named time zone that outlive a process, use [Schedules](schedules.md) instead.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/timers/)

## Single-run usage

With no `registry` argument, [Timers][pydantic_ai_harness.timers.Timers] manages timers inside a single `agent.run()`. Each timer runs as the run's [in-flight work](../capabilities/custom.md#in-flight-work), so if the model finishes its response while timers are pending, the run waits for the next one to fire and enqueue a [TimerFiredPart][pydantic_ai_harness.timers.TimerFiredPart], then continues automatically. A run that pauses for deferred tool calls or a pending model response cancels its timers instead of waiting.

```python
from pydantic_ai import Agent
from pydantic_ai_harness import Timers

agent = Agent('{{ anthropic:large }}', capabilities=[Timers()])
result = agent.run_sync('Check the deployment status in 5 minutes and report back.')
print(result.output)
#> The deployment finished and all health checks pass.
```

The capability gives the model three tools:

- `schedule_timer(prompt, delay_seconds=None, interval_seconds=None, max_fires=None)` -- schedule a one-shot timer (`delay_seconds`) or a recurring check-in (`interval_seconds`, with optional initial `delay_seconds` and `max_fires` cap).
- `list_timers()` -- list pending timers for this conversation with their IDs, remaining time, and prompts.
- `cancel_timer(timer_id)` -- cancel a pending timer by ID.

## Multi-turn hosts

In a multi-turn host such as Pax, a timer should outlive the turn that scheduled it so the user stays in control while the timer waits. Create a [TimerRegistry][pydantic_ai_harness.timers.TimerRegistry] owner, open it for the session lifetime, and pass it to `Timers(registry=..., conversation_id=...)`:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import Timers
from pydantic_ai_harness.timers import TimerRegistry


def on_wakeup(conversation_id: str | None) -> None:
    ...  # Trigger an automated turn (`agent.run(None, ...)`) in the host


registry = TimerRegistry(on_wakeup=on_wakeup)


async def run_session() -> None:
    async with registry.opened():
        agent = Agent(
            '{{ anthropic:large }}',
            capabilities=[Timers(registry=registry, conversation_id='conv-1')],
        )
        # Turn 1 ends right away while the timer stays active in `registry`.
        await agent.run('Check CI in 5 minutes.')
```

When an external [TimerRegistry][pydantic_ai_harness.timers.TimerRegistry] is passed, its timers are listed as the run's in-flight work: detached by default, so the turn finishes cleanly, or drained with `keep_run_alive=True` so the run waits for them. When a timer fires between turns, `TimerRegistry` queues its [TimerFiredPart][pydantic_ai_harness.timers.TimerFiredPart] and calls `on_wakeup(conversation_id)`. When the host starts the automated wake-up turn (`agent.run(None, ...)`), `Timers` automatically enqueues the queued `TimerFiredPart` with `'asap'` priority so it enters the first model request with no synthetic user prompt. If a timer fires while a run is already active, `Timers` delivers it into that run via `ctx.enqueue(..., priority='when_idle')`. Cancelling a timer drops any queued or unacknowledged wake-up for it as well. A wake-up is acknowledged once the model answers the request that carried it, or the run ends without failing. A run that fails before then, such as on a model error, hands it back to the queue and calls `on_wakeup`, but a later run whose `message_history` already holds that wake-up, as the failed run's saved request does, doesn't take it again and acknowledges it, even if that run fails too, so a host retrying a failing run isn't woken on every retry.

## Wake-up framing

Fired timers are delivered as [TimerFiredPart][pydantic_ai_harness.timers.TimerFiredPart], a [capability part](../capabilities/custom.md#capability-parts) on the user channel wrapped in `<pyai:data kind="timers.fired" timer_id="..." fire_count="..." schedule="...">...</pyai:data>` with `ModelSource('timers')`. Because the model authored the prompt text, it carries no user or application authority and cannot grant tool approval.

## Limits and scope

- `max_timers` (default `10`), `max_recurring_fires` (default `10`, or `None` for uncapped), `min_delay_seconds` (default `1.0`), and `max_delay_seconds` (default `86400.0`) bound what the model can schedule.
- Undelivered wake-ups for the same timer coalesce in the pending queue so an inactive conversation cannot accumulate an unbounded backlog.
- `clock` and `sleep` can be injected on `Timers` or `TimerRegistry` for deterministic testing without real waits.
- `Timers` does not support durable execution because in-process timers are not recorded across replay or process boundaries. Combining it with any [durable execution](../durable_execution/overview.md) capability raises [UserError][pydantic_ai.exceptions.UserError] at agent construction.

## Telemetry

`Timers` adds no spans of its own. Core's tool-call spans record each `schedule_timer`, `list_timers` and `cancel_timer` call, and core's model request spans cover the requests a fired timer leads to. Each delivered wake-up is an [`EnqueuedMessagesEvent`][pydantic_ai.messages.EnqueuedMessagesEvent] on the run's event stream.

## API reference

::: pydantic_ai_harness.timers.Timers

::: pydantic_ai_harness.timers.TimerRegistry

::: pydantic_ai_harness.timers.ScheduledTimer

::: pydantic_ai_harness.timers.TimerFiredPart

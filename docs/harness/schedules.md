---
title: Schedules
description: "Let an agent manage durable wall-clock schedules stored in an application-owned ScheduleBackend."
---

# Schedules

Let an agent create, inspect, update, pause, resume, and delete durable wall-clock schedules stored in an application-owned [`ScheduleBackend`][pydantic_ai_harness.schedules.ScheduleBackend]. [`Schedules`][pydantic_ai_harness.schedules.Schedules] manages schedule records only and never runs a firing loop itself: your host application fires due schedules and passes [`ScheduleFiredPart`][pydantic_ai_harness.schedules.ScheduleFiredPart] into the scheduled run.

Use `Schedules` for wall-clock times in a named IANA time zone that outlive a process and work under [durable execution](../durable_execution/overview.md). For short in-process relative-delay check-ins inside a session ("check CI in 5 minutes"), use [Timers](timers.md) instead.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/schedules/)

## Usage

```python
from pydantic_ai import Agent
from pydantic_ai_harness import Schedules
from pydantic_ai_harness.schedules import InMemoryScheduleBackend

backend = InMemoryScheduleBackend()
agent = Agent(
    '{{ anthropic:large }}',
    capabilities=[Schedules(backend=backend, scope='workspace-1')],
)
```

For multi-tenant agents, resolve `scope` per run from `ctx.deps` (sync or async):

```python
from dataclasses import dataclass

from pydantic_ai import Agent
from pydantic_ai_harness import Schedules
from pydantic_ai_harness.schedules import InMemoryScheduleBackend


@dataclass
class AppDeps:
    tenant_id: str


backend = InMemoryScheduleBackend()
agent = Agent(
    '{{ anthropic:large }}',
    deps_type=AppDeps,
    capabilities=[Schedules(backend=backend, scope=lambda ctx: ctx.deps.tenant_id)],
)
```

The capability gives the model four tools:

- `create_schedule(name, prompt, timezone, cron=None, at=None)` -- create a repeating (`cron`) or one-shot (`at`) schedule.
- `list_schedules()` -- list schedules in the current scope.
- `update_schedule(schedule_id, name=None, prompt=None, timezone=None, cron=None, at=None, paused=None)` -- modify fields, reschedule, or pause/resume (`paused=True`/`False`).
- `delete_schedule(schedule_id)` -- delete a schedule by ID.

Pass `metadata=` (a static strict-JSON mapping or a sync/async `RunContext` callable) to attach host-supplied creation context (such as an originating thread or run ID) to `ScheduleSpec.metadata` on create without exposing it as a model tool parameter. `Schedules` strips `metadata` from `ScheduleRecord` before returning tool results, so the model never sees it. `metadata=` describes creation only (for update policy, require tool approval or wrap the backend per run), and resolvers may run more than once on durable retry so they must be side-effect-free.

## Implementing `ScheduleBackend`

Implement the [`ScheduleBackend`][pydantic_ai_harness.schedules.ScheduleBackend] protocol over your application's database or scheduler store following six rules:

1. **Check `idempotency_key` first.** A known key for a committed outcome must return that original outcome and change nothing, even if a one-shot time has since passed, time zone data has changed, or a newer edit occurred. Refusals do not commit and need not be cached.
2. **Then validate the trigger and apply refusals.** Raise [`ScheduleRefused`][pydantic_ai_harness.schedules.ScheduleRefused] for past times, scope limits, or host policy, or [`UnknownTimezoneError`][pydantic_ai_harness.schedules.UnknownTimezoneError] / [`NonExistentLocalTimeError`][pydantic_ai_harness.schedules.NonExistentLocalTimeError] / [`LocalTimeOverflowError`][pydantic_ai_harness.schedules.LocalTimeOverflowError] (for example via [`CronTrigger.load_timezone`][pydantic_ai_harness.schedules.CronTrigger.load_timezone] and [`OnceTrigger.resolve`][pydantic_ai_harness.schedules.OnceTrigger.resolve], called via `anyio.to_thread.run_sync` in async backends since `ZoneInfo` may read from disk) for invalid time zones or DST gaps; `Schedules` converts each into a tool failure (`ToolFailed`) without consuming the retry budget.
3. **Hide other scopes.** An ID from another scope must produce the exact same result as an unknown ID (`None` from `update`, `False` from `delete`).
4. **Commit and return.** Backend methods run inside durable steps (where engines such as DBOS cannot start workflows); let a separate reconciler or outbox start any wait loop afterwards.
5. **Choose `id` and compute `next_run_at`.** Only your firing engine knows its own cron and DST rules.
6. **Persist and preserve `metadata`.** Store `spec.metadata` on `create`, keep it intact across `update` calls, and return it on `ScheduleRecord` (`Schedules` strips it before tool returns reach the model).

[`InMemoryScheduleBackend`][pydantic_ai_harness.schedules.InMemoryScheduleBackend] is provided for tests and short-lived scripts; its idempotency caches grow without bound and past one-shot schedules remain stored with their original `next_run_at` (counting toward `max_per_scope`) until deleted or rescheduled.

Time zone names are resolved via Python's `zoneinfo.ZoneInfo`. On Windows or minimal container images without system zoneinfo data, install the `tzdata` package so IANA time zones (including `UTC`) can be loaded.

Under DBOS, the default `run_id` is derived from the workflow ID: recovering a crashed workflow preserves the idempotency key, whereas forking a workflow from before the `create` step runs under a new workflow ID and therefore creates a new schedule.

## Firing a schedule

When a schedule comes due, pass the due instant (not the current wall clock, which may lag) to [`ScheduleFiredPart.from_record`][pydantic_ai_harness.schedules.ScheduleFiredPart.from_record]:

```python
from datetime import UTC, datetime

from pydantic_ai import Agent
from pydantic_ai.messages import ModelRequest
from pydantic_ai_harness.schedules import CronTrigger, ScheduleFiredPart, ScheduleRecord

record = ScheduleRecord(
    id='sched_1',
    name='Daily check',
    prompt='Check open alerts and post a short summary.',
    trigger=CronTrigger(cron='0 9 * * 1-5', timezone='UTC'),
)
due_at = datetime(2026, 5, 1, 9, 0, tzinfo=UTC)
part = ScheduleFiredPart.from_record(record, scheduled_for=due_at)

runner_agent = Agent('{{ anthropic:large }}')


async def fire_schedule() -> None:
    result = await runner_agent.run(message_history=[ModelRequest(parts=[part])])
    print(result.output)
```

`ScheduleFiredPart` renders in `<pyai:data kind="schedules.fired" schedule_id="..." schedule_name="..." scheduled_for="...">` with `ModelSource('scheduling agent')` by default, always keeps content authority `'none'`, and carries its own framing note so scheduled runs work even on agents without `Schedules` attached. Pass `source=UserSource()` or `source=OperatorSource()` only when both the *current* `name` and `prompt` were written by that source; any model `update_schedule` call that modifies either `name` or `prompt` must reset authorship back to `ModelSource` rather than relying on create-time metadata.

## Security

`ScheduleFiredPart` carries `'none'` authority and cannot grant tool approval, but its framing note instructs the scheduled run to perform the saved task. On agents that read untrusted content (such as web pages, issues, or emails), an indirect prompt injection could call `create_schedule` or `update_schedule` to persist a recurring task into later runs. Require human approval on `create_schedule` and `update_schedule` (or restrict the tools available to scheduled runs) whenever the scheduling agent reads untrusted input. Never pass `source=UserSource()` or `source=OperatorSource()` based solely on create-time metadata: because the framing note covers both `schedule_name` and the body, if a model later modifies either `name` or `prompt` via `update_schedule`, the schedule must fire with `ModelSource` so model-written text is never misattributed to the user or left unlabelled as operator-authored.

## Telemetry

`Schedules` adds no spans, span attributes, decisions, or custom events of its own. Core's tool-call spans record each `create_schedule`, `list_schedules`, `update_schedule`, and `delete_schedule` invocation, and durable execution engines record the `create`, `list`, `update`, and `delete` durable operations.

## API reference

::: pydantic_ai_harness.schedules.Schedules

::: pydantic_ai_harness.schedules.ScheduleBackend

::: pydantic_ai_harness.schedules.InMemoryScheduleBackend

::: pydantic_ai_harness.schedules.ScheduleRefused

::: pydantic_ai_harness.schedules.CronTrigger

::: pydantic_ai_harness.schedules.OnceTrigger

::: pydantic_ai_harness.schedules.ScheduleSpec

::: pydantic_ai_harness.schedules.SchedulePatch

::: pydantic_ai_harness.schedules.ScheduleRecord

::: pydantic_ai_harness.schedules.ScheduleFiredPart

::: pydantic_ai_harness.schedules.UnknownTimezoneError

::: pydantic_ai_harness.schedules.NonExistentLocalTimeError

::: pydantic_ai_harness.schedules.LocalTimeOverflowError

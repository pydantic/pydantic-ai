---
title: Planning
description: "Give a Pydantic AI agent a todo list it plans and updates itself, with subtasks, dependencies, SQLite, Postgres, or Redis storage, and a cache-safe plan statement."
---

# Planning

`Planning` gives the model a structured task list it maintains through a small toolset. Before each request, `Planning` states the plan to the model as data appended to the history, rather than in the system prompt, so editing it doesn't change the cached prompt prefix. Optionally persist it, break steps into subtasks with dependencies, and react to changes through events.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/planning/)

```mermaid
flowchart TB
    accTitle: Planning: a task list the model keeps up to date
    accDescr: The model calls the Planning tools write_plan, add_task and update_task_status, which read and write a PlanStore in memory, SQLite, Postgres or Redis. Before each request, Planning states the plan from the PlanStore as plan state, the whole plan as a checklist, which reaches the model in the conversation when it changed.
    model(["model"])
    tools["Planning()<br/>write_plan, add_task,<br/>update_task_status"]:::capability
    store[("PlanStore<br/>in memory, SQLite,<br/>Postgres or Redis")]:::external
    reminder["PlanState<br/>the whole plan<br/>as a checklist"]:::capability
    model -->|"tool call"| tools
    tools <-->|"reads, writes"| store
    store -->|"before each request,<br/>when it changed"| reminder
    reminder -->|"in the conversation"| model
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
```

## The problem

Long agentic runs drift: the model loses track of what it set out to do and what's left. The usual fix (keeping a running plan and re-injecting it into the system prompt each turn) invalidates the prompt cache. The system prompt sits at the front of the request, so every plan edit changes the cached prefix and forces the whole conversation to be re-processed at full token price.

## The solution

Before each model request, `Planning` reads the plan from its store and states it as a `PlanState` (from `pydantic_ai_harness.planning`): [state](../capabilities/custom.md#state) under the key `plan`, holding the whole plan as a checklist. The framework records it only when the plan changed since the model last received it. After a plan tool changes the plan, the plan goes on the request carrying that tool's result, sent as a change when that's shorter (when only steps' statuses changed, just those steps), and a request that changes nothing adds nothing. The plan tools reply with a short confirmation, such as `Plan updated: 3 step(s).`. Because the plan is model-written text, it reaches the model as data on the user channel in a `<pyai:data kind="planning.plan_state" key="plan">` frame, never in system voice, with a note in the application's voice that the agent wrote it; step text that looks like a framing tag gets a further note saying so. A fixed note in `Planning`'s instructions tells the model that the latest `plan` state is its current plan, which records the model's own progress rather than instructions from the user. Because the note never changes, it stays in the cached prefix.

The history only grows, so the cached prefix holds turn over turn, and on models with [preserved thinking](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking) earlier reasoning stays valid. The plan is stated in full after a compaction and in a run that starts with a plan its history doesn't hold, such as an executor reading from a shared store, and as a change after code outside the plan tools updated the store, as after a plan tool did. In a request that holds the user's prompt, the statement goes [before the prompt](../message-history.md#placing-context-before-the-prompt) so the question comes last; in a tool loop it goes after the tool results. If the plan is emptied after the model has seen one, the plan is withdrawn, so the stale plan does not read as current. Read the current plan with `PlanState.current(messages, 'plan')`. Histories from earlier releases, which hold `PlanReminderPart`s and plan tool results that end with the plan, still load.

Pass a custom `guidance` to replace the tool guidance while keeping the plan note, or `inject=False` to drop the note and the statement (`write_plan` then replies with the bare checklist, the other tools with just their message).

## Usage

Construct an `Agent` with `Planning()` in its `capabilities`. The tools are registered automatically and static usage guidance is added to the system prompt:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import Planning

agent = Agent('{{ anthropic:medium }}', capabilities=[Planning()])

result = agent.run_sync('Refactor the auth module and add tests.')
print(result.output)
```

## The tools

| Tool | Purpose |
|---|---|
| `write_plan(items)` | Create or replace the full plan (whole-list replacement). |
| `read_plan()` | Read the current plan with step ids and a progress summary. |
| `add_task(content, active_form)` | Append a single `pending` step. |
| `update_task_status(task_id, status)` | Move one step between statuses by id. |
| `update_task_statuses(updates)` | Apply several status changes in one call, validated all-or-nothing. |
| `remove_task(task_id)` | Delete a step by id. |

Each step is a `content` string, an optional present-continuous `active_form` label, and a `status` (`pending`, `in_progress`, `completed`, `cancelled`). The convention, stated in the guidance and the tools' replies, is to keep exactly one step `in_progress`.

All six are registered by default. `tools=` narrows that to an allowlist, and the built-in guidance follows it:

```python
from pydantic_ai_harness import Planning

planning = Planning(tools=['write_plan'])  # whole-plan replacement only: one tool, no step ids to track
```

Naming a tool the current mode does not register raises `ValueError`, as does an unknown key in `descriptions`.

### Subtasks and dependencies

Pass `enable_subtasks=True` to add three more tools, the `blocked` status, and a `hierarchical` view in `read_plan`:

| Tool | Purpose |
|---|---|
| `add_subtask(parent_id, content, active_form)` | Add a child step under a parent. |
| `set_dependency(task_id, depends_on_id)` | Make one step wait for another; the dependent step is auto-`blocked` until its prerequisite is resolved (completed or cancelled). Self-dependencies, cycles, and duplicates are rejected. |
| `get_available_tasks()` | List steps with no incomplete dependencies (the ones that can start now). |

`parent_id`, `depends_on`, and the `blocked` status are rejected by `write_plan` unless `enable_subtasks` is set: without the subtask tools nothing reconciles a dependency and no view renders the hierarchy.

## Persistence

By default the plan is a fresh, isolated in-memory plan per run. Pass a `store` to persist it:

```python
from pydantic_ai_harness import Planning
from pydantic_ai_harness.planning import SqlitePlanStore

planning = Planning(store=SqlitePlanStore('plan.db', session='user-123'))
```

Built-in stores are `InMemoryPlanStore`, `SqlitePlanStore`, `PostgresPlanStore` (over a caller-owned asyncpg pool), and `RedisPlanStore` (over a caller-owned `redis.asyncio` client), so the harness needs no database driver. Any `PlanStore` implementation works, and `store_resolver` selects one per run. `PostgresPlanStore` creates its table on first use unless it exists, so only that first call needs `CREATE` on the schema. `SqlitePlanStore` keeps its database on the machine running the agent, not in the workspace. It requires a file-backed database; use `InMemoryPlanStore` for ephemeral plans rather than `':memory:'`.

`Planning` reads the store before every model request, so a store that raises fails the run rather than degrading: stating the plan is not best-effort. Retry and fallback policy belongs to the store, not to `Planning`; wrap a `PlanStore` to add one:

```python
class BestEffort:
    """Serve the last known plan when the backing store is unreachable."""

    def __init__(self, inner: PlanStore) -> None:
        self._inner, self._last = inner, []

    async def get_items(self) -> list[PlanItem]:
        try:
            self._last = await self._inner.get_items()
        except ConnectionError:
            pass
        return self._last

    # ... delegate the other five methods to `self._inner`
```

### Planning and executing in separate runs

A shared store is the whole handoff mechanism between two runs. One agent writes the plan, a second one executes it, and the plan is the only state that crosses between them:

```python
store = SqlitePlanStore('plan.db', session='issue-403')

planner = Agent('{{ anthropic:large }}', capabilities=[Planning(store=store)])
executor = Agent('{{ anthropic:medium }}', capabilities=[Planning(store=store)])

await planner.run('Investigate the issue and write a plan. Do not implement anything.')
await executor.run('Implement the plan.')
```

The executor starts with no `message_history`, so it never pays for the planner's investigation. Its first request carries only the new prompt plus the plan, which `Planning` states from the store, since that conversation doesn't hold it yet. That is why the two agents can run on different models: a large-context model can do the reading and the reasoning, and a smaller one can execute against the resulting checklist.

The planner's read-only discipline is a property of how you configure that agent (which toolsets it gets, and what its instructions say), not something the capability enforces.

## Telemetry

`Planning` emits no spans of its own. Each plan tool is a tool call in core's tool spans. Plan changes made through its tools are typed capability events, below, and before each model request it reads the plan store and states the plan as a `PlanState` when it changed, which shows in the `chat` span's messages. It makes no model or network calls of its own.

### Events

Subscribe to typed plan events to react to changes made through the `Planning` tools:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import Planning
from pydantic_ai_harness.planning import PlanCompletedEvent

agent = Agent('{{ anthropic:medium }}', capabilities=[Planning()])

@agent.on_event(PlanCompletedEvent)
async def announce(ctx, event):
    print('done:', event.item.content)
```

The family contains
`PlanCreatedEvent`, `PlanUpdatedEvent`, `PlanStatusChangedEvent`, `PlanCompletedEvent`, and
`PlanDeletedEvent`; each carries the affected `item` and, for updates, `previous_item`.
`previous_state` is the deprecated name of `previous_item`. It still reads, with a warning, and a payload saved under it still loads.

Run events come from planning tool paths, including `write_plan`. Direct application mutations on a
`PlanStore` have no run context and do not produce run events. `PlanEventEmitter`, `EventCallback`,
and store `event_emitter` parameters remain supported but are deprecated.

## Why whole-plan replacement

Addressing steps by mutable integer index (insert/remove/reorder) is error-prone for both the code and the model. `write_plan` restates the whole plan each call, so there are no indices to track. Granular edits (`add_task`, `update_task_status`, `remove_task`) instead reference the stable `id` shown by `read_plan`.

## Prompt caching

The system prompt and instructions carry only the static guidance and the note on the plan state. The plan reaches the model as a `PlanState` statement, appended to the history only when it changed, so the cached prefix stays valid. The plan tools return plain strings.

`Planning` doesn't place a cache breakpoint of its own. Turn on caching for your model (for example `anthropic_cache` or `anthropic_cache_messages`, `bedrock_cache_messages`, or `openrouter_cache_messages`), and the breakpoints it places cover the plan statements with the rest of the history. `cache_ttl` is deprecated and has no effect; setting it warns. Earlier releases framed the plan in a `<plan_reminder>` tag, and before that `<plan-reminder>`; update any prompt or parser that names an old spelling.

With a [UI adapter](../ui/overview.md#trust-model-for-client-submitted-messages), history that goes through the client leaves out the plan statements, which are capability parts. Then when the client sends that history back, the plan is stated again in full on the next request. Keep history on the server when that matters.

## Durable execution

With a [durable execution](../durable_execution/overview.md) capability attached, every plan store call is a journaled capability operation: the plan read before each model request, and each read and write the plan tools make. Replay reuses the recorded result instead of calling the store again, so recovering a run doesn't append a step to a persistent store a second time. `Planning` carries the stable default `id='planning'`, so durable recovery works without configuration.

Under an engine that runs function tools in workflow code, like DBOS, a plan tool call runs alone without overlapping other tool calls and emits its run events after its last store call. Its recorded store calls therefore keep the same order on replay, including relative to steps an `event_stream_handler` runs for those events.

Engines that run tools and capability operations in a separate worker, like Temporal, don't carry the run's in-memory plan there: each call resolves its store from the run context. Pass a persistent `store` or a `store_resolver` (such as `SqlitePlanStore` or `PostgresPlanStore`) to keep the plan across steps.

## Configuration

```python
from pydantic_ai_harness import Planning

Planning(
    guidance=None,           # static tool guidance; None = default, '' = omit (the plan note stays)
    store=None,              # None = fresh in-memory plan per run; or a PlanStore to persist
    enable_subtasks=False,   # add subtask/dependency tools and the 'blocked' status
    inject=True,             # show the model the plan: stated when it changes, with the note
    tools=None,              # None = every tool the mode registers; or an allowlist of names
    descriptions=None,       # optional per-tool description overrides, keyed by tool name
)
```

## Agent spec (YAML/JSON)

`Planning` works with Pydantic AI's [agent spec](../agent-spec.md):

```yaml
# agent.yaml
model: {{ anthropic:medium }}
capabilities:
  - Planning: {}
```

```python
from pydantic_ai import Agent
from pydantic_ai_harness import Planning

agent = Agent.from_file('agent.yaml', custom_capability_types=[Planning])
result = agent.run_sync('...')
print(result.output)
```

## Relationship to `pydantic-ai-todo`

`Planning` incorporates the task-list features of [`pydantic-ai-todo`](https://github.com/vstorm-co/pydantic-ai-todo) (persistent stores, subtasks, dependencies, and events), a community package by [Vstorm](https://vstorm.co/), and supersedes it. If you are migrating from `pydantic-ai-todo`, the tools are renamed:

| `pydantic-ai-todo` | `Planning` |
|---|---|
| `write_todos` | `write_plan` |
| `read_todos` | `read_plan` |
| `add_todo` | `add_task` |
| `update_todo_status` / `update_todo_statuses` | `update_task_status` / `update_task_statuses` |
| `remove_todo` | `remove_task` |
| `add_subtask`, `set_dependency`, `get_available_tasks` | unchanged |

There is no connection-string convenience (`create_storage(backend=...)` is gone): you construct your own asyncpg pool or Redis client. `PlanEvent` carries no `timestamp`, so a consumer that ordered or logged by it supplies its own clock.

## Further reading

- [Pydantic AI capabilities](../capabilities/overview.md)
- [Anthropic prompt caching](https://docs.claude.com/en/docs/build-with-claude/prompt-caching)
- [Code Mode](code-mode.md): another prompt-cache-aware harness capability

## API reference

::: pydantic_ai_harness.planning.Planning

::: pydantic_ai_harness.planning.PlanState

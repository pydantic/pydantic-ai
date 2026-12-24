---
title: System Reminders
description: "Re-inject reminders into a long Pydantic AI agent run on a cadence or condition to counter instruction fade, without breaking the prompt cache."
---

# System Reminders

Re-state targeted behavioral guidance partway through a run, on a fixed cadence or reactively from a condition. Use it to counter instruction fade, where the model drifts from its initial guidance over many tool-use turns. Reminders don't move the cached prompt prefix.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/system_reminders/)

```mermaid
flowchart TB
    accTitle: System Reminders: restate guidance late in a long run
    accDescr: The agent loop fills each model request with a cached prefix of tools, instructions and conversation. Before each request, the SystemReminders capability runs in before_model_request, and a Reminder(interval=3) adds a reminder on requests 3 and 6. The reminder sits at the tail of the request, after the cache breakpoint, for that request only, and the request goes to the model.
    loop["agent loop"]
    cap["SystemReminders()<br/>before_model_request"]:::capability
    subgraph request["Model request"]
        prefix["cached prefix<br/>tools, instructions,<br/>conversation"]
        tail["reminder at the tail,<br/>after cache breakpoint,<br/>this request only"]:::capability
    end
    model(["model"])
    loop --> prefix
    loop -->|"before each request"| cap
    cap -.->|"Reminder(interval=3):<br/>on requests 3 and 6"| tail
    request --> model
    classDef capability stroke:#E520E9,stroke-width:2px
```

## How it works

`SystemReminders` injects reminders on each model request, either statically (`Reminder`, on a cadence) or dynamically (a callable that reads the run context). Each firing enqueues a `ReminderPart`, a [capability part](../capabilities/custom.md#capability-parts) in the application's voice, which the model sees as a [request-scoped system prompt](../message-history.md#request-scoped-system-prompts) at the **tail** of the request. The model sees a request-scoped prompt only in the model request it's part of: the next request, even the next step of the same run, no longer shows it. It's recorded in the message history like any other part. A static `Reminder` can be a [lasting reminder](#lasting-reminders) instead, kept in front of the model for the rest of the conversation.

- On Anthropic models that take mid-conversation system messages, it's sent as a turn-scoped system message (`clear_at`): every copy stays on the wire, the API stops rendering each one once the next request arrives, and a cleared one costs no tokens. Leaving earlier reminders in place is what keeps the cached prefix and the model's earlier reasoning valid; deleting one would invalidate every thinking block after it on models with preserved thinking.
- Everywhere else, it's sent with its own request only, at the end, rendered like any other [mid-conversation system prompt](../message-history.md#mid-conversation-system-prompts), and left out of later ones.
- The cache breakpoints your model's caching settings place (such as `anthropic_cache`) go *before* the reminder, so the cached prefix (tools + system + real conversation) is reused turn over turn and only the small reminder falls outside it.

Injecting into the system prompt or instructions instead would sit at the front of the request, so every reminder would bust the cached prefix. This capability avoids that.

For a rule that changes rather than one that has to keep holding, see [keeping a rule in force over a long conversation](../agent.md#keeping-a-rule-in-force).

## Usage

Construct an `Agent` with `SystemReminders(...)` in its `capabilities`:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import SystemReminders
from pydantic_ai_harness.system_reminders import Reminder

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        SystemReminders(
            reminders=[Reminder('Stay focused on the original request.', interval=5)],
        )
    ],
)

result = agent.run_sync('Refactor the auth module and add tests.')
print(result.output)
```

## Static reminders

A `Reminder` fires on a cadence within a run:

| Field | Purpose |
|---|---|
| `content` | The reminder text. |
| `interval` | Fire every N model requests (`interval=3` fires on the 3rd, 6th, ...). |
| `first_after` | Request number of the first fire, then every `interval` after. `None` = first multiple of `interval` (plain modulo). |
| `trigger` | Predicate over `RunContext`. When set, fires only when it returns `True` *and* the cadence matches. |
| `max_fires` | Cap the number of fires per run. `None` = no limit. |
| `tag` | Also wrap the content in `<tag>\ncontent\n</tag>`. `None` sends the raw content. |
| `scope` | `'request'` (the default) shows each firing for its own request only; `'conversation'` keeps it in front of the model for the rest of the conversation. See [Lasting reminders](#lasting-reminders). |
| `skip_unchanged` | Skip a firing while a copy of the same text is still in the history the model sees. Requires `scope='conversation'`. See [Lasting reminders](#lasting-reminders). |

A request-scoped reminder, the default, adds recency; it doesn't keep a rule in force. The model sees each firing only in the request it fires on, so with `interval>1` it sees the reminder on the requests where it fires and not on the ones in between, and a `trigger` or `max_fires` narrows that further. Text the model must follow at every step belongs in the agent's [instructions](../agent.md#instructions), which every request sends. Guidance it must still act on several steps after a firing can be a [lasting reminder](#lasting-reminders).

A reminder is a system prompt, so the model is already shown it as one: as a native system message where the model supports it, and in a `<system>` tag otherwise. It needs no tag of its own, so `tag` defaults to `None`. The default used to be `'system-reminder'`; `tag='system-reminder'` restores the old wrapping.

The `tag` wrapping applies only to static `Reminder` content. A `str` a dynamic callable returns (including `GoalReanchor`'s) is sent as written, and one that looks like a framework frame, such as a `<system` tag, raises `UserError` and fails the run; an `LLMReminder`'s `GeneratedReminder` is quoted as data, as described under [Dynamic reminders](#dynamic-reminders).

### Lasting reminders

By default a reminder is request-scoped: the model sees it on the request it fires on, and not after. That's what a nudge about the next step needs, and the history doesn't fill up with copies the model keeps re-reading. Some guidance has to outlast that step, such as an obligation the model meets several tool calls later. Set `scope='conversation'` (named as in [`CapabilityPart.scope`][pydantic_ai.messages.CapabilityPart.scope]) to record each firing as a lasting system prompt instead:

```python
from pydantic_ai_harness import SystemReminders
from pydantic_ai_harness.system_reminders import Reminder

SystemReminders(
    reminders=[
        Reminder(
            'Run the tests and report any failures before you finish.',
            interval=10,
            scope='conversation',
        )
    ],
)
```

Each firing adds a `ReminderPart` to the message history for good, and every later request sends all of them again. So the history grows by one part per firing: with `interval=N`, a run of R requests gains `R // N` copies, and with the default `interval=1`, one on every request. The copies are appended and never moved, so the cached prefix holds, and with caching turned on for your model each earlier copy is read from cache. Use `interval` and `max_fires` to bound the growth: `max_fires=1` records the reminder once per run.

To keep one copy instead of one per firing, set `skip_unchanged=True`. A firing is skipped while a lasting copy of the same text is still in the history the model sees, from the latest native compaction boundary on, so chained runs that pass the history along don't add a copy each. Once compaction drops the copy, or the text changes, the next firing records it again. The check reads the history as `SystemReminders` sees it, so list a `ProcessHistory` or compaction capability that drops messages before `SystemReminders`.

Choose the scope by what the text has to do:

- Text that holds on every step and never changes belongs in the agent's [instructions](../agent.md#instructions), not in a reminder: it's sent once per request at the start, cached, and never adds to the history.
- Text that matters for the next step only, or carries a value that changes (a count, a time, a budget), stays request-scoped, so stale copies don't pile up in the history.
- Text that must still apply several steps after it fires is a lasting reminder.

A lasting reminder is operator text, sent in system voice like any other reminder. It's a `ReminderPart` in the application's voice, so `SummarizingCompaction` summarizes it as a system message, never as something the user said, and `keep_user_messages` never keeps it. Recognized by its type, it's never taken for a summary an earlier release stored as a system prompt. Copies that compaction summarized away are recorded again on the reminder's next firing.

## Dynamic reminders

A dynamic reminder is any callable `(RunContext) -> str | None` (sync or async), evaluated on every model request. Return a string to inject, or `None` to skip. Use it for conditions that depend on run state, such as a token budget, a recent compaction, or a mode switch:

```python
from pydantic_ai_harness import SystemReminders

SystemReminders(
    dynamic_reminders=[
        lambda ctx: 'Wrap up soon.' if ctx.run_step > 20 else None,
    ],
)
```

A static `Reminder` and a `str` a dynamic callable returns are operator text, sent as a system prompt as written, so the model reads them with the authority of your instructions: return only text you wrote yourself. Static `Reminder` content that looks like a framework frame, such as a `<system>` tag, raises `UserError` when the `Reminder` is created. The built-in dynamic reminders never put text they didn't write in system voice: text a model wrote, such as an `LLMReminder`'s, is `'none'` even when you configured the model, because [text gets the authority of whoever wrote it](../capabilities/custom.md#where-the-content-came-from).

`GoalReanchor` doesn't quote the user at all: it points the model back at the user's first request, which is already in the conversation. `LLMReminder` returns a `GeneratedReminder`, a distinct type rather than a `str`, so string operations can't turn the generated text into operator text; a wrapper that passes it through keeps it as data.

`SystemReminders` sends a `GeneratedReminder` as a `GeneratedReminderPart`: the generated text on the user channel, behind a fixed note in the application's voice. The note says the reminder model wrote the text, not the user or the application, ranks it below your instructions and the user's request, and says it can only correct how the model does the user's task, not ask for an action such as a tool call that the user didn't ask for. The note and the text are one record in the message history, so they are always sent, compacted, and summarized together. History that round-trips through a UI client is the exception: see [UI history](#ui-history).

Text in the generated reminder that imitates a framing tag is marked as written by the reminder model, so it can't pose as system text. The transcript `LLMReminder` sends the reminder model starts at the latest native compaction boundary. Its original goal is the current run's opening prompt when the run started from `message_history`; a `GoalReanchor` or `LLMReminder` called outside `SystemReminders` keeps the window's first prompt, except in a nested run given the outer run's `run_id`, which takes the outer run's goal.

### `GoalReanchor`: zero-cost goal anchoring

`GoalReanchor` points the model back at the run's first user request and asks it to check its next action advances it. After native compaction it points at the request as the compaction summary records it, when the request itself is no longer in what the model sees. No model call, no dependencies:

```python
from pydantic_ai_harness import SystemReminders
from pydantic_ai_harness.system_reminders import GoalReanchor

SystemReminders(dynamic_reminders=[GoalReanchor()])
```

### `LLMReminder`: model-generated nudges

`LLMReminder` has a model summarize a compact transcript (original goal + recent activity) into a short stay-on-task nudge. It requires an explicit `model` (there is no default model ID) and falls back to `GoalReanchor` text on any error, so a failed generation never blocks the run:

```python
from pydantic_ai_harness import SystemReminders
from pydantic_ai_harness.system_reminders import LLMReminder

SystemReminders(dynamic_reminders=[LLMReminder(model='{{ anthropic:small }}', interval=10)])
```

`LLMReminder` generates every `interval` model requests: the 10th, 20th, 30th, ... by default, the cadence `TrajectoryJudge` reviews a run on. Each firing issues one extra model call (its usage is threaded onto the parent run via `ctx.usage`, so it shows up in `result.usage`, and the generation run is filed under the parent's `conversation_id`), and adds one `GeneratedReminderPart`, the generated text with its note, to the message history for good, sent again on every later request. So `interval` bounds both: a run of R requests makes `R // interval` extra calls and gains `R // interval` parts. A run shorter than `interval` requests gets no generated reminder, which is the point of the default: instruction fade sets in over long runs. Set `interval` lower for a tighter cadence, and add `GoalReanchor` alongside it for a free check on every request in between:

```python
from pydantic_ai_harness import SystemReminders
from pydantic_ai_harness.system_reminders import GoalReanchor, LLMReminder

SystemReminders(dynamic_reminders=[GoalReanchor(), LLMReminder(model='{{ anthropic:small }}', interval=5)])
```

!!! warning "`LLMReminder` generates every 10 requests by default"
    `LLMReminder` defaults to `interval=10`. Earlier releases generated on every model request, so an agent with an `LLMReminder` and no cadence of its own grew its history on every step. Pass `interval=1` to generate on every request as before. A wrapper that gates `LLMReminder` itself should pass `interval=1`, so the wrapper alone decides.

The nested call runs under the parent's `usage_limits` with one request held back for the model request it precedes, so the reminder cannot push a run past its `request_limit`; once the budget is that tight the generation is skipped and `GoalReanchor` text is used instead. Every other generation failure is logged at warning level with its traceback under the `pydantic_ai_harness.system_reminders` logger namespace, once per run, so a misconfigured `model` (bad id, missing key) shows up in the logs once per run rather than on every model request, while the run carries on with the fallback text.

Under a durability engine, a `LLMReminder` listed directly in `dynamic_reminders` is a journaled
capability operation: replay restores the recorded reminder instead of repeating the model call,
and a generation error is recorded as the `GoalReanchor` fallback rather than inheriting the
engine's retry policy, so a best-effort reminder cannot stall the run. `SystemReminders` carries the
stable default `id='system_reminders'`, so durable recovery works without configuration.

Only a direct entry takes that route. Two shapes do not:

- A wrapper of your own that calls `LLMReminder` (to gate it on a condition, say) calls it from
  orchestration context, where engines that forbid I/O can fail the call outright. Called that way,
  it still applies its `interval`, counted in run steps (`ctx.run_step`).
- An `LLMReminder` subclass that overrides `__call__` runs that override directly, so it cannot be
  journaled either.

Without a durability engine, generation runs directly in all three cases, with the same fallback to
`GoalReanchor` on error.

### `LLMReminder` or `TrajectoryJudge`

[Trajectory Judge](trajectory-judge.md) also has a second model read the run and adds its text to the conversation, framed the same way: a fixed note in system voice and the generated text as data on the user channel. They differ in what that model is asked and when its text is added:

- `LLMReminder` restates the goal on every firing, whether or not the run has drifted. It's generated before the request it goes out with, so each firing adds that model call's latency, and it reads a compact transcript of the goal and recent messages. On error it sends `GoalReanchor` text instead.
- `TrajectoryJudge` asks whether the run is on track and adds nothing to the history when it is. Outside durable execution it runs alongside the agent, so it adds no latency, and it reads the opening request and the most recent activity within `window` tokens, tool calls and results included. An evaluation error is raised on the run, so give it an `agent` with a fallback model if it should degrade instead.

Use `LLMReminder` for a regular, model-written refresher of the goal, and `TrajectoryJudge` to correct a run only when it goes off course. For plain goal re-anchoring with no model call, use `GoalReanchor`.

## Authority by kind of text

Each kind of text this capability sends the model has a default authority, set by who wrote it:

| Text | Written by | Reaches the model as |
|---|---|---|
| Static `Reminder` content, a `str` a dynamic reminder returns, and `GoalReanchor` text | You, or the library's fixed wording | In the application's voice, as operator text |
| An `LLMReminder`'s generated text | The reminder model | Data on the user channel, framed as written by the reminder model (authority `'none'`) |
| The note ahead of an `LLMReminder`'s generated text | The library's fixed wording | In the application's voice, as operator text |

There's no option to raise a kind's authority. A capability's own `authority` (set with [`with_authority()`][pydantic_ai.capabilities.AbstractCapability.with_authority]) lowers its operator-voice text, so it reaches the model as data instead. [Trajectory Judge](trajectory-judge.md#authority-by-kind-of-text) covers the judge's text.

## Restating changed instructions

An instruction with [`on_change='append'`](../agent.md#appending-instruction-changes) keeps its first value in the cached prefix and delivers each change later in the conversation. Some smaller models, such as Ministral on Mistral's API, keep following the first value after it has changed, because the change arrives as a later system message and the first value is the one at the start. Frontier models generally don't need anything extra.

`RestateChangedInstructions` is an opt-in capability for those models. On each request it compares every appending instruction with the value it had when the conversation's instructions were last opened, and repeats the current text of each one that differs at the tail of the request, as written, in one request-scoped reminder. A withdrawn instruction gets a note that it no longer applies instead. It repeats nothing before an instruction changes or once it is back to its first value, makes no model call, and is separate from `SystemReminders`. An appending instruction first added later in the conversation has no first value to compare with, so it's repeated on every request until the conversation's instructions are next opened, for example by compaction.

```python
from pydantic_ai import Agent
from pydantic_ai_harness.system_reminders import RestateChangedInstructions

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[RestateChangedInstructions(names=['mode'])],
)


@agent.instructions(name='mode', on_change='append')
def mode() -> str:
    return 'Reply in English.'
```

`names` limits it to the named instructions (as in `@agent.instructions(name=...)`); by default it covers every one. Only the agent's own and a run's own instructions are repeated, not a capability's or a toolset's, and an instruction with `on_change='rewrite'` has nothing to repeat.

- **Cost:** after a change, one extra request-scoped part per request, at the tail and outside the cached prefix, carrying the instruction's text. It isn't kept in the model's later requests. For an instruction whose text changes on every request, such as one that includes the time, leave it out with `names=`.
- **When it doesn't help:** if the static instructions contradict the change, the model still has two conflicting statements. Keep a rule that changes out of the static instructions and give it its own instruction function.
- **With a capability that redacts instructions:** `RestateChangedInstructions` sits innermost (see [ordering constraints](../capabilities/custom.md#ordering)), so a capability that rewrites or redacts instructions in `before_model_request` runs before the text is copied, whatever the list order. The exception is another innermost capability listed after it.
- **With [`ModelFallback`][pydantic_ai.capabilities.ModelFallback]:** the reminder is built once per request, from the instructions as resolved for the first candidate, and every candidate the request falls back to gets that same reminder. An instruction whose text depends on `ctx.model` is repeated with the first candidate's value.

Two `RestateChangedInstructions` on one agent share the default `id` `'restate_changed_instructions'` and combine into one, so a changed instruction is repeated once. The combined one repeats every name either lists, and every instruction when either leaves `names` unset. A `RestateChangedInstructions` passed to a run replaces the agent's.

## Observing reminders

Subscribe to `ReminderFiredEvent` to observe reminders after they are appended. Its `text` is what the model is sent: for an `LLMReminder`'s `GeneratedReminder`, the note and the framed text:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import SystemReminders
from pydantic_ai_harness.system_reminders import Reminder, ReminderFiredEvent

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[SystemReminders(reminders=[Reminder('...', interval=5)])],
)

@agent.on_event(ReminderFiredEvent)
async def record(ctx, event):
    print(event.text)
```

The request counter and per-reminder fire counts live on the run, in a run-scoped [`CapabilityState`](../capabilities/custom.md#per-run-state-isolation), so concurrent runs on the same agent never share fire state. Under [durable execution](../durable_execution/overview.md) the hook that counts them (`before_model_request`) runs in workflow code, so when Temporal, DBOS, or Prefect replays a run, it runs again in the same order over the journaled responses and fires the same reminders.

## Telemetry

An `LLMReminder`'s generation is an agent run named `system_reminders`, traced under the reminded run's instrumentation and `include_content` setting, whether that comes from `Agent.instrument_all()`, `agent.instrument` or an `Instrumentation` capability, and not traced when the run isn't instrumented. Inside a durable engine worker, such as a Temporal activity, the run's capabilities are not available, so the generation follows the worker's own instrumentation, recording content only if the run allowed it. `SystemReminders` adds no spans of its own: see [Observing reminders](#observing-reminders) for `ReminderFiredEvent`. In a [trace](../capabilities/custom.md#reading-a-capabilitys-trace), a plain reminder shows in the `gen_ai.input.messages` of the model request span it fired on, as a system message or, on a model without one, a `<system>` block; with `scope='conversation'`, it shows in every later request's too. An `LLMReminder`'s text is a `<pyai:data kind="system_reminders.generated_reminder">` frame with a note saying the reminder model wrote it, and shows in every later request's.

## Caching

Reminders never go into the leading system prompt or instructions, and the history only ever grows by appending, so it stays eligible for a cache hit. Plain reminders, `GoalReanchor` included, are request-scoped system prompts at the tail of the request, and the only added cost is reading each one once. A `Reminder(scope='conversation')` firing stays in the history and is sent again on every later request, so each copy is read from cache when the prefix before it is cached. The records an `LLMReminder` adds to the history, which every later request sends again, are read from cache when the prefix before them is cached, and paid for in full when it isn't, so keep `LLMReminder`'s `interval` as long as the run allows and turn on caching for your model.

`SystemReminders` doesn't place a cache breakpoint of its own. Turn on caching for your model (for example `anthropic_cache` or `anthropic_cache_messages`, `bedrock_cache_messages`, or `openrouter_cache_messages`), and the breakpoint it places lands before the reminder.

!!! warning "Prompt caching is no longer automatic"
    If you relied on `SystemReminders` for prompt caching, turn it on for your model. Earlier releases placed a cache breakpoint ahead of every reminder, with a `'5m'` TTL by default, so an agent got caching on Anthropic without configuring any. That breakpoint is gone: an agent with no caching configured on its model now pays full price for its prefix on every request.

## Composition

- [Planning](planning.md) shows the plan in its plan tools' results, with a note on it in its instructions, and records it in the history only when it isn't visible any more. Both compose in one agent, and neither places a cache breakpoint.
- Loop detection (detect-and-interrupt with a nudge that stays in history) is [Detect Loops](detect-loops.md). `SystemReminders` is cadence/condition steering, request-scoped by default or [lasting](#lasting-reminders).

The reminder is only added when the last message in the request is a `ModelRequest` and at least one reminder fires, so a turn where nothing fires adds nothing to the request. Provider-resume turns (where the request tail is a suspended `ModelResponse` that is echoed back verbatim) are skipped and do not consume a cadence slot.

## UI history

With a [UI adapter](../ui/overview.md#trust-model-for-client-submitted-messages) in its default `manage_system_prompt='server'` mode, history that goes through the client doesn't keep an `LLMReminder` record: the dump leaves out capability parts, `GeneratedReminderPart` included, so history the client sends back doesn't have them. Plain reminders, `GoalReanchor` included, are request-scoped and left out of the dump altogether, so they're unaffected. A `Reminder(scope='conversation')` is a lasting system prompt, which the dump leaves out in `'server'` mode like any other system prompt: history the client sends back doesn't have its copies, so keep the history on the server for lasting reminders too.

If you use `LLMReminder` with a UI adapter, keep the [message history on the server](../message-history.md) and don't rely on the client's copy.

## Not spec-serializable

`SystemReminders.get_serialization_name()` returns `None`: reminders take arbitrary callables, which cannot be serialized to an [agent spec](../agent-spec.md).

## Further reading

- [Pydantic AI capabilities](../capabilities/overview.md)
- [Request-scoped system prompts](../message-history.md#request-scoped-system-prompts): the core primitive the reminders are built on
- [Anthropic prompt caching](https://docs.claude.com/en/docs/build-with-claude/prompt-caching)
- [Planning](planning.md): another prompt-cache-aware harness capability

## API reference

::: pydantic_ai_harness.system_reminders.SystemReminders

::: pydantic_ai_harness.system_reminders.Reminder

::: pydantic_ai_harness.system_reminders.GoalReanchor

::: pydantic_ai_harness.system_reminders.LLMReminder

::: pydantic_ai_harness.system_reminders.GeneratedReminder

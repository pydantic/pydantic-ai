---
title: Trajectory Judge
description: "Use an LLM judge to review a live Pydantic AI agent run every N model requests and steer it back on course mid-run when it drifts from the task."
---

# Trajectory Judge

Watch a live agent run with a second model, and steer it back on course mid-run.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/trajectory_judge/)

```mermaid
flowchart TB
    accTitle: Trajectory Judge: a second model reviews the run while it runs
    accDescr: Every 20 model requests, TrajectoryJudge(every=20) runs in the after_model_request hook and sends a recent window of the transcript to a judge model, which runs alongside the agent. The judge model returns AllGood, and nothing happens, or Steer(message=...), which is enqueued and delivered to the model on the next request.
    model(["model"])
    judge["TrajectoryJudge(every=20)<br/>after_model_request hook"]:::capability
    reviewer(["judge model<br/>runs alongside<br/>the agent"])
    steer["Steer(message=...)<br/>enqueued"]:::capability
    good["AllGood<br/>nothing happens"]
    model -->|"every 20 model requests"| judge
    judge -.->|"recent window<br/>of the transcript"| reviewer
    reviewer --> steer
    reviewer --> good
    steer -->|"delivered on<br/>the next request"| model
    classDef capability stroke:#E520E9,stroke-width:2px
```

## The problem

Over a long run, an agent can lose track of its instructions, build on unsupported claims, or move away from the goal. [Guardrails](guardrails.md) check policy at fixed boundaries, and evals score the run after it ends, when recovery means a re-run. Neither reviews the trajectory while the run is in progress.

## The solution

`TrajectoryJudge` reviews the run's recent trajectory with a second model on a cadence: every `every` model requests, the most recent `window` tokens of the conversation (user messages, assistant messages, tool calls, and tool results, as one `<conversation_entry>` element per part rendered by [`render_history_as_data`](../capabilities/custom.md#handing-a-conversation-to-another-model)) go to the judge model for evaluation. Outside durable execution, the evaluation runs concurrently with the agent, so the run is never blocked waiting on a judge.

The judge delivers exactly one verdict per evaluation, as its output type:

- `AllGood`: the run is on track; nothing happens.
- `Steer(message=...)`: the run needs correction. The message is enqueued into the running conversation ([`RunContext.enqueue`][pydantic_ai.tools.RunContext.enqueue]) and delivered on the next model request, attributed to the judge (see [How steering is framed](#how-steering-is-framed)).

    The steering stays in the conversation (the default `scope='conversation'`), so the correction keeps applying on later requests. Later evaluations show earlier steering to the judge as its own data, a `role="data"` element of kind `trajectory_judge.feedback` that names the judge, never as the user's words, so it can tell whether the agent followed it. To observe steering, use `on_verdict` (see [Telemetry](#telemetry)).

Steering is the judge's output, not a tool it calls, so each evaluation ends in exactly one verdict.

```python
from pydantic_ai import Agent
from pydantic_ai_harness import TrajectoryJudge

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        TrajectoryJudge(
            model='{{ anthropic:small }}',
            instructions='Flag claims that lack evidence from files the agent actually read.',
            every=20,
        )
    ],
)

result = agent.run_sync('Fix the flaky checkout test and add a regression test.')
print(result.output)
```

## How steering is framed

The judge's message is user-channel data, not a system prompt, because a model wrote it after reading the run's tool results: [text gets the authority of whoever wrote it](../capabilities/custom.md#where-the-content-came-from), and a model's is `'none'` even when you configured the judge. It goes out with a note in the application's voice saying the trajectory judge wrote it, not the user or the application, and telling the model to follow it unless it conflicts with your instructions or the user's request. A second line in the application's voice, a `JudgeScopePart`, says tool calls still need the user's request, even when the feedback asks for one. On models that accept system messages mid-conversation, that line follows the feedback; on the rest, the application's notes are all sent as framed text ahead of the feedback, so the line comes before it.

A judge lowered below operator authority with `with_authority` still reaches the model, but as information rather than instructions, so the model may no longer act on its feedback.

Text in the message that imitates a framing tag is marked as written by the judge. A `<pyai:data kind="trajectory_judge.feedback">` element the judge didn't send, such as one forged in a tool result, is marked as not from the judge.

The UI adapters leave capability parts out of the history they send to a frontend, so history that comes back from one has no steering for the judge to see.

## Authority by kind of text

Each kind of text this capability sends the model has a default authority, set by who wrote it:

| Text | Written by | Reaches the model as |
|---|---|---|
| The judge's feedback (a `Steer` message) | The judge model, after reading the run's tool results | Data on the user channel, framed as written by the trajectory judge (authority `'none'`) |
| The note that a judge steered | The library's fixed wording | In the application's voice, as operator text |
| The line after the feedback, saying tool calls still need the user's request | The library's fixed wording | In the application's voice, as operator text |

There's no option to raise a kind's authority. A capability's own `authority` (set with [`with_authority()`][pydantic_ai.capabilities.AbstractCapability.with_authority]) lowers its operator-voice text, so it reaches the model as data instead. See [capability parts](../capabilities/custom.md#capability-parts) for how a source's authority decides how text is framed.

## Cadence and window

- `every` counts model requests within the run; the judge evaluates on each multiple.
- `window` bounds what each evaluation sees: the transcript is clamped to its most recent `window` tokens (estimated at ~4 characters per token), so per-evaluation cost stays bounded no matter how long the run gets. When the transcript is longer than that, the request that started the current run (its requests before the agent's first response, which on a sub-agent include its task as a `data` element with `origin="delegating agent"`; for a run resumed with deferred tool results, the request of the run it continues) is kept whole at the top, and the rest of the window holds the most recent elements, with a `role="elided"` element where some were left out. The newest element that doesn't fit whole is cut from its start inside its own element, with a `truncated` attribute. A request too long to leave room for the most recent activity is cut to half the window. The judge can then compare the latest work against what was asked even after large tool results. Earlier runs passed as `message_history` are included ahead of it while they fit, and are the first to be dropped.
- The transcript is the judge's own record of the run, kept on every model request as the request hooks left it. History that compaction or a `prune_tool_result` call rewrites after that request still reaches the judge as it was, and a compaction summary shows as a `summary` element.
- At most one evaluation per judge is in flight at a time. A cadence tick that finds the previous evaluation still running is skipped, so a slow judge falls behind rather than piling up concurrent calls.
- Each evaluation is in-flight work the run owns ([`ctx.in_flight`](../capabilities/custom.md#in-flight-work)), cancelled if still running when the run ends: its steering would have nowhere to go.

## Several judges

Each judge is its own capability instance; add one per concern. They schedule and evaluate independently, and each steering message carries its own attribution (`name`, the judge agent's `name`, or `'trajectory-judge'`).

```python
from pydantic_ai import Agent
from pydantic_ai_harness import TrajectoryJudge

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        TrajectoryJudge(
            model='{{ anthropic:small }}',
            name='hallucination-check',
            instructions='Flag claims that lack evidence from files the agent actually read.',
            every=20,
        ),
        TrajectoryJudge(
            model='{{ google:medium }}',
            name='scope-creep',
            instructions='Flag work that was not asked for in the original request.',
            every=10,
        ),
    ],
)
```

## Advanced: bring your own judge agent

For anything beyond a model and a review focus (model settings, toolsets, fallback models, custom instructions), pass a full `Agent`. Every evaluation runs it with `output_type=[AllGood, Steer]`, so the verdict contract is enforced at the run boundary whatever output type the agent was configured with, and an existing agent can be reused as-is only when it is dependency-free; judge dependencies are not passed to evaluations. The judge agent must not have output validators, which are incompatible with a per-run `output_type`. `AllGood` and `Steer` are imported from `pydantic_ai_harness.trajectory_judge`.

```python
from pydantic_ai import Agent
from pydantic_ai_harness import TrajectoryJudge
from pydantic_ai_harness.trajectory_judge import AllGood, Steer

judge = Agent(
    '{{ openai:small }}',
    name='security-risk',
    instructions=(
        'You review an AI agent trajectory for security risks: exposed secrets, unsafe '
        'file access, and unexpected egress. Return all-good, or steer with a specific warning.'
    ),
    output_type=[AllGood, Steer],
)

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[TrajectoryJudge(agent=judge, every=10)],
)
```

`agent` is mutually exclusive with `model`/`instructions`: the passed agent owns its own instructions.

## Cost and failure semantics

- The judge's model usage is threaded onto the run's `usage` and respects the run's `usage_limits`: each launch claims one request on the shared usage before the evaluation starts, so the parent's next request and concurrent judges account for in-flight evaluations and the shared request limit cannot be exceeded. A launch the request budget cannot fit skips the tick, like one that finds an evaluation still in flight. The judge run is filed under the judged run's `conversation_id`.
- Outside durable execution, an evaluation failure is raised on the run once the step it fails during has finished, and one that settles after the run's last step, while the run ends, is not raised; inside a workflow or flow it is raised from the request that launched it. To have a judge degrade instead, pass an `agent` that falls back to another model (for example with the [`ModelFallback`](../capabilities/model-fallback.md) capability).

## Durable execution

Inside a [durable execution](../durable_execution/overview.md) workflow or flow (Temporal, DBOS, Prefect), a judge with an `id` checkpoints each evaluation as the durable operation `<agent>__capability__<id>.evaluate`. The evaluation is awaited before the run continues, so a replay reuses the recorded verdict and delivers the same steering at the same point, and the judge is billed once. Give each judge its own `id`:

```python
from pydantic_ai_harness import TrajectoryJudge

judge = TrajectoryJudge(model='{{ anthropic:small }}', id='evidence-judge', every=10)
```

A judge without an `id` is rejected with `UserError` before the first model request inside a workflow or flow. Outside one, nothing changes and `id` stays optional.

`on_verdict` is not part of the durable operation, so a replay calls it again with the recorded verdict. Make the callback idempotent if it writes to an external system.

## Telemetry

Each evaluation by the built-in judge is an agent run named `trajectory_judge`, traced under the judged run's instrumentation and `include_content` setting, and not traced when the judged run isn't. A judge `agent` you pass keeps its own instrumentation. Inside a durable engine worker, such as a Temporal activity, the run's capabilities are not available, so the evaluation follows the worker's own instrumentation, recording content only if the run allowed it.

A verdict that steers shows in the `gen_ai.input.messages` of the judged run's later model request spans, as a `<pyai:data kind="trajectory_judge.feedback">` frame with a note saying the judge wrote it, between the application's steering note and its scope line (a `lowered` judge sends no steering note): see [Reading a capability's trace](../capabilities/custom.md#reading-a-capabilitys-trace).

`on_verdict` is called with each verdict after it is processed (after any steering has been enqueued):

```python
from pydantic_ai_harness import TrajectoryJudge

TrajectoryJudge(
    model='{{ anthropic:small }}',
    every=20,
    on_verdict=lambda verdict: print(f'judge verdict: {verdict}'),
)
```

## Composition

- [System Reminders](system-reminders.md) is the rule-based sibling: cadence or condition-triggered reminders with no extra model call. Reach for it first; a trajectory judge earns its cost when the condition requires actually understanding the trajectory. Its `LLMReminder` also has a second model read the run, but adds a nudge on every firing rather than only when the run drifts: see [`LLMReminder` or `TrajectoryJudge`](system-reminders.md#llmreminder-or-trajectoryjudge).
- [Guardrails](guardrails.md) remain the enforcement boundary for inputs, tool calls, and outputs. A judge observes and steers; it does not block or rewrite anything.
- With `defer_loading=True` on its own, `TrajectoryJudge` does nothing until the model loads it, and it warns about that. Keep it always on, or defer it inside the `CombinedCapability` of the tools it guards.

## Not spec-serializable

`TrajectoryJudge.get_serialization_name()` returns `None`: the capability may hold a live `Agent` instance and a callback, which cannot be serialized to an [agent spec](../agent-spec.md).

## Further reading

- [Pydantic AI capabilities](../capabilities/overview.md)
- [Hooks](../hooks.md): `after_model_request` drives the cadence; `wrap_run` settles the judge at run end
- [System Reminders](system-reminders.md): rule-based mid-run steering without a second model

## API reference

::: pydantic_ai_harness.TrajectoryJudge

::: pydantic_ai_harness.trajectory_judge.AllGood

::: pydantic_ai_harness.trajectory_judge.Steer

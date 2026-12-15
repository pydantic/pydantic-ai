# Dynamic Workflow

Coordinate sub-agents in parallel, chain their results, or retry them in one tool call. Use
`DynamicWorkflow` when this coordination can run as Python rather than needing the orchestrator's
judgment after each step. On success, intermediate results stay out of the orchestrator's context
unless the script returns or prints them.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/dynamic_workflow/)

```mermaid
flowchart LR
    accTitle: Dynamic Workflow: coordinate sub-agents with one script
    accDescr: The orchestrator model calls run_workflow with one Python script, and DynamicWorkflow runs it in the Monty sandbox. The script starts two reviewer sub-agent runs in parallel, one for auth.py and one for parser.py, and their two reports stay in the sandbox. It passes both reports to a summarizer run and returns only the summary to the orchestrator model.
    model(["orchestrator model"])
    cap["DynamicWorkflow()<br/>Monty sandbox<br/>reports stay here"]:::capability
    reviewers["reviewer x 2<br/>auth.py, parser.py<br/>in parallel"]:::external
    summarizer["summarizer"]:::external

    model -->|"run_workflow,<br/>one script"| cap
    cap -->|"two tasks"| reviewers
    reviewers -->|"two reports"| cap
    cap -->|"both reports"| summarizer
    summarizer -->|"summary"| cap
    cap -->|"summary only"| model

    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## The idea

`DynamicWorkflow` gives the orchestrator one tool, `run_workflow`. The model writes a Python script
that runs in the [Monty](https://github.com/pydantic/monty) sandbox, with each named sub-agent
available as an async function. Like [Code Mode](../code_mode/README.md), it replaces repeated tool
calls with code; unlike Code Mode, it calls whole agents rather than individual tools.

## How this relates to Sub-agents

Use [`SubAgents`](../sub_agents/README.md) for occasional delegations or when the parent needs to
judge each result before continuing. Use `DynamicWorkflow` for scripted fan-out, chaining, voting,
or retries. You can switch between them without changing the underlying agents. Start with
`SubAgents` if you are unsure.

The controls they share cover the same ground at different levels. `DynamicWorkflow` budgets the
whole catalog because one script fans out over it; `SubAgents` budgets each delegate because the
parent picks one per call:

| Control | `DynamicWorkflow` | `SubAgents` |
|---|---|---|
| Retries of the parent's tool | `max_retries`, like other script tools such as `CodeMode` | `tool_retries` |
| Number of sub-agent runs | `max_agent_calls`, across the catalog | `SubAgent.max_calls`, per delegate |
| Usage limits of one sub-agent run | `sub_agent_usage_limits`, for every run | `SubAgent.usage_limits`, per delegate |
| Shared usage accounting | `forward_usage` | `forward_usage` |
| Sub-agent model | `inherit_model`, for every run | the `models` menu and `SubAgent.models` |

## Install

The script runs inside the [Monty](https://github.com/pydantic/monty) sandbox, so install the extra:

uv:

```bash
uv add "pydantic-ai-harness[dynamic-workflow]"
```

pip:

```bash
pip install "pydantic-ai-harness[dynamic-workflow]"
```

## Your first workflow

Two sub-agents, one orchestrator:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import DynamicWorkflow

reviewer = Agent('openai:gpt-5', name='reviewer', description='Reviews code for bugs.')
summarizer = Agent('openai:gpt-5', name='summarizer', description='Summarizes findings.')

orchestrator = Agent(
    'openai:gpt-5',
    capabilities=[DynamicWorkflow(agents=[reviewer, summarizer])],
)
```

Each agent's `name` becomes its sandbox function name and must be a valid Python identifier. Its
`description` tells the model when to call it.

## What the model does with it

The model can review two files concurrently, then summarize both reports:

```python
import asyncio

reports = await asyncio.gather(
    reviewer(task='Review auth.py for bugs:\n<file contents>'),
    reviewer(task='Review parser.py for bugs:\n<file contents>'),
)
await summarizer(task='Summarize these review findings:\n' + '\n\n'.join(reports))
```

Call sub-agents with `await` and a keyword-only `task`. `asyncio.gather` runs calls concurrently
(except in the cases under [Running under other durable engines](#running-under-other-durable-engines));
the last expression supplies the tool result.

Each call is an isolated `Agent.run` with its own model loop, history, tools, and output.
Include all required context in `task`: calls do not remember earlier runs. Each run costs tokens;
use the [budgets below](#keeping-it-safe-budgets) to limit usage.

## Sub-agents can return structured data

A sub-agent returns whatever its `output_type` produces. The default is a string, but give a
sub-agent a Pydantic model and the script receives a `dict`:

```python
from pydantic import BaseModel


class Score(BaseModel):
    value: int
    reason: str


critic = Agent('openai:gpt-5', name='critic', description='Scores an answer 0-10.', output_type=Score)
```

Inside the script, the model reads the fields by subscript, the way you read a JSON object:

```python
result = await critic(task='Score this answer: ...')
result['value']  # not result.value
```

The catalog the model sees renders each output type as a `TypedDict`, so it knows the fields and
reads them by subscript on its own.

Sub-agent runs cannot pause for [tool
approval](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/) or a [pending model
response](https://pydantic.dev/docs/ai/core-concepts/batch/#ending-a-run-while-it-waits). The
catalog omits `DeferredToolRequests` and `PendingModelResponse`; a sub-agent run that ends with
either raises `RuntimeError` in the script. Pending requests are cancelled best effort; a batch is
cancelled only when no other request in it is waiting.

### Choosing the shape per call

A sub-agent wrapped in `WorkflowAgent(agent, allow_output_schema=True)` lets the script choose the
shape of a single call's result: pass `output_schema`, a JSON schema with `"type": "object"`, and
that call returns a `dict` in that shape instead of the sub-agent's own output. This lets the
orchestrating model define the format a later step consumes:

```python
finding = await researcher(task="Who first described the effect?", output_schema={
    "type": "object",
    "properties": {"claim": {"type": "string"}, "source_url": {"type": "string"}},
    "required": ["claim", "source_url"],
})
finding["source_url"]
```

The schema replaces the sub-agent's `output_type` for that run, as
[`StructuredDict(schema, validate=True)`](https://pydantic.dev/docs/ai/core-concepts/output/#structured-dict):
it is sent to the model as the output tool's schema, and an output that does not match it goes back
to the sub-agent's model as a retry, within the sub-agent's output retry budget. The sub-agent's own
output type, and any validation it does, is bypassed for that call, which is why it is opt-in per
sub-agent. The `dynamic-workflow` extra installs `jsonschema`, which the validation uses.

The schema is model output that is processed on the host, so nested objects are written inline and
it can use only the keywords `type`, `properties`, `required`, `additionalProperties`, `items`,
`enum`, `const`, `anyOf`, `allOf`, `oneOf`, the numeric, length, item and property bounds
(`minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`, `minLength`,
`maxLength`, `minItems`, `maxItems`, `minProperties`, `maxProperties`), and the annotations
`format`, `title`, `description`, `default` and `examples`. A schema that is not an object schema,
that uses any other keyword (such as `$ref`, `$defs`, `pattern` or `uniqueItems`), that holds more
than 1,000 values, exceeds 64,000 bytes, nests more than 32 levels deep, has more than 16 `anyOf`,
`allOf` and `oneOf` options in total, has more than 64 `enum` entries in total, or has more than 64
`properties`/`required` entries under `items`, fails the call before it counts against
`max_agent_calls` (up to 8 rejected schemas per `run_workflow` call; on the 9th, further
`output_schema` calls in that script raise `RuntimeError` and end the call with an error result
without spending `max_agent_calls`). A sub-agent with
[output validators](https://pydantic.dev/docs/ai/core-concepts/output/#output-validator-functions)
cannot take a per-run output type, so a call to it with `output_schema` raises a `RuntimeError` in
the script.

## A complete, runnable example

This orchestrator drafts three candidate answers in parallel, scores each one, picks the winner,
and refines it, all in a single tool call.

You need an Anthropic key and the `anthropic` package:

```bash
export ANTHROPIC_API_KEY=sk-...
uv run --with 'pydantic-ai-harness[dynamic-workflow]' --with anthropic --with logfire python wf.py
```

```python
# wf.py
import asyncio

import logfire
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.usage import UsageLimits

from pydantic_ai_harness import DynamicWorkflow

# With Logfire configured, the trace shows the orchestrator turn, the run_workflow call (including
# the exact script the model wrote), and every sub-agent run nested underneath it.
logfire.configure(send_to_logfire='if-token-present', service_name='dynamic-workflow')
logfire.instrument_pydantic_ai()

MODEL = 'anthropic:claude-sonnet-4-6'  # or 'anthropic:claude-opus-4-8'


class Score(BaseModel):
    value: int  # 0-10
    reason: str


drafter = Agent(
    MODEL,
    name='drafter',
    description='Writes one candidate answer to a task.',
    instructions='Write one concise candidate answer to the task.',
)
critic = Agent(
    MODEL,
    name='critic',
    description='Scores a candidate answer 0-10, returns {value, reason}.',
    output_type=Score,
    instructions='Score the candidate 0-10 with a one-line reason.',
)
editor = Agent(
    MODEL,
    name='editor',
    description='Improves an answer given a critique.',
    instructions='Improve the given answer using the critique. Return only the answer.',
)

orchestrator = Agent(
    MODEL,
    instructions=(
        'Use run_workflow to: draft 3 candidate answers in parallel, score each with the critic, '
        'pick the highest-scoring one, then have the editor refine it using that critique. '
        'Return the refined answer.'
    ),
    capabilities=[DynamicWorkflow(agents=[drafter, critic, editor])],
)


async def main() -> None:
    result = await orchestrator.run(
        'Explain, for a new hire, why our service uses idempotency keys on payment requests.',
        usage_limits=UsageLimits(request_limit=20),
    )
    logfire.info('done', answer=result.output, requests=result.usage.requests)


asyncio.run(main())
```

Given just those three sub-agents and the instructions, the model writes and runs a script along
these lines:

```python
import asyncio

# 1. Draft three candidates at the same time.
drafts = await asyncio.gather(
    drafter(task='explain idempotency keys on payments'),
    drafter(task='explain idempotency keys on payments'),
    drafter(task='explain idempotency keys on payments'),
)
# 2. Score each one. Structured output arrives as {"value": int, "reason": str}.
scores = await asyncio.gather(*[critic(task='Score this answer:\n' + d) for d in drafts])
# 3. Pick the winner and refine it, all in plain Python, no extra model turns.
best = max(range(len(drafts)), key=lambda i: scores[i]['value'])
await editor(task='Answer:\n' + drafts[best] + '\n\nCritique:\n' + scores[best]['reason'])
```

The three drafts, the three scores, and the selection logic never pass through the orchestrator's
context: the model issues one tool call and gets back one answer.

> **Tip**
>
> The [Logfire](https://pydantic.dev/logfire) trace is the best way to see what a workflow did.
> Each sub-agent run appears nested under the `run_workflow` span, and the span carries the exact
> `code` argument the model wrote, so you can read the script it actually ran. To watch sub-agent
> runs inside the one tool call, set `event_stream_handler` on each sub-agent `Agent`.

## How results come back

The value of the script's last expression becomes the tool result. The model does not `print()` it.

> **Info: the precise return shape**
>
> | Sub-agent `output_type` | Value inside the script |
> | --- | --- |
> | `str` (the default) | the string |
> | a Pydantic model | a `dict`, read as `r['field']` |
> | list or scalar | the list or scalar |
>
> The final tool result is shaped as follows:
>
> | The script... | The model receives |
> | --- | --- |
> | ends in a value, no print | that value directly (or `{}` if it is `None`) |
> | prints and ends in a value | `{"output": "<printed text>", "result": <value>}` |
> | prints and ends in `None` | `{"output": "<printed text>"}` |
>
> `print()` is for debug logging. It stringifies, so it is the wrong tool for returning structured
> data. Let the last expression carry the real result.

## Choosing sub-agent models

By default, each sub-agent uses the model it was constructed with. Set `inherit_model=True` when the
host passes a per-run model override to the parent agent, for example from a `/model` command, and
every sub-agent dispatch should follow that resolved parent model. Leave it `False` when a sub-agent
is deliberately pinned to a different model.

## Keeping it safe: budgets

A sub-agent is non-deterministic, costs tokens, and can fan out into more sub-agents.
`DynamicWorkflow` gives you a hard count ceiling, token budgets, and a guard against runaway sandbox
scripts.

### `max_agent_calls`: an exact count

```python
DynamicWorkflow(agents=[...], max_agent_calls=50)  # 50 is the default
```

A hard, host-enforced ceiling on the number of sub-agent runs in one parent run. It is one budget
shared across every `run_workflow` call in that run, not a per-script allowance, and it holds
exactly even when the script fans out with `asyncio.gather`. When the budget runs out, the workflow
stops calling sub-agents and returns a terminal result that tells the model to conclude with what it
has. That result includes bounded previews of up to the 20 most recent completed sub-agent results.

> **Note**
>
> `max_agent_calls` is the only knob that bounds the number of runs exactly. The token-based limits
> below are budgets, not exact ceilings.

### `sub_agent_usage_limits` and `forward_usage`: bounding cost

`sub_agent_usage_limits` is a `UsageLimits` applied to each sub-agent run. How tight a ceiling it
gives depends on `forward_usage`, which controls whether the whole tree shares one usage counter:

| `forward_usage` | Counter | What the limit means |
| --- | --- | --- |
| `True` (default) | the parent's `usage` is shared across the tree | a tree-wide cap, checked against the shared counter. Under concurrent fan-out it is best-effort: several sub-agents can pass the check before any of them adds to the count. |
| `False` | each sub-agent run counts on its own | per-run limits. A per-run `total_tokens_limit` of `T` with `max_agent_calls` of `N` bounds the tree to roughly `N * T` tokens. |

Without `sub_agent_usage_limits`, sub-agents sharing the counter (`forward_usage=True`) run under
the `usage_limits` you pass to the parent `run()`, so the parent's budget bounds the whole tree. With
`forward_usage=False` they fall back to Pydantic AI's default `request_limit` of 50 per run. For an
exact ceiling on the number of runs, use `max_agent_calls`.

### `resource_limits`: guarding the script itself

These limits guard the orchestration script's own memory, not the sub-agents it calls. The default
backstop is 256 MB with no time limit. Printed output is collected separately with Monty's 10 MiB
default cap.

```python
DynamicWorkflow(agents=[...], resource_limits={'max_duration_seconds': 30})
```

`max_duration_seconds` counts sandbox execution time, excluding waits for sub-agents. There is no
default duration cap. A CPU-bound loop that never awaits is not stopped by sub-agent budgets. Set
`max_duration_seconds` to stop such loops, except in Temporal workflow code (see below). A partial
limits dict overrides only the named caps. Pass `'unlimited'` to remove sandbox resource limits; the
separate 10 MiB print cap remains. `max_duration_secs` is the deprecated name of
`max_duration_seconds` and still works, with a warning.

### Workflows do not nest

A sub-agent cannot start its own workflow. A sub-agent that has the `DynamicWorkflow` capability is
not offered `run_workflow` while it runs inside a workflow.

> **Tip**
>
> Do not give the sub-agents in your catalog the `DynamicWorkflow` capability. They are the leaves
> of the orchestration, not orchestrators.

## Renaming a sub-agent: `WorkflowAgent`

By default, a sub-agent shows up in the script under its own `name` and `description`. To give it a
different name or description for one workflow without editing the agent itself, wrap it in a
`WorkflowAgent`:

```python
from pydantic_ai_harness.dynamic_workflow import WorkflowAgent

DynamicWorkflow(
    agents=[
        WorkflowAgent(
            reviewer,
            name='check',
            description='Checks one code change and returns actionable review findings.',
        ),
    ],
)
```

Now the model calls `check(task=...)` instead of `reviewer(task=...)`. Passing a bare agent is just
shorthand for wrapping it in a `WorkflowAgent` with no overrides.

## Adding sub-agents while a run is going: `reveal()`

The catalog is fixed when a run starts, which keeps it in the prompt-cache prefix across turns. To
make a new sub-agent available during a run (say once a fixer agent has been provisioned), keep a
reference to the `DynamicWorkflow` instance and call `reveal()`:

```python
workflow = DynamicWorkflow(agents=[reviewer])
orchestrator = Agent('openai:gpt-5', capabilities=[workflow])

# later, from the host or from another tool:
workflow.reveal(fixer)
```

The new agent becomes callable on the next step, announced by an `AgentRevealPart` (a capability
part whose `agent_name` field names the sub-agent) containing its signature. The tool description
stays fixed to preserve the prompt-cache prefix. If compaction or a history processor removes the
announcement, it is sent again.

`reveal()` is append-only. Missing names, invalid identifiers, reserved keywords, and collisions
raise `UserError` immediately.

When one `DynamicWorkflow` instance is shared across concurrent runs, `reveal()` reaches every
in-flight run and joins the baseline for later runs.

## Loading it only when needed: `defer_loading`

`DynamicWorkflow` carries a fair amount of instruction text, and most turns do not need it. Keep it
collapsed to a one-line entry until the model loads it:

```python
DynamicWorkflow(
    agents=[reviewer, summarizer],
    id='workflow',
    defer_loading=True,
)
```

`defer_loading=True` needs a stable `id`. See
[on-demand capabilities](https://pydantic.dev/docs/ai/capabilities/on-demand/)
for the full picture.

## What runs in the sandbox

The script runs in Monty, a subset of Python:

- No third-party libraries.
- Importable standard-library modules include `sys`, `typing`, `asyncio`, `math`, `json`, `re`,
  `unicodedata`, `datetime`, `time`, and `random`. Import what you use. There is no filesystem
  or environment access.
- No clock or randomness: `datetime.datetime.now()`, `datetime.date.today()`, `time.time()`, and
  unseeded `random` fail. `time.sleep` and `asyncio.sleep` really wait; with `max_duration_seconds` set,
  a script may sleep for at most that long in total.
- `asyncio.gather(...)` takes positional awaitables but no keyword arguments, including
  `return_exceptions=True`. It runs sub-agents and `asyncio.sleep` calls concurrently, except in the
  cases under [Running under other durable engines](#running-under-other-durable-engines). Other task
  creation and wait APIs are unavailable.

Before a script runs, it is statically type-checked against the sub-agent signatures. An ordinary,
statically provable mistake such as a misspelled function, a positional `task`, or a wrong-typed
argument costs one retry but no sub-agent budget or sandbox execution. Values typed as `Any` can
reach runtime validation; they are still rejected before a sub-agent runs.

> **Warning: an uncaught error aborts the whole script**
>
> A failed sub-agent call raises `RuntimeError` in the script. The script can catch it with
> `try`/`except RuntimeError`; an uncaught failure aborts the whole script and the model retries it.
> If a script does fail after some sub-agents already finished, the retry prompt lists bounded
> previews of up to the 20 most recent completed results. The model can reuse an untruncated preview
> as a plain value instead of paying for the same call again.

## Remote workers

Set `monty_sandbox` to a Monty server's root URL to run the orchestration script on a remote worker
instead of a local subprocess:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import DynamicWorkflow

reviewer = Agent('openai:gpt-5', name='reviewer', description='Reviews code for bugs.')
workflow = DynamicWorkflow(agents=[reviewer], monty_sandbox='https://sandbox.example.com')
```

It takes the same values as [Code Mode's `monty_sandbox`](../code_mode/README.md#remote-workers). A
URL with a path, query, or fragment, or a pool passed instead of a function, raises a `UserError`
when `DynamicWorkflow` is built. A URL connects without a key. To send credentials or set other pool
options, pass a sync or async function returning a `pydantic_monty.AsyncMontyRemote`, such as
`logfire.agent_sandboxes` for Logfire Agent Sandboxes:

```python {test="skip"}
import logfire

from pydantic_ai import Agent
from pydantic_ai_harness import DynamicWorkflow

logfire.configure()

reviewer = Agent('openai:gpt-5', name='reviewer', description='Reviews code for bugs.')
workflow = DynamicWorkflow(agents=[reviewer], monty_sandbox=logfire.agent_sandboxes)
```

The function is called for each `run_workflow` call, and each script gets a new session. A URL's
pool has a per-turn transport deadline of `max_duration_seconds` plus 10 seconds, or none when no
duration is set; a function's pool uses its own `request_timeout` (10 seconds by default). Time
spent waiting for sub-agents counts toward neither.

Only the script moves to the worker. Sub-agents and `print` output stay in your process. Use
`https://` unless the network is trusted: the connection carries the script, its sub-agent
arguments, and their results.

Pool creation, connection, and session checkout errors propagate to the code calling the agent,
since the model can't fix sandbox configuration. A worker crash or lost connection ends the script
and becomes a model retry that lists the completed sub-agent results; the original exception stays
the retry's cause. Any other host error, such as a `call_scheduler` whose `flush` raises, also
propagates to your code, so its text never reaches the model. A time limit, including a
pool's `request_timeout` and a remote `turn_timeout`, asks the model to make the script do less
work.

Under Temporal the script runs in workflow code, so the worker must be reachable whenever the
workflow replays.

## Running inside a Temporal workflow

Attach `TemporalDurability` to the orchestrating agent alongside `DynamicWorkflow`, and to each
sub-agent whose model requests should run as activities, then register every agent with its own
`AgentPlugin`. The script runs in workflow code, like [Code Mode's `run_code`](../code_mode/README.md#temporal-durability),
and is re-executed during replay against the recorded sub-agent results.
As in Code Mode, `max_duration_seconds` doesn't apply there: a limit that fired on the run but not on
replay would make the replay silently take another path, since Temporal matches recorded activities by
type, not input. The cost: a script that never yields can hold the worker, and only Temporal's
deadlock detector flags it, failing the workflow task after 2 seconds.

`DynamicWorkflow` doesn't support `AzureDurableTaskDurability` yet: the script would run in
orchestrator code, where nothing stops one that computes forever, so `run_workflow` raises
`UserError` there ([#14974](https://github.com/pydantic/pydantic-ai/issues/14974)).

## Running under other durable engines

Inside a DBOS workflow, each call to a sub-agent that carries `DBOSDurability` runs in a
[workflow of its own](https://ai.pydantic.dev/durable_execution/dbos/#parallel-tool-execution), so concurrent calls' steps
recover apart. The same goes for `AbsurdDurability` and `PGTaskDurability`, whose steps are named
after each call. That takes the orchestrator carrying the same durability: when it doesn't, or in a
DBOS workflow recorded before units existed, calls to those sub-agents run one at a time, and the
`call_scheduler` factory isn't called. A sub-agent that carries `DBOSDurability` checkpoints its model
requests, MCP tool calls, and tools decorated with `@DBOS.step`, DBOS checks the roles those
`@DBOS.step` tools require, and recovery runs on from its last checkpoint. Its other function tools run
again on recovery, so put side effects in `@DBOS.step` tools. A sub-agent without `DBOSDurability`
keeps no checkpoints, so recovery runs its model requests again.

When sub-agents carry `AWSLambdaDurability`, the calls a script makes before it next waits run as
branches of one Lambda `parallel` operation, so they still run concurrently and each keeps its own
checkpoints. Recovery returns each finished branch's recorded output and resumes an unfinished one
from its checkpoints.

Hatchet also identifies a durable task's child tasks by the order they start, and has no units, so
inside a Hatchet durable task, calls to sub-agents that carry `HatchetDurability` run one at a time,
and the `call_scheduler` factory isn't called.

Under other engines, sub-agents run concurrently.

### Scheduling sub-agent calls

`call_scheduler` decides when the script's sub-agent calls start. It is called with the run
context once per `run_workflow` call, and returns a `WorkflowCallScheduler`. Each call reaches its
`run` as a `WorkflowCall` carrying the sub-agent's `agent_name`, and starts when `run` awaits
`call.start()`. Its `flush` is awaited each time the script waits on its calls, once every call
made before the wait has reached `run`. A durable engine integration can use this to register
every call of a batch, in the order the script made them, before any of them starts:

```python
import asyncio

from pydantic_ai import Agent, RunContext
from pydantic_ai_harness.dynamic_workflow import DynamicWorkflow, WorkflowCall


class StartTogether:
    def __init__(self) -> None:
        self._held: list[asyncio.Future[None]] = []

    async def run(self, call: WorkflowCall) -> object:
        held = asyncio.get_running_loop().create_future()
        self._held.append(held)  # register `call.agent_name` with the engine here
        await held
        return await call.start()

    async def flush(self) -> None:
        for held in self._held:
            held.set_result(None)
        self._held.clear()


def start_together(ctx: RunContext[None]) -> StartTogether:
    return StartTogether()


reviewer = Agent('openai:gpt-5', name='reviewer', description='Reviews code for bugs.')
workflow = DynamicWorkflow(agents=[reviewer], call_scheduler=start_together)
```

A call only completes after `run` awaits its `call.start()`, so a scheduler that holds calls back
has to release them in `flush`. Under `AWSLambdaDurability`, the calls that have started when
`flush` returns run as one `parallel` operation, so a released call has to await `call.start()`
without suspending first: one that waits on something else first, such as a concurrency limit,
misses the operation and the script waits on it indefinitely. An exception that `run` raises
itself reaches the script as a `RuntimeError` naming only its type.
Under `DBOSDurability`, `AbsurdDurability` or `PGTaskDurability`, each call is named in the order the scheduler
starts it, so a scheduler has to start calls in the same order on every execution of the workflow.

## Observability

### Span attributes

When the run is instrumented, each `run_workflow` call records how its script ended on the call's
`execute_tool run_workflow` span. It opens no span of its own: the tool call and each sub-agent run
are already spanned.

| Attribute | Value |
|---|---|
| `pydantic_ai.dynamic_workflow.budget_exhausted` | whether this call hit `max_agent_calls`, set on every call. A script that hits it ends with the terminal budget result even if it catches the error |
| `pydantic_ai.dynamic_workflow.error_kind` | set when the script failed, naming what ended it: `type_check` (a diagnostic from the type check every script gets, including a syntax error), `runtime` (an uncaught exception, including a failed sub-agent or the budget refusal), `resource_limit`, `crashed` (the sandbox worker died), `disconnected` (a remote worker's stream ended), or `panic` (Monty aborted inside the sandbox). `syntax` is a backstop for a parse error the type check let through |
| `pydantic_ai.dynamic_workflow.limit` | with `resource_limit`, the Monty sandbox limit that stopped the script: `max_duration_seconds`, `max_memory`, `max_suspensions` (Monty's own cap on host interactions), or `max_recursion_depth` (Monty's recursion cap). A worker stopped by the pool's watchdog or a remote turn deadline is `crashed` or `disconnected` |

A script that fails after exhausting the budget records both its `error_kind` and
`budget_exhausted=true`, so a query on the budget alone finds every call that ran out. The script,
the error message and the traceback stay out of these attributes. The limit is read from Monty's
error the same way [Code Mode](../code_mode/README.md#span-attributes) reads it.

## API

```python
DynamicWorkflow(  # all parameters are keyword-only
    agents=[...],  # Sequence[AbstractAgent | WorkflowAgent], required
    tool_name='run_workflow',
    max_agent_calls=50,
    max_retries=3,
    forward_usage=True,
    inherit_model=False,  # True -> sub-agents run with the parent run's resolved model
    sub_agent_usage_limits=None,  # UsageLimits per sub-agent run; None -> parent run's limits when forwarding usage
    resource_limits=None,  # None -> 256 MB, no time cap; a dict overrides only named caps; 'unlimited' -> limits off
    call_scheduler=None,  # (RunContext) -> WorkflowCallScheduler; None starts each call when made
    monty_sandbox=None,  # server URL or () -> AsyncMontyRemote; None runs scripts locally
    id=None,  # required when defer_loading=True
    description=None,  # one-line catalog entry shown while deferred
    defer_loading=False,
)

workflow.reveal(agent)  # AbstractAgent | WorkflowAgent; validates before appending

WorkflowAgent(
    agent,  # AbstractAgent, required, positional
    name=None,  # sandbox function name; falls back to agent.name
    description=None,  # function docstring; None falls back to agent.description, '' hides it
    allow_output_schema=False,  # let the script pass output_schema to replace the output type per call
)
```

## Further reading

- [Code Mode](../code_mode/README.md), the same sandbox, calling the agent's own tools instead of
  sub-agents.
- [SubAgents](../sub_agents/README.md), one-delegation-per-tool-call sub-agents, without the
  scripted choreography.
- [Tool use via code](https://www.anthropic.com/engineering/code-execution-with-mcp) (Anthropic),
  the mechanism this applies to sub-agents.
- [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents)
  (Anthropic), the orchestration patterns a script can express.
- [Rewriting Bun in Rust](https://bun.com/blog/bun-in-rust) (Bun), the same pattern at scale: Jarred
  Sumner's port of Bun from Zig to Rust with Claude Code dynamic workflows.
- [Capabilities](https://pydantic.dev/docs/ai/capabilities/overview/) and
  [on-demand capabilities](https://pydantic.dev/docs/ai/capabilities/on-demand/).
- [Monty](https://github.com/pydantic/monty), the sandbox.

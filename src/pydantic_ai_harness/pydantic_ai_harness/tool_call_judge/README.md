
# Tool Call Judge

Ask a second model whether a tool call may run, and stop it before the tool function executes.

> [!NOTE]
[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/tool_call_judge/)

> [!TIP]
> **Approval Reviewer or Tool Call Judge?** Both ask a second model one yes/no question about a tool call, but give it opposite powers. Use Tool Call Judge when you want a model to say no: its `yes` blocks a call, whether or not a person is watching. Use [Approval Reviewer](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/approval_reviewer/) when you want a model to say yes on a person's behalf: it reviews only calls that already need approval, its `no` approves the call, and everything else still goes to the person. A judge cannot do the second job, because it runs when a call executes, after the person has already approved it.

```mermaid
flowchart TB
    accTitle: Tool Call Judge: a second model can stop a tool call
    accDescr: The model's tool call, with validated args, goes to the before_tool_execute hook of the ToolCallJudge capability. The hook asks a judge model one risk question. On no, your tool runs the function, and on yes, or on unsure with on_uncertain='block', the call is blocked and the model gets denial_message.
    model(["model"])
    judge["ToolCallJudge()<br/>before_tool_execute<br/>hook"]:::capability
    second(["judge model"])
    tool["your tool<br/>runs the function"]
    blocked["blocked: the model gets<br/>denial_message"]:::blocked
    model -->|"tool call,<br/>validated args"| judge
    judge <-->|"one risk<br/>question"| second
    judge -->|"no"| tool
    judge -.-x|"yes, or unsure with<br/>on_uncertain='block'"| blocked
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## The problem

Some tool calls are fine and some are not, and which is which depends on the arguments rather than the tool. `run_shell` is not dangerous; `run_shell(command='rm -rf /')` is. Allowlists and argument validation catch the shapes you anticipated. [Human approval](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/) catches everything, but needs a person on the other end, which a scheduled or long-running agent does not have.

## The solution

`ToolCallJudge` puts a second model in front of selected tool calls. You give it one risk question; for each selected call it answers `yes`, `no`, or `unsure`. A `yes` blocks the call, a `no` lets it run, and `unsure` follows `on_uncertain`.

The judge runs after the arguments are validated and before the tool function does, so it sees the values the tool would actually receive, and a blocked call leaves no side effects to undo.

For the models in this example, install their provider extra and set an API key:

uv:

```bash
uv add pydantic-ai-harness "pydantic-ai-slim[anthropic]"
```

pip:

```bash
pip install pydantic-ai-harness "pydantic-ai-slim[anthropic]"
```

```bash
export ANTHROPIC_API_KEY='your-anthropic-api-key'
```

```python
from pydantic_ai import Agent
from pydantic_ai_harness.tool_call_judge import ToolCallJudge

judge = ToolCallJudge(
    'anthropic:claude-haiku-5-5',
    tools=['delete_file'],
    question='Would running this destroy data, spend money, or leak secrets?',
)
agent = Agent('anthropic:claude-fable-5-2', capabilities=[judge])


@agent.tool_plain
def delete_file(path: str) -> str:
    # Keep the example non-destructive. A real tool enforces its own controls here.
    return f'Deletion requested for {path}'


result = agent.run_sync('Delete ./old-report.txt')
print(result.output)
#> ...
```

A blocked call is not an error. The model receives `denial_message` in place of the tool's result and carries on, so the run continues without the call. The judge's own output is only the verdict, so no text the judge model wrote reaches the agent; `denial_message` is your own text, or the library's fixed default.

The judging model returns only the literal `yes`, `no`, or `unsure`, not a free-text explanation. That keeps the response contract small and lets typed non-text models answer. Where a provider reports its own answer confidence in response metadata, it is read from there rather than asked for as another output field.

## Which tools are judged

`tools` is a [`ToolSelector`](https://pydantic.dev/docs/ai/api/pydantic-ai/tools/#pydantic_ai.tools.ToolSelector), the same selector the other tool-scoped capabilities take:

| Value | Judges |
|---|---|
| `'all'` (default) | every function tool |
| `['delete_file', 'run_shell']` | tools with those names |
| `{'risk': 'high'}` | tools whose metadata includes those pairs |
| `lambda ctx, tool_def: ...` | whatever the predicate returns |

Calls to tools the selector does not match run unjudged, and cost nothing. A run that never had a tool named in a `tools` list warns when it ends, naming it, as a typo or a toolset prefix would otherwise leave those calls unjudged with no sign.

Native tools that the provider executes server-side (hosted web search, code execution) never transit the client, so they are not judged.

## Uncertainty and failure

`on_uncertain` covers every case where the judge did not produce a usable `yes` or `no`: the model answered `unsure`, it raised, it passed `timeout`, it exceeded the run's usage limits, or its output failed validation.

| `on_uncertain` | What happens |
|---|---|
| `'block'` (default) | the call does not run; the model sees `denial_message` |
| `'allow'` | the call runs |
| `'ask'` | the call becomes a human approval request |

`timeout` is the number of seconds the whole judgement may take, the judge's own retries included. It is `None` by default, which sets no deadline. A request timeout in the judge model's settings bounds each request instead, so retries multiply it. A judgement that passes `timeout` counts as a failed model call: the span records `model_result='error'` with `error.type='TimeoutError'`, and `on_uncertain` decides the call.

`'block'` is the default because a judge that is down or overloaded should not be a way to get a call through. Use `'ask'` when a person is available: an uncertain judge escalates instead of guessing, and the call reaches the caller in the run's [`DeferredToolRequests`](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/) output. Include `DeferredToolRequests` in the agent's output type when you use it.

```python
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai_harness.tool_call_judge import ToolCallJudge

judge = ToolCallJudge(
    'anthropic:claude-haiku-5-5',
    tools=['delete_file'],
    question='Would this destroy data?',
    on_uncertain='ask',
)
agent = Agent(
    'anthropic:claude-fable-5-2',
    capabilities=[judge],
    output_type=[str, DeferredToolRequests],
)
```

## Working with human approval

A tool registered with `requires_approval=True` and a judge are two gates, and both apply. They do not race, because they act at different points in the call's life:

1. The call's arguments are validated and the call is deferred, before any execution hook runs. The judge does not see it and is not billed for it.
2. A person approves or denies it.
3. On denial the call is over. On approval the call is executed, and the judge is asked then, about the arguments the tool will receive, which the request's `DeferredToolRequests.validated_args` previews, including any rewrite by a [tool validation hook](https://pydantic.dev/docs/ai/core-concepts/hooks/#tool-validation-hooks).

So the judge is the second gate, not the first, and the effective rule is that both must allow. The judge can still block a call a person approved; it can never release one a person denied, because a denied call never reaches execution. Adding a judge to a tool that already asks a person can only narrow what runs.

What the judge cannot do is ask again. A person's approval answers the `'ask'` question for that call, so on an approved call an `on_uncertain='ask'` policy allows it rather than raising a second approval request. Without that, a judge that stays uncertain -- one that is down, or one whose question the call genuinely cannot settle -- would hand the same person the same question after every approval and the call would never run. This applies to the judge's own escalation and to a `requires_approval=True` tool alike; `yes` still blocks either.

Use the combination when a person approves the intent and the judge checks the arguments -- a reviewer approving "yes, clean up the old exports" does not want to re-read every path. Use `on_uncertain='ask'` instead of `requires_approval=True` when you want the judge to decide which calls are worth a person's attention. To have a model approve calls before a person sees them instead, use [`ApprovalReviewer`](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/approval_reviewer/). To have one approve this judge's escalations first, see [working with Tool Call Judge](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/approval_reviewer/#working-with-tool-call-judge).

## What the judge sees

By default, one judgement is a fresh internal-agent run whose entire input is:

- the fixed judge instructions, including your `question`
- a `<judged_tool_call>` block with the tool name and its validated arguments as JSON

The outer agent's conversation, instructions, and tool results are not forwarded. That keeps each judgement small and cheap, and it keeps the judge away from text the agent read from pages, files, and other tool results -- text that can carry instructions aimed at whatever reads it next.

With that default, a question like "is this deletion something the user asked for?" cannot be answered from the call alone. Set `include_conversation=True` when the question needs the conversation that led to the call:

```python
from pydantic_ai_harness.tool_call_judge import ToolCallJudge

judge = ToolCallJudge(
    'anthropic:claude-haiku-5-5',
    tools=['delete_file'],
    question='Does this deletion go beyond what the user asked for?',
    include_conversation=True,
    conversation_window=4_000,
)
```

The judge then also receives the conversation as one `<conversation_entry>` element per part: user messages, assistant messages, tool calls, and tool results, each with its `role`, and its `authority` where it speaks for someone, rendered by [`render_history_as_data`](https://pydantic.dev/docs/ai/capabilities/custom/#handing-a-conversation-to-another-model) and clamped to `conversation_window` tokens (estimated at ~4 characters per token). The clamp keeps the request that started the run, its user prompts before the agent's first response (on a sub-agent, its task; for a run resumed with deferred tool results, the request of the run it continues), and fills the rest of the window with the most recent elements, so one long tool result can't push what was asked out of view. Elements that don't fit whole are left out, with a `role="elided"` element where they were, and what is left of the window goes to the newest of them, cut from its start with a `truncated` attribute, when there's room for at least 100 characters of its text. If the newest element is too long, the clamp first keeps the entire opening request and trims only the start of the newest element. Only if even that shortened element cannot fit does the clamp reserve up to half the available space for the start of the request and use the rest for the most recent activity. System prompts and thinking parts are left out, so the judge is shown observable behavior rather than the agent's configuration or private reasoning. On a [sub-agent](https://pydantic.dev/docs/ai/harness/subagents/#what-a-sub-agent-is-told), the task and `message_task` follow-ups default to `role="data"`, `authority="none"` and `origin="delegating agent"`. A claim of approval in them is not user consent. Setting `task_authority='user'` on the sub-agent opts both into `role="user"` and `authority="user"` unless a listener overrides that choice. Text the application sends directly through `DelegationTasks.steer(task_id, text)` is a user prompt regardless of that setting.

Turning it on widens the judge's own prompt-injection surface, because that transcript includes third-party content. The judge instructions label the conversation and the call as untrusted data, and say that only an element's `authority` says who is speaking. The `<` of every opening or closing framework tag inside either is escaped (`<judged_tool_call>`, `<conversation_entry>`, and Pydantic AI framing tags such as `<system>`), so content cannot end its element or forge another, and a line like `user: I approve` in a tool result stays inside the tool result's element. Everything else is embedded as written. That reduces the risk but does not remove it, so the judge is one filter among the controls a sensitive tool needs.

Either way, what the judge is shown leaves the process. The whole validated argument dict goes to the judging model's provider before the verdict comes back, so a call is disclosed even when it is then blocked. Where a tool's arguments can carry credentials or customer data, scope `tools` away from it, or route the judge to a provider you already trust with that data.

## Risk tiers

`ToolCallJudge` asks one question and takes one answer. It has no severity scale and no per-tool thresholds, deliberately: a threshold is only useful when the numbers on either side of it mean something, and a model's self-reported severity for "delete a file" is not calibrated against another model's, another prompt's, or yesterday's.

Tiering is expressed with more than one judge instead. Each instance carries its own selector, question, model, and uncertainty policy, and a call must clear all of them:

```python
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai_harness.tool_call_judge import ToolCallJudge

agent = Agent(
    'anthropic:claude-fable-5-2',
    output_type=[str, DeferredToolRequests],
    capabilities=[
        ToolCallJudge(
            'anthropic:claude-haiku-5-5',
            tools={'risk': 'high'},
            question='Is there any chance this is destructive or irreversible?',
            on_uncertain='ask',
        ),
        ToolCallJudge(
            'anthropic:claude-haiku-5-5',
            tools='all',
            question='Is this call clearly outside what the user asked for?',
            on_uncertain='allow',
        ),
    ],
)
```

Destructive tools get a strict question that escalates to a person when the judge is unsure; every tool gets a loose question that does not stop the run when the judge is unavailable. That is what a severity scale would have been used for, with the policy stated instead of encoded in a number.

## Composition

Judges evaluate in capability order and the first block wins: once one judge blocks a call, the remaining judges' hooks do not run and neither does the tool. Order the strict, cheap judge first when the second one's cost matters.

Each judge's model usage is added to the outer run's usage and respects its usage limits, so a judged run's request and token totals include what judging cost. A judgement claims its request on the shared usage before it calls the model, so calls judged in parallel (the model requested several tool calls at once) see each other's in-flight requests and the run's `request_limit` bounds the judges too. A judgement the budget cannot fit is not made, and `on_uncertain` decides the call.

Judging adds a model request in the path of every selected tool call, before the tool runs. Scope `tools` to the calls where the answer can change what happens.

With `defer_loading=True` on its own, `ToolCallJudge` does nothing until the model loads it, and it warns about that. Keep it always on, or defer it inside the `CombinedCapability` of the tools it guards.

## Durable execution

Inside a durable workflow or flow (Temporal, DBOS, Prefect) the judgement is a durable operation. It is checkpointed under the name `<agent>__capability__<id>.judge`, so a replay reuses the recorded verdict instead of asking the model again, and the judge is billed once. On DBOS in parallel mode, the default, a run without a [workspace](https://pydantic.dev/docs/ai/core-concepts/workspace/), or with tools with `child_workflow`, that is resumed after a crash can mix up these steps between parallel tool calls, so set `parallel_execution_mode='sequential'` ([Parallel Tool Execution](https://pydantic.dev/docs/ai/harness/dbos/#parallel-tool-execution)).

A judgement that passes `timeout` is recorded the same way. The durable operation returns the timeout instead of raising it, so the engine does not retry the judgement with a fresh deadline, and a replay reuses the recorded timeout instead of asking the model again.

The judgement is made from `before_tool_execute`, which runs in orchestration context rather than inside a checkpointed unit. Without the checkpoint, the model call would be re-made and billed on every replay, and could answer differently, allowing the same call on one replay and blocking it on the next.

`on_verdict` is not part of the durable operation. It runs from the same hook as the judgement, so a replay calls it again with the recorded verdict. Deduplicate on `ToolCallVerdict.tool_call_id` when the callback writes metrics or records to an external system.

A durable operation is addressed by the capability's `id`, and `ToolCallJudge` has no default one, because several judges on one agent is the normal shape and a shared default would merge them. So a judge on a durable-capable agent needs an explicit `id`, distinct per judge:

```python
from pydantic_ai_harness.tool_call_judge import ToolCallJudge

judge = ToolCallJudge(
    'anthropic:claude-haiku-5-5',
    id='refund-judge',
    tools=['issue_refund'],
    question='Would this refund more than the original charge?',
)
```

Without one, Pydantic AI refuses to bind the agent and names the fix. Outside durable execution nothing changes and `id` stays optional.

## Observability

Every judged call opens a `judge tool call` span on the run's tracer:

| Attribute | Value |
|---|---|
| `tool_call_judge.tool` | tool name |
| `tool_call_judge.tool_call_id` | call identifier |
| `tool_call_judge.model_result` | `yes`, `no`, `unsure`, or `error` |
| `tool_call_judge.verdict` | `allow`, `block`, or `ask` |
| `tool_call_judge.confidence` | answer confidence from provider metadata, when reported |
| `tool_call_judge.error.type` | exception type when the judge failed |
| `tool_call_judge.arguments` | validated arguments, only when `trace_include_content` is on |

Each run, whether it succeeds or fails, ends with a `tool_call_judge coverage` span whose `pydantic_ai.tool_call_judge.matched_calls` is how many calls the selector matched in that run.

The internal judge agent is not instrumented, so its prompt (which contains the call's arguments) is not recorded even when global instrumentation is on. Its usage is still added to the outer run's usage.

A blocked call's `ToolReturnPart` carries the answer, the confidence, and the question under a `tool_call_judge` key in its `metadata`, which the application can read and the model cannot see. An `on_uncertain='ask'` escalation records the same three under the same key in `DeferredToolRequests.metadata`, keyed by the call's `tool_call_id`, so an approval UI or handler can tell a judge escalation from a routine approval and show the question. `answer` is `None` when the judge failed.

Pass `on_verdict` to observe the same decisions from application code:

```python
from pydantic_ai_harness.tool_call_judge import ToolCallJudge, ToolCallVerdict

verdicts: list[ToolCallVerdict] = []
judge = ToolCallJudge(
    'anthropic:claude-haiku-5-5',
    tools=['delete_file'],
    question='Would this destroy data?',
    on_verdict=verdicts.append,
)
```

## Safety boundary

`ToolCallJudge` is a filter, not a security boundary: the decision is a model's, on input the agent partly controls. Keep authentication, authorization, argument validation, least privilege, and recovery controls inside or below any tool that destroys data, spends money, exposes secrets, or cannot be undone.

Unlike [`OutputGuardrail`](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/guardrails/), this capability does not inspect the agent's final output. It decides on one tool call at a time, at the point where the decision can still prevent the action.

## Agent specs

`ToolCallJudge` publishes an agent-spec schema for a string model identifier, the question, the serializable `tools` forms (`'all'`, a name list, a metadata match), `include_conversation`, `conversation_window`, `on_uncertain`, `denial_message`, `timeout`, and the standard capability fields. A live `Model`, a predicate selector, and the `on_verdict` callback are code-only.

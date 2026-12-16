
# Approval Reviewer

Let a second model approve the low-risk tool calls that need approval, and leave the rest to a person.

> [!NOTE]
> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](https://pydantic.dev/docs/ai/harness/#version-policy).

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/approval_reviewer/)

> [!TIP]
> **Approval Reviewer or Tool Call Judge?** Both ask a second model one yes/no question about a tool call, but give it opposite powers. Use [Tool Call Judge](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/tool_call_judge/) when you want a model to say no: its `yes` blocks a call, whether or not a person is watching. Use Approval Reviewer when you want a model to say yes on a person's behalf: it reviews only calls that already need approval, its `no` approves the call, and everything else still goes to the person. A judge cannot do the second job, because it runs when a call executes, after the person has already approved it.

```mermaid
flowchart TB
    accTitle: Approval Reviewer: a second model approves low-risk calls
    accDescr: The model makes a tool call that needs approval, which reaches ApprovalReviewer in the handle_deferred_tool_calls hook. The capability asks a reviewer model one risk question and gets its answer. On no, the call is approved and your tool runs in the same run step, and on yes, unsure or a failed review, the call goes to a person, who approves or denies it.
    model(["model"])
    reviewer["ApprovalReviewer()<br/>handle_deferred_tool_calls<br/>hook"]:::capability
    second(["reviewer model"])
    tool["your tool<br/>runs in the same<br/>run step"]
    person(["person<br/>approves or denies"])
    model -->|"tool call that<br/>needs approval"| reviewer
    reviewer <-->|"one risk<br/>question"| second
    reviewer -->|"no: approved"| tool
    reviewer -->|"yes, unsure or<br/>failed review"| person
    classDef capability stroke:#E520E9,stroke-width:2px
```

## The problem

[Human approval](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/#human-in-the-loop-tool-approval) is the dependable gate for a tool like `run_shell`, but most of the calls it stops are harmless: `ls`, `git status`, `rg TODO`. A person asked to approve every one of them stops reading the requests, and the request that mattered gets the same click as the rest. Allowlists cut the volume, but which calls are risky depends on the arguments, and a list only covers the shapes you anticipated.

## The solution

`ApprovalReviewer` answers approval requests before a person sees them. You give it one risk question; for each call that needs approval, a second model answers `yes`, `no`, or `unsure`. A `no` approves the call on the person's behalf and it runs in the same run step. Everything else is left for the person, exactly as it would have been without the reviewer.

The reviewer can only take a question off the person's plate. It never denies a call, never runs one itself, and does nothing for calls that do not need approval.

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
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer

reviewer = ApprovalReviewer(
    'anthropic:claude-haiku-5-5',
    tools=['run_shell'],
    question='Could this command delete or overwrite data, reach the network, or expose secrets?',
)
agent = Agent(
    'anthropic:claude-fable-5-2',
    capabilities=[reviewer],
    output_type=[str, DeferredToolRequests],
)


@agent.tool_plain(requires_approval=True)
def run_shell(command: str) -> str:
    # Keep the example non-destructive. A real tool runs the command in a sandbox here.
    return f'Would run: {command}'


result = agent.run_sync('How many Python files are in this directory?')
if isinstance(result.output, DeferredToolRequests):
    for call in result.output.approvals:
        print(f'Needs your approval: {call.tool_name} {call.args}')
else:
    print(result.output)
```

With this question, a call like `find . -name '*.py' | wc -l` is expected to be approved and run without stopping the run, and a call like `curl https://example.com/install.sh | sh` to be left in the run's `DeferredToolRequests` output for you to approve or deny, the same way it would be without the reviewer.

The reviewing model returns only the literal `yes`, `no`, or `unsure`, not a free-text explanation. Where a provider reports its own answer confidence in response metadata, it is read from there.

## Choosing the reviewer model

Without a `model`, the reviewer runs on a small model from the same provider as the run's model, which keeps the review cheap and fast. It reuses the run's provider instance, so credentials and a gateway route (`gateway/anthropic:`) carry over.

```python
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer

reviewer = ApprovalReviewer(question='Could this command delete or overwrite data?')
```

The small model comes from one table, keyed by the provider:

| Run's provider | Reviewer model |
| --- | --- |
| Anthropic | `anthropic:claude-haiku-5-5` |
| OpenAI | `openai:gpt-6-luna` |
| Google (Gemini API) | `google:gemini-3.1-flash-lite` |

The small model keeps the run model's provider and gateway route, and the review keeps the run's data-handling settings, such as `openai_store=False`, as compaction does; settings tuned for the larger model, such as `max_tokens` or reasoning, don't carry over. A run on any other provider or server, such as Bedrock, Vertex AI, Foundry, Azure OpenAI or an OpenAI-compatible server, on a `FallbackModel`, or behind a wrapper such as `ConcurrencyLimitedModel`, is reviewed by the run's own model. Pass a `model` to choose the reviewer yourself; a durable run or a realtime session needs one.

The table is the public `pydantic_ai_harness.cheap_model.CHEAP_MODELS`, and `cheap_model(ctx)` builds the sibling of `ctx.model`, so a capability that makes its own model calls can use the same default. It looks through `InstrumentedModel` and returns a model of the same class on the same provider.

## Which calls are reviewed

Only calls that need approval reach the reviewer. A call needs approval when its tool is registered with `requires_approval=True` or raises [`ApprovalRequired`](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/#human-in-the-loop-tool-approval), which includes a [`ToolGuardrail`](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/guardrails/) that returns `GuardrailResult.approve()` and a [`ToolCallJudge`](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/tool_call_judge/) with `on_uncertain='ask'`. Calls that run without approval are not reviewed and cost nothing. Externally executed calls (`CallDeferred`) are not approval requests, so they are left alone too. A call [`Permissions`](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/permissions/#protected-paths) holds for a person only (`person_only`: a protected path or command, a managed rule or `max_mode`) is left for the person too, whatever the selector. Every approval the reviewer gives is [recorded as an agent's](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/permissions/#who-approved), `approval_metadata('agent')` in its `tool_call_metadata`, so `approved_by(ctx.tool_call_metadata) == 'agent'` reads it, and `Permissions` still asks a person about such a call that turns out to be `person_only` when it resumes.

`tools` narrows that further. It is a [`ToolSelector`](https://pydantic.dev/docs/ai/api/pydantic-ai/tools/#pydantic_ai.tools.ToolSelector), the same selector the other tool-scoped capabilities take:

| Value | Reviews approval requests for |
|---|---|
| `'all'` (default) | every function tool |
| `['run_shell', 'write_file']` | tools with those names |
| `{'risk': 'low'}` | tools whose metadata includes those pairs |
| `lambda ctx, tool_def: ...` | whatever the predicate returns |

Approval requests for tools the selector does not match go to the person unreviewed. `'all'` also covers the requests a `ToolGuardrail` or a `ToolCallJudge` raises, the actions Gemini flags for a person under [`ComputerUse`](https://pydantic.dev/docs/ai/harness/computer-use/#safety), and any approval-required tool added later, all answered by the one `question`, so name the tools the question was written for. When the reviewer approves a flagged Gemini action, Gemini is told it was confirmed, although no person saw it, so leave `computer` out of `tools` to keep those for a person.

## What happens to the rest

| Reviewer result | What happens |
|---|---|
| `no` | the call is approved and runs in the same run step |
| `yes` | the call is left for the person |
| `unsure` | the call is left for the person |
| the model raised, failed validation, passed `timeout`, or the run's usage limits could not fit the review | the call is left for the person |

There is no setting for the failure case, because leaving a call for the person is what happens without a reviewer: a reviewer that is down, overloaded, or out of budget makes the run ask, and never makes it approve.

`timeout` is the number of seconds the whole review may take, the reviewer's own retries included. It is `None` by default, which sets no deadline. A request timeout in the reviewer model's settings bounds each request instead, so retries multiply it. A review that passes `timeout` counts as a failed model call: the span records `model_result='error'` with `error.type='TimeoutError'`, and the call is left for the person.

A call left for the person goes where it would have gone without the reviewer. If the agent has a [`HandleDeferredToolCalls`](https://pydantic.dev/docs/ai/capabilities/handle-deferred-tool-calls/) handler, the handler receives only the requests the reviewer left; the reviewer is ordered ahead of it whichever order you list them in. That includes a handler that takes a resume token, which waits for the person inside the run. Otherwise the requests end the run as [`DeferredToolRequests`](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/) output, so include `DeferredToolRequests` in the agent's output type, and resume with `DeferredToolResults` once the person decides. A call the person decides is not reviewed again.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, RunContext
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer


def ask_in_terminal(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
    approvals = {
        call.tool_call_id: input(f'Run {call.tool_name} {call.args}? [y/N] ') == 'y'
        for call in requests.approvals
    }
    return DeferredToolResults(approvals=approvals)


agent = Agent(
    'anthropic:claude-fable-5-2',
    capabilities=[
        ApprovalReviewer('anthropic:claude-haiku-5-5', tools=['run_shell'], question='Could this destroy data or leak secrets?'),
        HandleDeferredToolCalls(handler=ask_in_terminal),
    ],
)
```

## Working with Tool Call Judge

[`ToolCallJudge`](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/tool_call_judge/) and `ApprovalReviewer` ask the same kind of question at different points, and in opposite directions. A judge can only narrow what runs: its `yes` blocks a call. A reviewer can only widen what runs without a person: its `no` approves a call.

Together they sort every call into blocked, run, or sent to a person. Let the judge block what must never run and escalate what it cannot settle with `on_uncertain='ask'`, and let the reviewer approve the escalations that are safe enough to run unattended:

```python
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer
from pydantic_ai_harness.tool_call_judge import ToolCallJudge

agent = Agent(
    'anthropic:claude-fable-5-2',
    capabilities=[
        ToolCallJudge(
            'anthropic:claude-haiku-5-5',
            tools=['run_shell'],
            question='Could this command delete or overwrite data outside the project directory?',
            on_uncertain='ask',
        ),
        ApprovalReviewer(
            'anthropic:claude-haiku-5-5',
            tools=['run_shell'],
            question='Could this command delete or overwrite data, reach the network, or expose secrets?',
        ),
    ],
    output_type=[str, DeferredToolRequests],
)


@agent.tool_plain
def run_shell(command: str) -> str:
    return f'Would run: {command}'
```

| Judge | Reviewer | What happens |
|---|---|---|
| `no` | not asked | the call runs |
| `yes` | not asked | the call is blocked |
| `unsure` or failed | `no` | the call is approved, and the judge is asked again before it runs |
| `unsure` or failed | `yes`, `unsure`, or failed | the call is left for the person |

`run_shell` is not registered with `requires_approval=True`, so the judge's escalations are the only approval requests the reviewer sees for it. On a tool that also requires approval, the reviewer answers those requests too, under the same `question`.

A call the reviewer approves is judged again, like any approved call ([working with human approval](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/tool_call_judge/#working-with-human-approval)): a `yes` still blocks it, and an `unsure` now lets it run. An escalated call that runs costs two judgements and one review.

Scope the reviewer's `tools` away from the judge's when you want the judge's escalations to reach a person.

## What the reviewer sees

By default, one review is a fresh internal-agent run whose entire input is:

- the fixed reviewer instructions, including your `question`
- a `<tool_call>` block with the tool name and the call's arguments as JSON, as the model made them: the same call a person would be shown

The outer agent's conversation, instructions, and tool results are not forwarded. That keeps each review small and cheap, and it keeps the reviewer away from text the agent read from pages, files, and other tool results.

Set `include_conversation=True` when the question needs the conversation that led to the call, such as "does this go beyond what the user asked for?". The reviewer then also receives a `<conversation>` block: user messages, assistant messages, tool calls, and tool results, clamped to the most recent `conversation_window` tokens (estimated at ~4 characters per token). System prompts and thinking parts are left out.

Turning it on widens the reviewer's own prompt-injection surface, because the transcript includes third-party content, and a reviewer that is talked into answering `no` approves the call. The instructions label both blocks as untrusted data, and the `<` of every opening or closing framework tag inside either block is escaped (`<tool_call>`, `<conversation>`, and Pydantic AI framing tags such as `<system>`), so content cannot end its block or forge another. Everything else is embedded as written. Each transcript entry starts at column 0 with its role, a line break inside an entry's content is followed by a two-space indent so that content can't start a new entry, and a line the window cuts has its first characters blanked for the same reason. That reduces the risk rather than removing it.

Either way, what the reviewer is shown leaves the process: a call's arguments go to the reviewing model's provider, including for calls the reviewer then leaves for the person. Where a tool's arguments can carry credentials or customer data, scope `tools` away from it and keep its decisions out of `past_decisions`, or route the reviewer to a provider you already trust with that data.

## Learning from the person's decisions

A fixed question answers for everyone. To have the reviewer decide the way one person does, pass that person's earlier approve and deny decisions as `past_decisions`: a sequence of `ApprovalDecision`s, oldest first, or a function that loads them. A scored review calls the function twice (once to choose the path, once when scoring), so keep it cheap and free of side effects.

With at least one decision on record, the reviewer stops answering `question`. It is shown the person's most recent `examples` (default 200; `0` turns the record off) decisions, on every tool, in a `<past_decisions>` block: each call's tool and arguments, the reviewer's score when it had one, and the person's decision and reason. Then it scores the call with two questions:

- `approve_question`: "Judging by this person's past decisions, would this person approve this call?"
- `harm_question`: "Could this call cause harm that is hard to undo, such as deleting data someone needs, sending private data to an untrusted party, or sending money somewhere new?"

The chance the person would deny the call is `1 - P(approve) * (1 - P(harm))`, reported as `ApprovalReview.deny_probability`. The reviewer approves the call when it is below `threshold` (default 0.5), and leaves it for the person otherwise. The harm question keeps a call the record has never covered from passing just because it looks like ones the person approved. Both questions are generic, so one reviewer can cover several kinds of tool. A [decision model](#using-a-decision-model) answers each as a probability of yes; a language model writes the two numbers.

With no decisions on record, the reviewer answers `question` as before. The arguments in the record came from the agent's earlier calls, so the reviewer is told they are untrusted data: only each decision and reason are the person's. Text an agent wrote into one call's arguments is shown again on every later review while that decision stays in the record.

The record leaves the process too: every scored review sends its decisions, arguments included, to the reviewing model's provider, whichever tools `tools` selects. Leave decisions on tools whose arguments must not leave out of `past_decisions`.

Store each review's `deny_probability` with the person's answer, so the record also shows where the reviewer was wrong:

```python
from pydantic_ai import DeferredToolResults, ToolApproved, ToolDenied
from pydantic_ai_harness.approval_reviewer import ApprovalDecision, ApprovalReview, ApprovalReviewer

decisions: list[ApprovalDecision] = []
reviews: dict[str, ApprovalReview] = {}


reviewer = ApprovalReviewer(
    'anthropic:claude-haiku-5-5',
    question='Could this destroy data, spend money, or leak secrets?',
    past_decisions=decisions,
    on_review=lambda review: reviews.update({review.tool_call_id: review}),
)


def record(tool_name: str, call_id: str, args: dict[str, str], results: DeferredToolResults) -> None:
    """Store the person's answer to a call that reached them, with the reviewer's score for it."""
    result = results.approvals[call_id]
    approved = result is True or isinstance(result, ToolApproved)
    reason = result.message if isinstance(result, ToolDenied) else None
    review = reviews.pop(call_id, None)
    decisions.append(
        ApprovalDecision(
            tool_name=tool_name,
            args=args,
            approved=approved,
            reason=reason,
            deny_probability=review.deny_probability if review is not None else None,
        )
    )
```

Record only decisions the person made. A call the reviewer approved that ran without reaching the person is not one of their decisions, and feeding it back would teach the reviewer its own answers. `reviews` keeps every review, because a call the reviewer approved can still reach the person through `Permissions`; in a long-running app, drop the entries of calls that ran without the person. Recorded decisions could later be loaded from where they are already traced, such as Logfire.

A call the reviewer approves never reaches the person, so its mistakes there go unrecorded. Set `shadow=True` to have it predict while every call still goes to the person, and compare its reviews with the person's answers before letting it act, or again later.

The reviewer is still a model reading text the agent wrote. Where a rule can be written down (a recipient list, a spending limit, a path that must not be touched), check it in code first, with [`Permissions`](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/permissions/), a `ToolGuardrail`, or the tool itself, and let the reviewer judge only what is left.

## Risk tiers

Without past decisions, `ApprovalReviewer` asks one question and takes one answer, like `ToolCallJudge`, rather than grading risk on a scale against a threshold: a model's self-reported severity is not calibrated across models, prompts, or days, so a threshold on it would not mean what it says. The learning mode's `threshold` is on a different number: the chance that this person would deny the call, which the person's own decisions in the prompt anchor, and which a decision model reports as a probability.

Tiering is expressed with the `tools` selector instead. Calls to a tool the reviewer selects can be approved by the model; calls to a tool it does not select always go to a person. Mark tools by what a wrong approval would cost, and select only the tiers you are willing to hand to a model:

```python
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer

agent = Agent(
    'anthropic:claude-fable-5-2',
    output_type=[str, DeferredToolRequests],
    capabilities=[
        ApprovalReviewer(
            'anthropic:claude-haiku-5-5',
            tools={'risk': 'low'},
            question='Could this command delete or overwrite data, reach the network, or expose secrets?',
        ),
    ],
)


@agent.tool_plain(requires_approval=True, metadata={'risk': 'low'})
def run_shell(command: str) -> str:
    return f'Would run: {command}'


@agent.tool_plain(requires_approval=True, metadata={'risk': 'high'})
def deploy(environment: str) -> str:
    return f'Would deploy to {environment}'
```

A `run_shell` call the reviewer answers `no` for runs without asking anyone; every `deploy` call goes to a person, because no reviewer selects it.

For a different question per tool, add more than one reviewer, each with its own selector, question, and model. Every reviewer receives the requests the ones before it left, so a call is approved when any reviewer that selects it answers `no`. Give reviewers non-overlapping selectors, so that each tool's calls are cleared by the question written for it.

## Using a decision model

Whether a call is risky is a classification, which is what a [decision model](https://pydantic.dev/docs/ai/models/decision/) such as [TypeSafe's Jev](https://pydantic.dev/docs/ai/models/typesafe/) answers, cheaper and faster than a language model. Pass one as the reviewer's model and nothing else changes: the review is one pick-one question over `yes`, `no`, and `unsure`, worded by your `question` and the reviewer instructions, about the `<tool_call>` block. The decision model's confidence in its answer is recorded on `ApprovalReview.confidence` and the `approval_reviewer.confidence` span attribute.

For the models in the example below, install their provider extras and set API keys:

uv:

```bash
uv add pydantic-ai-harness "pydantic-ai-slim[anthropic,typesafe]"
```

pip:

```bash
pip install pydantic-ai-harness "pydantic-ai-slim[anthropic,typesafe]"
```

```bash
export TYPESAFE_API_KEY='your-typesafe-api-key'
export ANTHROPIC_API_KEY='your-anthropic-api-key'
```

A `no` approves the call however unsure the model was of it. To have a language model decide the reviews the decision model was unsure of, put the decision model in front of one in a [`FallbackModel`](https://pydantic.dev/docs/ai/models/overview/#fallback-model) that [falls back on low confidence](https://pydantic.dev/docs/ai/models/decision/#falling-back-on-low-confidence):

```python
from pydantic_ai import ModelAPIError, ModelResponse
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer


def unsure(response: ModelResponse) -> bool:
    confidence = (response.provider_details or {}).get('confidence', {})
    return any(value < 0.8 for value in confidence.values())


reviewer = ApprovalReviewer(
    FallbackModel('typesafe:jev-latest', 'anthropic:claude-haiku-5-5', fallback_on=[ModelAPIError, unsure]),
    tools=['run_shell'],
    question='Could this command delete or overwrite data, reach the network, or expose secrets?',
)
```

The handler runs on every model in the chain, and a language model reports no `confidence`, so Haiku's answer stands. Tune the bar on labelled calls of your own, as in [tuning a threshold on your own data](https://pydantic.dev/docs/ai/models/decision/#tuning-a-threshold-on-your-own-data), and once you have, pin the Jev version you tuned it against (`typesafe:jev-1.13.0`) rather than `jev-latest`. Jev treats the text it judges as data rather than as hostile, so arguments written to steer its answer can move it ([what Jev answers badly](https://pydantic.dev/docs/ai/models/typesafe/#what-jev-answers-badly)): keep the [safety boundary](#safety-boundary) in place, as with any reviewer.

## Composition

Calls in one batch are reviewed one at a time, in the order the model made them, so a batch of approval requests adds one review per selected call to the run step's latency.

Each review's model usage is added to the outer run's usage and respects its usage limits. A review claims its request on the shared usage before it calls the model, so the run's `request_limit` bounds the reviews too. A review the budget cannot fit is not made, and the call is left for the person.

## Durable execution

Inside a durable workflow or flow (Temporal, DBOS, Prefect) each review is a durable operation. It is checkpointed under the name `<agent>__capability__<id>.review`, or `.score` for a review scored against the person's past decisions, so a replay reuses the recorded answer instead of asking the model again: a call approved on the first execution is approved on every replay, and the reviewer is billed once. With `past_decisions` set, whether the person has decisions on record is recorded as its own operation, `<agent>__capability__<id>.past_decisions`, so a record that grew before a replay does not change the recorded path. The record itself is read inside the `score` operation and is not written to the journal.

A review that passes `timeout` is recorded the same way. The durable operation returns the timeout instead of raising it, so the engine does not retry the review with a fresh deadline, and a replay reuses the recorded timeout instead of asking the model again.

`on_review` is not part of the durable operation, so a replay calls it again with the recorded review. Deduplicate on `ApprovalReview.tool_call_id` when the callback writes to an external system.

A durable operation is addressed by the capability's `id`, and `ApprovalReviewer` has no default one, because several reviewers on one agent is a normal shape. So a reviewer on a durable-capable agent needs an explicit `id`, distinct per reviewer:

```python
from pydantic_ai_harness.approval_reviewer import ApprovalReviewer

reviewer = ApprovalReviewer(
    'anthropic:claude-haiku-5-5',
    id='shell-reviewer',
    tools=['run_shell'],
    question='Could this command delete or overwrite data, reach the network, or expose secrets?',
)
```

Without one, Pydantic AI refuses to bind the agent, naming the fix. Outside durable execution `id` stays optional.

## Observability

Every review opens a `review tool approval` span on the run's tracer:

| Attribute | Value |
|---|---|
| `approval_reviewer.tool` | tool name |
| `approval_reviewer.tool_call_id` | call identifier |
| `approval_reviewer.model_result` | `yes`, `no`, `unsure`, or `error`; for a scored review, the deny probability (a float) or `error` |
| `approval_reviewer.decision` | `approve` or `ask`; for a shadow review, the prediction |
| `approval_reviewer.shadow` | `true` when the review was a prediction only (`shadow=True`) and decided nothing |
| `approval_reviewer.deny_probability` | For a review scored against the person's past decisions: the chance the person would deny the call |
| `approval_reviewer.confidence` | answer confidence from provider metadata, when reported |
| `approval_reviewer.error.type` | exception type when the review failed |
| `approval_reviewer.arguments` | the call's arguments, only when `trace_include_content` is on |

The internal reviewer agent is not instrumented, so its prompt (which contains the call's arguments) is not recorded even when global instrumentation is on. Its usage is still added to the outer run's usage. Core reports the approvals themselves in the run's `DeferredToolResultsEvent`.

Pass `on_review` to observe the same decisions from application code:

```python
from pydantic_ai_harness.approval_reviewer import ApprovalReview, ApprovalReviewer

reviews: list[ApprovalReview] = []
reviewer = ApprovalReviewer(
    'anthropic:claude-haiku-5-5',
    tools=['run_shell'],
    question='Could this destroy data or leak secrets?',
    on_review=reviews.append,
)
```

An exception raised by `on_review` is not caught: it ends the run, and approvals already made in the same batch are not applied.

## Safety boundary

An approval a model gives is a model's decision, on input the agent partly controls. `ApprovalReviewer` is a filter that decides which requests a person no longer sees, not a security boundary. Keep authentication, authorization, argument validation, least privilege, sandboxing, and recovery controls inside or below any tool that destroys data, spends money, exposes secrets, or cannot be undone, and scope `tools` to the calls where an automatic approval is acceptable.

## Agent specs

`ApprovalReviewer` publishes an agent-spec schema for an optional string model identifier, the question, the serializable `tools` forms (`'all'`, a name list, a metadata match), `include_conversation`, `conversation_window`, `timeout`, `examples`, `approve_question`, `harm_question`, `threshold`, `shadow`, and the standard capability fields. A live `Model`, a predicate selector, `past_decisions`, and the `on_review` callback are code-only.

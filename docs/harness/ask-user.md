---
title: Ask User
description: "Let a Pydantic AI agent ask the user clarifying multiple-choice questions mid-run and wait for answers, from a terminal, web UI, or test answerer you supply."
---

# Ask User

Let the model ask the user multiple-choice questions mid-run and wait for the answers.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/ask_user/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: Ask User: the model asks multiple-choice questions mid-run
    accDescr: The model sends questions to ask_user_question on AskUser and gets the picked labels. AskUser rejects calls outside the limits or with control characters as a retry and passes an AskUserRequest to the answerer, a terminal menu or web form, which asks the user the questions and returns the picks as an AskUserResponse. With answerer=None, the run pauses with DeferredToolRequests.
    model(["model"])
    ask["AskUser()<br/>ask_user_question"]:::capability
    rejected["outside the limits or<br/>control characters"]:::blocked
    answerer["answerer<br/>terminal menu<br/>or web form"]
    paused["run pauses with<br/>DeferredToolRequests"]
    user(["user"])
    model <-->|"questions, picked labels"| ask
    ask -.-x|"rejects as a retry"| rejected
    ask <-->|"AskUserRequest,<br/>AskUserResponse"| answerer
    ask -.->|"answerer=None"| paused
    answerer <-->|"questions, picks"| user
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Usage

`AskUser` exposes one tool, `ask_user_question`. The model passes one to ten questions, each
with a short `header`, the question text, two to six options (a `label` and an optional
`description`), and `multi_select` when several answers are allowed. The capability validates
the call, hands it to your `answerer`, and returns the picked labels keyed by header. If the
user declines, the model is told so and the run continues.

The capability never prints, reads stdin, or imports a terminal library: the `answerer` is
whatever puts the questions in front of a person, and you supply it. There is no default,
because an answerer that reads stdin would not work from a server.

```python
from pydantic_ai import Agent
from pydantic_ai_harness import AskUser
from pydantic_ai_harness.ask_user import AskUserAnswer, AskUserRequest, AskUserResponse


async def pick_first(request: AskUserRequest) -> AskUserResponse:
    answers = [AskUserAnswer(header=q.header, selected=(q.options[0].label,)) for q in request.questions]
    return AskUserResponse(answers=tuple(answers))


agent = Agent('{{ anthropic:xlarge }}', capabilities=[AskUser(answerer=pick_first)])
```

`pick_first` stands in for a real UI. [Pax](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_pax/)
ships a terminal menu built on the same protocol; a web form would be another.

## Writing an answerer

An `Answerer` is one async callable: it takes an `AskUserRequest` and returns an
`AskUserResponse`. A plain `async def` qualifies; a class with `async def __call__` does too.

- `AskUserRequest.questions` holds the validated `Question` objects; `AskUserRequest.id`
  distinguishes concurrent or repeated calls so a UI can match its reply to the request.
- A completed `AskUserResponse` carries one `AskUserAnswer` per question, keyed by `header`,
  with the picked option labels in `selected`: exactly one unless the question is
  `multi_select`, at least one either way, and no label twice.
- An answerer may instead return `AskUserAnswer(header=q.header, custom_answer='My own answer')`.
  Leave `selected` empty. Custom text must be nonblank and follow the question fields'
  [character rules](#what-the-model-sees), with newlines allowed, so run `check_response` on text
  a user typed. Its length is not limited, so cap free text that arrives from a client before
  returning it. The model receives it as a one-item list under the
  question's header.
  Whether to offer text entry is up to the answerer; the model cannot request it.
- When the user declines, return `AskUserResponse(cancelled=True)` with no answers. The tool
  result tells the model the user declined; nothing is raised into the run.
- A response that does not fit the request (an unknown header, a label the question did not
  offer, several labels on a single-select question, a missing answer) is a bug in the answerer
  and raises `ValueError`, which fails the run. `check_response` is exported so an answerer can
  validate before returning.
- Two `ask_user_question` calls in one model response reach the answerer one at a time, after
  the response's other tool calls have finished: an answer shapes the model's next response, not
  calls it already made.
- The model writes the questions, and a prompt injection can make it ask for a password or a
  token. Present the questions as coming from the model, not as a system or sign-in prompt.

### Reading the asking run

An answerer with two required positional parameters receives `(ctx, request)`, satisfying
[`ContextAnswerer`][pydantic_ai_harness.ask_user.ContextAnswerer]. Request-only answerers keep
receiving just the request. Both plain async functions and callable objects are supported,
including two-argument lambdas.

If a callable accepts both one and two positional arguments, annotate its first parameter as
[`RunContext[DepsT]`][pydantic_ai.tools.RunContext] to select the context form; otherwise it receives
only the request. Only the first annotation is inspected; an unresolved annotation naming
`RunContext` also selects the context form. Use
[`AnyAnswerer[DepsT]`][pydantic_ai_harness.ask_user.AnyAnswerer] to annotate a stored callback that
may use either signature.

```python
from pydantic_ai import Agent, RunContext
from pydantic_ai_harness import AskUser
from pydantic_ai_harness.ask_user import AskUserAnswer, AskUserRequest, AskUserResponse


async def answer_for_session(ctx: RunContext[str], request: AskUserRequest) -> AskUserResponse:
    for question in request.questions:
        print(f'{ctx.deps}: {question.question}')
    answers = [AskUserAnswer(header=q.header, selected=(q.options[0].label,)) for q in request.questions]
    return AskUserResponse(answers=tuple(answers))


agent = Agent('{{ anthropic:xlarge }}', deps_type=str, capabilities=[AskUser(answerer=answer_for_session)])
```

In an in-process run, `ctx.deps`, `ctx.model`, and `ctx.messages` belong to the run that called
the tool. For a delegated agent, that is the child's run, not the parent's. The messages include the model response that
asked the question, including thinking parts when the model provides them, and `ctx.tool_call_id`
is the question's call. Treat the history as read-only.

The context reaches only the answerer; it is not part of the request, its events or deferred
calls. With `answerer=None`, no answerer is called: deferred hosts supply context from their own
state. Durable execution can restrict access to context fields; see
[Temporal's run-context rules](../durable_execution/temporal.md#agent-run-context-and-dependencies).

## Adding notes to an answer

Set [`AskUserAnswer.note`][pydantic_ai_harness.ask_user.AskUserAnswer.note] to a tuple of
[`UserContent`][pydantic_ai.messages.UserContent] items to accompany selected labels or a
custom answer. Text and images keep their order; notes do not replace the required answer.

```python
from pydantic_ai.messages import ImageUrl
from pydantic_ai_harness.ask_user import AskUserAnswer

answer = AskUserAnswer(
    header='Database',
    selected=('Postgres',),
    note=('Keep version 16. Match this layout:', ImageUrl('https://example.com/schema.png')),
)
```

Text, including `TextContent`, follows the custom-answer character rules. A nonempty note must
contain nonblank text or an attachment, not only whitespace or cache markers. Run
`check_response(request, response)` before submitting client input. The harness sets no note size
limit; the answerer should bound text and attachments from clients.

File URLs must use HTTP(S) and `force_download=False`. Notes reject other URL schemes, forced
download modes (including `True` and `'allow-local'`), Google Files API URLs and `UploadedFile`
provider references, even when a server-side answerer constructed them. To attach a file instead, have the application
authorize access and supply its bytes as `BinaryContent`.

Only the rendered text of `TextContent` and `StructuredContent` is forwarded; user-supplied text
metadata is dropped so notes cannot claim framework provenance. The answered event still carries
the original response before validation, so observers must treat its note metadata as user input.

With notes, `ask_user_result` returns a [`ToolReturn`][pydantic_ai.messages.ToolReturn]:
`return_value` is the unchanged answer dictionary, and `content` sends the notes as
[`UserPromptPart`][pydantic_ai.messages.UserPromptPart] content rather than tool data.
Each note is framed by `<answer_note header="...">` and `</answer_note>` text items. Headers and
framing tags inside text are escaped; images remain multimodal items between those boundaries.
The boundary items are `TextContent` with `metadata` containing
`origin='user.pydantic-ai-harness.ask_user.answer_note.v1'`, `request_id` and `header`, so applications
can identify the record without matching visible text.
The user-content origin keeps notes classified as user turns during compaction.
Without notes, the result is the answer dictionary or decline text.

### Answers from another agent

When something other than the user answers, such as an orchestrating agent that drives the session, set
`AskUserResponse.answering_agent` to who it was, for example `'the orchestrating agent'`. The default `None` means
the user answered, and nothing changes. With it set, the result is a string that frames the answer, or the decline,
in an `<agent_answer answering_agent="...">` tag with a note that it comes from an agent, not the user, so the model
can tell it apart from its user's own answer. A decline is followed by the same guidance `DECLINED` gives. Such an
answer carries no notes, which are the user's words. The name must be a nonblank single line of at most 100
printable characters, and its tags are neutralized wherever it's shown to the model.

Annotate results with [`AskUserResult`][pydantic_ai_harness.ask_user.AskUserResult]. To inspect
wrapped answers, narrow with `isinstance(result, ToolReturn)` and read `result.return_value`.
Deferred hosts can pass the result directly to `DeferredToolResults.calls`.

## Bounding the wait

The run waits for the answer. Set `timeout`, in seconds, to bound that wait. When it runs out,
or a resume token is resolved with a failure instead of an answer, `AskUserAnsweredEvent` fires with
`timed_out=True` and a cancelled response, and the model is told the user did not answer in time
(the `TIMED_OUT` result) and continues.

In process, the timeout cancels an answerer still running, so the answerer must be cancellable. A thread cannot be
cancelled: run blocking work with `anyio.to_thread.run_sync(..., abandon_on_cancel=True)`, or the
run waits for the thread and then uses its late answer. An abandoned thread keeps running, so a
terminal answerer should read input with an async prompt library rather than `input()` in a
thread, which would take the next line the user types.

```python {test="skip - fragment: AskUser and pick_first come from the examples above"}
AskUser(answerer=pick_first, timeout=300)
```

## Answering later, and durable runs

Each question is a [deferred tool call](../deferred-tools.md) marked as a question: the tool raises
`CallDeferred(kind='question')`, so `DeferredToolRequests.kind()` reports `'question'` for it. `AskUser`
then answers its own questions in its `handle_deferred_tool_calls` hook, one at a time, by calling the
answerer through `wait_for_external_event`, the same wait a [`HandleDeferredToolCalls` handler that takes a resume token](../capabilities/handle-deferred-tool-calls.md#a-handler-that-takes-a-token) uses. That
makes the wait durable on an engine that supports it:

- In a plain run, the answerer is called in process.
- On [AWS Lambda durable functions](aws-lambda.md#approvals), the answerer runs in a step that records its response, so
  a replay doesn't ask again. Since it runs in a step, it must return quickly: a person who may take a
  while should answer through a resume token, below.
- On [Temporal](../durable_execution/temporal.md#waiting-for-approvals-and-answers), the answerer runs in an
  activity of the capability, `agent__<name>__capability__ask_user__ask`, on the worker's own agent, and its
  response is recorded, so a replay doesn't ask again, and the workflow waits for an answer sent through a
  resume token without holding a worker. The same rule applies: return quickly. The answerer gets the
  worker-side context a tool gets, so `ctx.deps` is serialized for it, and `ctx.messages` and `ctx.prompt` aren't
  on it. Keep the capability's `id` stable, since the history records it. The tool runs in an activity, whose
  result can carry events back to the workflow but not one dispatched immediately, like `AskUserRequestedEvent`,
  so that isn't emitted; `AskUserAnsweredEvent` is.
- On [DBOS](../durable_execution/dbos.md#waiting-for-approvals-and-answers), the answerer runs in a step that records its response, so a
  recovered workflow doesn't ask again, and the workflow waits for an answer sent through a resume
  token. The same rule applies: return quickly.
- On [Absurd](absurd.md#waiting-for-approvals-and-answers), the answerer runs in a step that records its response, so a replay doesn't ask again, and the task is suspended on an Absurd event while it waits for an answer sent through a resume token. The same rule applies: return quickly.
- On [Hatchet](../durable_execution/hatchet.md#waiting-for-approvals-and-answers), the answerer runs in a child task
  that the durable task's event log records, so a replay doesn't ask again, and the durable task waits for a Hatchet
  event sent through a resume token. The same rule applies: return quickly.
- On [Prefect](../durable_execution/prefect.md#waiting-for-approvals-and-answers), the answerer runs in a
  cached task, so a retried flow run doesn't ask again, and the flow polls the Prefect API, in its own
  process, for an answer sent through a resume token. The same rule applies: return quickly. The tool runs
  in a task, which can't carry an event dispatched immediately, so `AskUserRequestedEvent` isn't emitted;
  `AskUserAnsweredEvent` is.
- On other durable engines without support for waiting, the engine refuses
  the wait with a `UserError`. A wait in process would not be recorded: a replay would ask the user
  again, could get a different answer than the one the run already acted on and diverge from the
  engine's history, and a restart would lose the wait.

An answerer with three required positional parameters, satisfying `TokenAnswerer`, also receives a
resume token. It can answer right away as the other forms do, or hand the token on, for example in a
Slack message, and return `None`. The answer then arrives when your code resolves the token with the
JSON form of an `AskUserResponse`: with `resolve_external_event` from `pydantic_ai.external_events` in
process, or through the engine's API, such as `resolve_external_event(client, token, payload)` from
`pydantic_ai.durable_exec.temporal`, `resolve_external_event(token, payload)` from
`pydantic_ai.durable_exec.dbos` or `pydantic_ai.durable_exec.prefect`, `resolve_external_event(client, token, payload)`
from `pydantic_ai_harness.azure_durable_task`, or AWS Lambda's `SendDurableExecutionCallbackSuccess`.

```python
from pydantic import TypeAdapter

from pydantic_ai import Agent, RunContext
from pydantic_ai.external_events import resolve_external_event
from pydantic_ai_harness import AskUser
from pydantic_ai_harness.ask_user import AskUserRequest, AskUserResponse

pending: dict[str, AskUserRequest] = {}


async def hand_on(ctx: RunContext, request: AskUserRequest, token: str) -> AskUserResponse | None:
    pending[token] = request  # Show the questions where the user will see them.
    return None


def answer(token: str, response: AskUserResponse) -> None:
    # Runs in the endpoint the user's answer is posted to.
    pending.pop(token)
    resolve_external_event(token, TypeAdapter(AskUserResponse).dump_python(response, mode='json'))


agent = Agent('{{ anthropic:xlarge }}', capabilities=[AskUser(answerer=hand_on)])
```

Because the question is a deferred call, it waits until the other tool calls from the same model
response have finished.

`AskUser` answers its questions before a `HandleDeferredToolCalls` handler is asked about what's left, wherever you list them, and its answer passes the tool's `after_tool_execute` hooks, such as result guards, as it did when the tool waited for it.
To handle every pending call in one place instead, pass `answerer=None` and answer the question in
a `HandleDeferredToolCalls` handler with `ask_user_result`, as the next section shows for a later run.

## Pausing the run until the user answers

A web server or a durable worker often cannot hold a run open while a person decides. Pass
`answerer=None` and every `ask_user_question` call is [deferred](../deferred-tools.md) instead:
the run ends with `DeferredToolRequests` output, so your `output_type` must include it, and you
answer in a later run, from the same process or another one.

- `AskUserRequest.from_tool_call(call)` rebuilds the validated request from a pending call. Its
  `id` is the call's `tool_call_id`, the same request `AskUserRequestedEvent` carried before the
  run paused.
- `ask_user_result(request, response)` checks the response like an answerer's (raising
  `ValueError` if it does not fit) and renders the tool result the model would have got inline.
  Pass it in `DeferredToolResults.calls` under the call's ID.
- No `AskUserAnsweredEvent` fires for a deferred call: the answer comes from you, in the next run.

```python
from pydantic_ai import Agent, AgentRunResult, DeferredToolRequests, DeferredToolResults, ModelMessage
from pydantic_ai_harness import AskUser
from pydantic_ai_harness.ask_user import TOOL_NAME, AskUserRequest, AskUserResponse, ask_user_result

agent = Agent(
    '{{ anthropic:xlarge }}',
    output_type=[str, DeferredToolRequests],
    capabilities=[AskUser(answerer=None)],
)


def pending_questions(requests: DeferredToolRequests) -> dict[str, AskUserRequest]:
    """What the paused run is waiting on, keyed by tool call ID: show these to the user."""
    return {
        call.tool_call_id: AskUserRequest.from_tool_call(call)
        for call in requests.calls
        if call.tool_name == TOOL_NAME
    }


async def resume(
    messages: list[ModelMessage],
    questions: dict[str, AskUserRequest],
    responses: dict[str, AskUserResponse],
) -> AgentRunResult[str | DeferredToolRequests]:
    """Answer the paused run's questions and carry on."""
    calls = {call_id: ask_user_result(request, responses[call_id]) for call_id, request in questions.items()}
    return await agent.run(message_history=messages, deferred_tool_results=DeferredToolResults(calls=calls))
```

Keep the paused run's `all_messages()` and its pending questions wherever you keep sessions,
then call `resume` when the answers arrive. `timeout` needs an answerer to bound, so combining it
with `answerer=None` raises `UserError`.

## Watching without answering

Two `CapabilityEvent`s let anything else in the run observe the exchange:

| Event | When | Fields |
| --- | --- | --- |
| `AskUserRequestedEvent` | before the answerer is called, or before a deferred call pauses the run | `request` |
| `AskUserAnsweredEvent` | after it returns, times out, or raises, or its resume token is resolved or failed, before the response is checked or the model sees the result | `request_id`, `response`, `timed_out`, `failed` |

Both dispatch immediately, so a listener that shows a "waiting for you" state sees the wait
start and end in step with the run. When the answerer raises, or a resume token is resolved with
something that isn't an `AskUserResponse`, the answered event carries `failed=True` and a cancelled
response, then a `ModelRetry` from the answerer sends the model a retry prompt, and any other error
fails the run. A run
cancelled while the answerer waits emits no answered event, so also clear waiting state when the
run ends. Subscribe with `@on_event` on a capability or through the run's event stream:

```python
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, on_event

from pydantic_ai_harness.ask_user import AskUserAnsweredEvent, AskUserRequestedEvent


class WaitIndicator(AbstractCapability[None]):
    @on_event(AskUserRequestedEvent)
    async def waiting(self, ctx: RunContext[None], event: AskUserRequestedEvent) -> None:
        print(f'waiting on {len(event.request.questions)} question(s)')

    @on_event(AskUserAnsweredEvent)
    async def done(self, ctx: RunContext[None], event: AskUserAnsweredEvent) -> None:
        if event.failed:
            print('failed')
        elif event.timed_out:
            print('timed out')
        else:
            print('declined' if event.response.cancelled else 'answered')
```

## What the model sees

The tool schema mirrors [Code Puppy](https://github.com/mpfaffenberger/code_puppy)'s
`ask_user_question`, so prompts written for it carry over.

| Field | Limit |
| --- | --- |
| `questions` | 1 to 10 per call; headers unique, ignoring case and compatibility forms such as full-width letters |
| `header` | 1 to 25 characters, one line |
| `question` | 1 to 500 characters, may span lines |
| `options` | 2 to 6 per question; labels unique, ignoring case and compatibility forms such as full-width letters |
| `label` | 1 to 50 characters, one line |
| `description` | optional, at most 200 characters, may span lines |

These strings are drawn on terminals, where an escape sequence in a prompt-injected call is an
attack, so control characters and format characters such as zero-width spaces, joiners and
bidirectional overrides are rejected. Spaces of any width are allowed, and uniqueness treats
most of them as an ordinary space. A call outside these limits, or with a field the schema
does not have, goes back to the model as a validation retry and never reaches the answerer.
Once validated the questions are frozen: what the answerer sees is what the model asked.

The result is a JSON object mapping each header to the list of picked labels (or one custom answer), or the sentence
`The user declined to answer. Continue without the answer, or ask differently if it is essential.`
When `timeout` runs out, it is the `TIMED_OUT` sentence instead.

The capability adds one instruction: ask when the task is ambiguous and the answer is not in
the workspace, offer concrete options, batch related questions, and make a stated choice if
the user declines.

## One per agent

`AskUser` declares the default `id` `'ask_user'`. The `id` keys the capability's instructions, so they
can be addressed, and lets `defer_loading=True` work without one. Two `AskUser`s on one agent that
share it are one answerer stated twice: they become one when they agree, and the agent raises a
`UserError` when it's built if they differ. To keep two, give each its own `id` and wrap them
in [PrefixTools](../capabilities/prefix-tools.md), since both register `ask_user_question`.
To serve several UIs, pass one answerer that dispatches to them.

## Tracing

`AskUser` emits no spans. Core's tool-call span records the questions as the tool's arguments,
and the two events above carry what was asked and answered. The answers, custom text, notes and
attachments included, appear in the following model request's tool result and user content. The `include_content` setting applies to notes as well. Set
[`include_content=False`](../logfire.md#excluding-prompts-and-completions) to leave them out.

## Specs

A spec can set `answerer`, and with it `timeout`, only to `null`, which pauses the run as
[Pausing the run until the user answers](#pausing-the-run-until-the-user-answers) describes: an answerer is a live object
a spec has no way to name, and `timeout` bounds the answerer.

## API reference

`check_response`, `ask_user_result`, `AskUserResult`, `TokenAnswerer`, `TOOL_NAME`, `DECLINED`, `TIMED_OUT`, and `MAX_QUESTIONS` are also
exported from `pydantic_ai_harness.ask_user`, along with `AskUserToolset`, the toolset `AskUser`
registers, and `ASK_USER_EVENTS`, the namespace of both events.

::: pydantic_ai_harness.ask_user.AskUser

::: pydantic_ai_harness.ask_user.Answerer

::: pydantic_ai_harness.ask_user.ContextAnswerer

::: pydantic_ai_harness.ask_user.TokenAnswerer

::: pydantic_ai_harness.ask_user.AnyAnswerer

::: pydantic_ai_harness.ask_user.AskUserRequest

::: pydantic_ai_harness.ask_user.AskUserResponse

::: pydantic_ai_harness.ask_user.AskUserAnswer

::: pydantic_ai_harness.ask_user.AskUserResult

::: pydantic_ai_harness.ask_user.Question

::: pydantic_ai_harness.ask_user.QuestionOption

::: pydantic_ai_harness.ask_user.AskUserRequestedEvent

::: pydantic_ai_harness.ask_user.AskUserAnsweredEvent

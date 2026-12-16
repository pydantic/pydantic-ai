---
description: "Resolve deferred tool calls inside a Pydantic AI run with HandleDeferredToolCalls: approve, deny or answer them from a handler, or hand a resume token to a person and wait in process or suspended and recorded by a durable engine such as Temporal, DBOS or AWS Lambda durable functions."
---

# Handle Deferred Tool Calls

[`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] is a [capability](overview.md) that adds no tool for the model. It resolves the [deferred tool calls](../deferred-tools.md) that other tools raise: tools that [require approval](../deferred-tools.md#human-in-the-loop-tool-approval), [external tools](../deferred-tools.md#external-tool-execution) and [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] calls, and the questions Pydantic AI Harness's [`AskUser`](../harness/ask-user.md) asks with `answerer=None`. Without it, the run ends with [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] output. With it, your handler resolves the calls and the same run continues: approved calls execute, denied ones are reported to the model, and external results and answers are filled in.

```python {title="handle_deferred_tool_calls.py"}
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults


async def handle_deferred(ctx: RunContext, requests: DeferredToolRequests) -> DeferredToolResults:
    return requests.build_results(approve_all=True)  # (1)!


agent = Agent('{{ openai:medium }}', capabilities=[HandleDeferredToolCalls(handle_deferred)])
```

1. Auto-approve every call that's waiting on approval. Real handlers typically inspect `requests.approvals` and `requests.calls` and decide per call: check a policy, ask an operator, or execute an external call.

## Two forms of handler

The handler is called with the run context and the pending [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests], and takes one of two forms:

- **`handler(ctx, requests)` answers in place.** It returns [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults] with results for some or all pending calls, or `None` to decline. The next deferred tool call handler gets what it leaves, and calls that no handler resolves end the run as `DeferredToolRequests` output as usual. It can be sync or async.
- **`handler(ctx, requests, token)` can also hand a resume token on.** A third required positional parameter selects this form. The handler answers in place the same way, or hands the token to whoever will answer and returns `None`. The run then waits until the token is resolved with the answer.

Use the first form when the handler decides without waiting on anything outside the process. In a [durable](../durable_execution/overview.md) run, it isn't recorded: when the engine replays the run, the handler runs again. Use the second form when the decision comes from outside, such as a person, or when a durable engine should record the answer. The handler then runs through [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event], which a durable engine can implement. The engine records the token and the answer, and suspends the execution until the answer arrives. Without a durable engine, the wait happens in your process.

Ending the run with `DeferredToolRequests` output and starting a new run with the answer, as [Deferred Tools](../deferred-tools.md) shows, remains an option when the run can't stay open while it waits and has no durable engine to keep it.

## A handler that takes a token

A handler that takes a token does one of two things:

- **Answer in place**: return the answer as `DeferredToolResults`, as a terminal prompt, a bot, a judge model or a policy does.
- **Hand the token on**: deliver the question and the token to where a person will see it and return `None`. That could be a Slack message with Approve and Deny buttons, an email with a link, or a row in a database table an admin UI lists. The answer comes back separately, through code you write elsewhere, such as the webhook behind the buttons, which resolves the token with it:
    - Without a durable engine, call [`resolve_external_event(token, answer)`][pydantic_ai.external_events.resolve_external_event] in the process the run is waiting in. To end the wait without an answer, call [`fail_external_event(token, reason)`][pydantic_ai.external_events.fail_external_event].
    - On Temporal, the token names the workflow: send the answer with [`resolve_external_event(client, token, answer)`][pydantic_ai.durable_exec.temporal.resolve_external_event] from `pydantic_ai.durable_exec.temporal`, or end the wait with [`fail_external_event(client, token, reason)`][pydantic_ai.durable_exec.temporal.fail_external_event]. See [The same agent on Temporal](#the-same-agent-on-temporal).
    - On DBOS, the token names the workflow too: send the answer with [`resolve_external_event(token, answer)`][pydantic_ai.durable_exec.dbos.resolve_external_event] from `pydantic_ai.durable_exec.dbos`, or end the wait with [`fail_external_event(token, reason)`][pydantic_ai.durable_exec.dbos.fail_external_event]. See [The same agent on DBOS](#the-same-agent-on-dbos).
    - On Prefect, the token names the flow run: store the answer with [`resolve_external_event(token, answer)`][pydantic_ai.durable_exec.prefect.resolve_external_event] from `pydantic_ai.durable_exec.prefect`, or end the wait with [`fail_external_event(token, reason)`][pydantic_ai.durable_exec.prefect.fail_external_event]. See [Waiting for approvals and answers](../durable_execution/prefect.md#waiting-for-approvals-and-answers).
    - On AWS Lambda durable functions, the token is a callback ID: send the answer with `SendDurableExecutionCallbackSuccess`, or end the wait with `SendDurableExecutionCallbackFailure`. See [Approvals](../harness/aws-lambda.md#approvals).

The handler can be sync or async; a sync function runs in a worker thread, like a sync tool. An answer it returns goes through its JSON form, as a resolved answer does, so the run sees the same value either way. In a durable run, the handler runs once, inside a durable unit that records its answer and isn't run again on replay. The engine can retry it when it fails, so make it return quickly and keep it idempotent, for example by keying the message or database row on the token. Anything that can take a while, such as a person, should answer through the token.

A token handler that wants to leave every call to later handlers returns empty results, `requests.build_results()`. Returning `None` would make the run wait for the token.

`requests.kind(tool_call_id)` tells you what each pending call waits for: an `'approval'`, an answer to a `'question'` (such as those `AskUser` asks), or an `'external'` result.

## Answering in place

This handler approves refunds up to $100 itself and denies the rest, recording who answered:

```python {title="deferred_tool_policy.py"}
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls


def refund_policy(ctx: RunContext, requests: DeferredToolRequests) -> DeferredToolResults:
    return requests.build_results(
        approvals={
            call.tool_call_id: requests.validated_args[call.tool_call_id]['amount'] <= 100
            for call in requests.approvals
        },
        answered_by={call.tool_call_id: 'refund-policy' for call in requests.approvals},
    )


agent = Agent('{{ openai:medium }}', capabilities=[HandleDeferredToolCalls(refund_policy)])


@agent.tool_plain(requires_approval=True)
def issue_refund(order_id: str, amount: int) -> str:
    return f'Refunded ${amount} for order {order_id}'


result = agent.run_sync('Refund order 1234, it arrived broken.')
print(result.output)
#> I've refunded $50 for order 1234.
```

`answered_by` is reported in the run's [`DeferredToolResultsEvent`][pydantic_ai.messages.DeferredToolResultsEvent], and recorded as given, whatever `include_content` is set to, as the `pydantic_ai.approval.answered_by` attribute of the `execute_tool` span of each approved call. A denied call doesn't execute, so it has no span. An instrumented run records its decision as a `pydantic_ai.approval.decision` event instead, as [Logfire](../logfire.md#approval-decisions) describes. If your app treats its user IDs as sensitive, pass an opaque ID. Pydantic AI does not check it.

To have a durable engine record the policy's answer, so a replay reuses it instead of deciding again, give the handler a `token` parameter: `def refund_policy(ctx, requests, token)`. It still answers in place.

## A round trip in one process

This FastAPI app hands the token on: it lists the pending approvals and resolves one when the approver posts a decision:

```python {title="deferred_tool_approval_endpoint.py"}
import asyncio
from datetime import timedelta

from fastapi import FastAPI

from pydantic_ai import Agent, DeferredToolRequests, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.external_events import resolve_external_event

pending: dict[str, DeferredToolRequests] = {}  # (1)!


def ask(ctx: RunContext, requests: DeferredToolRequests, token: str) -> None:
    pending[token] = requests  # (2)!


agent = Agent(
    '{{ openai:medium }}',
    capabilities=[HandleDeferredToolCalls(ask, timeout=timedelta(hours=1))],
)


@agent.tool_plain(requires_approval=True)
def issue_refund(order_id: str, amount: int) -> str:
    return f'Refunded ${amount} for order {order_id}'


app = FastAPI()


@app.get('/approvals')
async def list_approvals() -> dict[str, list[str]]:
    return {
        token: [f'{call.tool_name}({call.args_as_json_str()})' for call in requests.approvals]
        for token, requests in pending.items()
    }


@app.post('/approvals/{token}')
async def decide(token: str, approved: bool) -> None:
    requests = pending.pop(token)
    decision = {'approvals': {call.tool_call_id: approved for call in requests.approvals}}
    resolve_external_event(token, decision)  # (3)!


async def main():
    run = asyncio.create_task(agent.run('Refund order 1234, it arrived broken.'))
    while not pending:  # (4)!
        await asyncio.sleep(0.01)
    print(list((await list_approvals()).values()))
    #> [['issue_refund({"order_id":"1234","amount":50})']]
    [token] = pending
    await decide(token, approved=True)
    result = await run
    print(result.output)
    #> I've refunded $50 for order 1234.
```

1. The pending approvals, by token. A real app keeps them in a database, so an admin UI can list them.
2. Hands the question and the token on, and returns `None`: the answer arrives through the token.
3. Ends the wait the run is in. The run continues with the decision: the approved refund runs, and the model writes its reply.
4. Stands in for the approver, who opens the approvals page and clicks Approve, which posts to `/approvals/{token}`.

_(To run this example, add `asyncio.run(main())`; no other changes are needed.)_

The wait lives in the process: if the process restarts, the run and its wait are gone, and resolving the old token raises a [`UserError`][pydantic_ai.exceptions.UserError]. So does a token that is wrong, from another process, or already resolved, timed out or cancelled. For waits that must survive restarts, use a durable engine, or end the run with `DeferredToolRequests` output and store the conversation as [Pausing a conversation](../deferred-tools.md#pausing-a-conversation) shows.

## The same agent on AWS Lambda

Under AWS Lambda durable functions, add [`AWSLambdaDurability`](../harness/aws-lambda.md) and run the agent from a durable handler. The token is now a Lambda callback ID. The wait is recorded and suspends the execution, and the approval endpoint resolves the token through the Lambda API instead of `resolve_external_event`:

```python {title="deferred_tool_calls_lambda.py"}
import json
from datetime import timedelta
from typing import Any

import boto3
from aws_durable_execution_sdk_python import DurableContext, durable_execution
from pydantic_ai_harness.aws_lambda import AWSLambdaDurability, durable_agent_handler

from pydantic_ai import Agent, DeferredToolRequests, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls

lambda_client = boto3.client('lambda')


def ask(ctx: RunContext, requests: DeferredToolRequests, callback_id: str) -> None:
    ...  # (1)!


agent = Agent(
    '{{ bedrock:medium }}',
    name='support',
    capabilities=[AWSLambdaDurability(), HandleDeferredToolCalls(ask, timeout=timedelta(days=1))],
)


@agent.tool_plain(requires_approval=True)
def issue_refund(order_id: str, amount: int) -> str:
    return f'Refunded ${amount} for order {order_id}'


@durable_execution
@durable_agent_handler
async def handler(event: dict[str, Any], context: DurableContext) -> str:
    result = await agent.run(str(event['prompt']))
    return result.output


def decide(callback_id: str, tool_call_ids: list[str], approved: bool) -> None:  # (2)!
    decision = {'approvals': {tool_call_id: approved for tool_call_id in tool_call_ids}}
    lambda_client.send_durable_execution_callback_success(
        CallbackId=callback_id, Result=json.dumps(decision)
    )
```

1. Write the callback ID and `requests` to where the approver will see them, such as a DynamoDB table your admin UI lists, or a Slack message whose buttons carry the callback ID.
2. Runs in your approval endpoint, which can be another Lambda function or any service with permission to call `lambda:SendDurableExecutionCallbackSuccess`.

Run outside a durable handler, for example in local development, the same agent waits in process, and `resolve_external_event` resolves its token. A token handler that answers in place works the same on Lambda: its answer is recorded, and the execution continues without suspending.

## The same agent on Temporal

Under Temporal, add [`TemporalDurability`](../durable_execution/temporal.md) and run the agent from a workflow. The workflow records the answer and waits without holding a worker, for as long as the timeout allows. The token names the workflow, and the approval endpoint resolves it by signalling the workflow with [`resolve_external_event`][pydantic_ai.durable_exec.temporal.resolve_external_event] from `pydantic_ai.durable_exec.temporal`, which takes a Temporal client. The workflow declares no signal for it:

```python {title="support_agent.py"}
from datetime import timedelta

from temporalio.client import Client

from pydantic_ai import Agent, DeferredToolRequests, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.durable_exec.temporal import TemporalDurability, resolve_external_event


async def ask(ctx: RunContext, requests: DeferredToolRequests, token: str) -> None:
    ...  # (1)!


agent = Agent(
    '{{ openai:medium }}',
    name='support',
    capabilities=[
        TemporalDurability(),
        HandleDeferredToolCalls(ask, id='approvals', timeout=timedelta(days=1)),  # (2)!
    ],
)


@agent.tool_plain(requires_approval=True)
def issue_refund(order_id: str, amount: int) -> str:
    return f'Refunded ${amount} for order {order_id}'


async def decide(client: Client, token: str, tool_call_ids: list[str], approved: bool) -> None:  # (3)!
    decision = {'approvals': {tool_call_id: approved for tool_call_id in tool_call_ids}}
    await resolve_external_event(client, token, decision)
```

1. Write the token and `requests` to where the approver will see them, such as a database table your admin UI lists, or a Slack message whose buttons carry the token. The handler runs in an activity on the worker, from the worker's own agent, so it can do I/O with the worker's clients. It gets the worker-side context a tool gets: `ctx.deps` is serialized for it, and `ctx.messages` and `ctx.prompt` aren't on it.
2. The `id` runs the handler as the capability's own activity, `agent__support__capability__approvals__ask`. Without one it runs in a local activity, from the agent the workflow runs. The history records the `id`, so keep it stable.
3. Runs in your approval endpoint, with a client connected with [`PydanticAIPlugin`][pydantic_ai.durable_exec.temporal.PydanticAIPlugin] to the workflow's namespace.

The workflow lives in its own module and imports the agent under `workflow.unsafe.imports_passed_through()`:

```python {title="support_workflow.py" test="skip - Temporal workflow that imports the Temporal support_agent.py above, which the DBOS one of the same name replaces here" lint="skip"}
from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from support_agent import agent


@workflow.defn
class SupportWorkflow:
    @workflow.run
    async def run(self, prompt: str) -> str:
        result = await agent.run(prompt)
        return result.output
```

A token handler that answers in place works the same on Temporal: its answer is recorded, and the workflow continues without waiting. See [Waiting for approvals and answers](../durable_execution/temporal.md#waiting-for-approvals-and-answers) for what the workflow history records.

## Showing the wait in a stream

A run that waits for a token holds its stream open. Two [events](../deferred-tools.md#observing-deferred-tool-calls-in-a-stream) tell a stream consumer, such as a [UI adapter](../ui/overview.md) or an [`event_stream_handler`](../agent.md#streaming-events-and-final-output), that calls are waiting and when the wait ends, while the run is still waiting:

- [`DeferredToolCallsWaitStartEvent`][pydantic_ai.messages.DeferredToolCallsWaitStartEvent] is emitted when the handler has handed the token on by returning `None`, right before the run waits. It carries the `requests` that are still pending, which you can tell apart with [`requests.kind(tool_call_id)`][pydantic_ai.tools.DeferredToolRequests.kind], and the wait's `name`. It carries no token.
- [`DeferredToolCallsWaitEndEvent`][pydantic_ai.messages.DeferredToolCallsWaitEndEvent] is emitted when the wait ends, with the same `name`, the `tool_call_ids` the wait was for, and an `error` when it timed out or the token was failed. It comes before the answer is checked, so a frontend can clear the waiting calls even if the answer turns out to be invalid.

Neither event carries the token, on purpose: events reach every `event_stream_handler` and stream consumer, and a server that forwards raw events to a client would hand over the power to decide the calls. Match an end event to its start event by `name` and the tool call IDs. Neither event is emitted when the handler answers in place, when the token was already resolved by the time the handler returned, or when the run is cancelled while it waits. Events the run emitted before the wait started reach the stream first, and from then on events reach it as they're emitted, instead of after the wait.

This example resolves the token when the start event arrives, as an approval endpoint would on a decision from the frontend:

```python {title="deferred_tool_wait_events.py"}
from datetime import timedelta

from pydantic_ai import Agent, DeferredToolCallsWaitStartEvent, DeferredToolRequests, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.external_events import resolve_external_event

tokens: dict[str, str] = {}  # tool call ID -> resume token, kept on the server


def ask(ctx: RunContext, requests: DeferredToolRequests, token: str) -> None:
    for call in (*requests.approvals, *requests.calls):
        tokens[call.tool_call_id] = token  # (1)!


agent = Agent(
    '{{ openai:medium }}',
    capabilities=[HandleDeferredToolCalls(ask, timeout=timedelta(hours=1))],
)


@agent.tool_plain(requires_approval=True)
def issue_refund(order_id: str, amount: int) -> str:
    return f'Refunded ${amount} for order {order_id}'


async def main():
    kinds: list[str] = []
    async with agent.run_stream_events('Refund order 1234, it arrived broken.') as events:
        async for event in events:
            if event.event_kind.startswith(('deferred_', 'function_tool_result')):
                kinds.append(event.event_kind)
            if isinstance(event, DeferredToolCallsWaitStartEvent):  # (2)!
                approvals = event.requests.approvals
                decision = {'approvals': {call.tool_call_id: True for call in approvals}}
                resolve_external_event(tokens[approvals[0].tool_call_id], decision)
    for kind in kinds:
        print(kind)
        #> deferred_tool_requests
        #> deferred_tool_calls_wait_start
        #> deferred_tool_calls_wait_end
        #> deferred_tool_results
        #> function_tool_result
```

1. Hands the token on without answering, and keeps it on the server, keyed by tool call ID, which is enough for this one run. Tool call IDs can repeat across runs, so a server handling many runs stores each pending request under an ID of its own, such as a database row's, and authorizes and resolves the decision against that record. A real handler would also record where the question went, as [A round trip in one process](#a-round-trip-in-one-process) does.
2. The run is waiting now. A frontend would show the pending calls here, and your server would look up the token in its record of the pending request and resolve it once an approver it has authorized answers.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

Currently the events are emitted by the default in-process wait, in a run or a [realtime session](../realtime/events.md), and by Temporal with [`TemporalDurability`](../durable_execution/temporal.md#waiting-for-approvals-and-answers), where they're also published to the run's [Workflow Stream topic](../durable_execution/temporal.md#streaming-events-to-a-frontend-with-workflow-streams). On other engines that support waiting, the run waits without them.

!!! warning "Keep the token on the server"
    Whoever holds the token decides the calls, so it is never on a stream event. Don't forward it to a client, log it, or send it anywhere the handler wouldn't. Let the client answer by the ID your server gave the pending request, and look the token up on your server after checking that this user may decide those calls.

## The same agent on DBOS

Under DBOS, add [`DBOSDurability`](../durable_execution/dbos.md) and run the agent from a workflow. The workflow records the answer and waits for a DBOS message, for as long as the timeout allows, and a recovered workflow keeps waiting without asking again. The token names the workflow, and the approval endpoint resolves it by sending the workflow a message with [`resolve_external_event`][pydantic_ai.durable_exec.dbos.resolve_external_event] from `pydantic_ai.durable_exec.dbos`:

```python {title="support_agent.py"}
from datetime import timedelta

from dbos import DBOS

from pydantic_ai import Agent, DeferredToolRequests, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.durable_exec.dbos import DBOSDurability, resolve_external_event


async def ask(ctx: RunContext, requests: DeferredToolRequests, token: str) -> None:
    ...  # (1)!


agent = Agent(
    '{{ openai:medium }}',
    name='support',
    capabilities=[DBOSDurability(), HandleDeferredToolCalls(ask, timeout=timedelta(days=1))],
)


@agent.tool_plain(requires_approval=True)
def issue_refund(order_id: str, amount: int) -> str:
    return f'Refunded ${amount} for order {order_id}'


@DBOS.workflow()
async def support_workflow(prompt: str) -> str:
    result = await agent.run(prompt)
    return result.output


async def decide(token: str, tool_call_ids: list[str], approved: bool) -> None:  # (2)!
    decision = {'approvals': {tool_call_id: approved for tool_call_id in tool_call_ids}}
    await resolve_external_event(token, decision)
```

1. Write the token and `requests` to where the approver will see them, such as a database table your admin UI lists, or a Slack message whose buttons carry the token. The handler runs in a DBOS step in the workflow's process, so it can do I/O, and it gets the run's own context.
2. Runs in your approval endpoint, in a process that launched DBOS. Elsewhere, pass `client=DBOSClient(system_database_url=...)` for the application's system database.

A token handler that answers in place works the same on DBOS: its answer is recorded, and the workflow continues without waiting. See [Waiting for approvals and answers](../durable_execution/dbos.md#waiting-for-approvals-and-answers) for the steps the workflow records.

## Engines

How a handler that takes a token waits depends on where the run executes. A handler without a token is called the same way everywhere.

| Where the run executes | How it waits |
|---|---|
| A plain process | In the process; resolve the token with `resolve_external_event` |
| [Temporal](../durable_execution/temporal.md#waiting-for-approvals-and-answers) | A workflow condition; resolve the token with `resolve_external_event` from `pydantic_ai.durable_exec.temporal`, which signals the workflow |
| [DBOS](../durable_execution/dbos.md#waiting-for-approvals-and-answers) | A DBOS message the workflow receives; resolve the token with `resolve_external_event` from `pydantic_ai.durable_exec.dbos`, which sends it |
| [AWS Lambda durable functions](../harness/aws-lambda.md#approvals) | A Lambda callback; resolve it with `SendDurableExecutionCallbackSuccess` |
| [Absurd](../harness/absurd.md#waiting-for-approvals-and-answers) | An Absurd event; resolve the token with `resolve_external_event` from `pydantic_ai_harness.absurd`, which emits it |
| [Prefect](../durable_execution/prefect.md#waiting-for-approvals-and-answers) | Polling the Prefect API in the flow's process; resolve the token with `resolve_external_event` from `pydantic_ai.durable_exec.prefect`, which stores it as a flow run input |
| Other durable engines | Not supported yet: the engine refuses the wait, so a call that needs an answer fails the run with a `UserError`. Use a handler without a token, or end the run with `DeferredToolRequests` output instead |

The engine refuses rather than waiting in process because the wait has to be recorded. When the engine replays the run, for example after a worker restart, an unrecorded handler would run again: the person would be asked a second time and could answer differently than the answer the run already acted on. The replay would then diverge from the engine's recorded history (on an engine that replays a journal of steps, for example, steps recorded after the wait would no longer match). And when the process restarts, the wait and any answer sent to it would be lost.

Engine authors can add support as [Building a durable execution backend](../durable_execution/backends.md#waiting-for-external-events) describes.

## The answer

Answer with [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults], or resolve the token with its JSON form. Key it by the `tool_call_id`s of the pending calls in the `requests` passed to the handler. Every key is optional:

```json
{
  "approvals": {
    "call_1": true,
    "call_2": false,
    "call_3": {"kind": "tool-denied", "message": "Refunds over $100 need a manager."},
    "call_4": {"kind": "tool-approved", "override_args": {"amount": 100}}
  },
  "calls": {
    "call_5": {"status": "shipped"},
    "call_6": {"kind": "tool-failed", "message": "The warehouse API is down."}
  },
  "metadata": {"call_1": {"ticket": "OPS-12"}},
  "answered_by": {"call_1": "alice"}
}
```

- An approval is one of:
    - `true`;
    - `false`, which denies the call with the default message;
    - a [`ToolDenied`][pydantic_ai.tools.ToolDenied] with the `message` the model is shown;
    - a [`ToolApproved`][pydantic_ai.tools.ToolApproved] with `override_args` to run the tool with instead of the model's arguments.
- An external call's result or a question's answer is any JSON value the model is shown, or a [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] (`"kind": "tool-failed"`) or [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] (`"kind": "model-retry"`).
- A JSON value is data: one shaped like a file reaches the model as the data it is. A serialized [`ToolReturn`][pydantic_ai.messages.ToolReturn] (`"kind": "tool-return"`) holds files only at the paths its `file_positions` lists, as `DeferredToolResults` dumps it, and they load as [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] lets a client send a file: an HTTP(S) URL with `force_download` reset, or inline binary content. An uploaded file or a provider file URL is dropped. A serialized `ToolReturn` without `file_positions`, as earlier versions wrote one, still rebuilds its files by their rules, under the same file rules, and warns once with a `PydanticAIDeprecationWarning`: in v3 its values will load as data, so list its files under `file_positions`, or pass a `ToolReturn` object.
- `metadata` reaches the tool as [`RunContext.tool_call_metadata`][pydantic_ai.tools.RunContext.tool_call_metadata].
- `answered_by` says who answered each call, and is reported in the run's `DeferredToolResultsEvent` and on the `execute_tool` span of an approved call.

Whoever can resolve the token decides the calls. That includes their arguments, through `override_args`, the `metadata` tools read, and the `answered_by` the run reports. So a tool must not treat `metadata` or `answered_by` as proof of who approved. Pydantic AI checks only the answer's shape and that it names pending calls. In process and on AWS Lambda, treat the token as a bearer credential. On Temporal, the token is in the workflow history, so the boundary is permission to signal the workflow; see [Waiting for approvals and answers](../durable_execution/temporal.md#waiting-for-approvals-and-answers). On DBOS, the token is in the workflow's recorded steps, so the boundary is access to the application's system database, through which anyone can send the workflow a message; see [Waiting for approvals and answers](../durable_execution/dbos.md#waiting-for-approvals-and-answers). On Prefect, the token is in the flow's task results, so the boundary is permission to create flow run inputs; see [Waiting for approvals and answers](../durable_execution/prefect.md#waiting-for-approvals-and-answers). Either way, authorize the approver in the code that resolves it.

From Python, build the answer as a `DeferredToolResults` and serialize it:

```python {title="deferred_tool_decision.py"}
from pydantic import TypeAdapter

from pydantic_ai import DeferredToolResults, ToolDenied

decision = DeferredToolResults(approvals={'call_1': True, 'call_3': ToolDenied('Refunds over $100 need a manager.')})
print(TypeAdapter(DeferredToolResults).dump_json(decision).decode())
"""
{"calls":{},"approvals":{"call_1":true,"call_3":{"message":"Refunds over $100 need a manager.","kind":"tool-denied"}},"metadata":{},"answered_by":{}}
"""
```

An answer doesn't have to cover every pending call. The calls it leaves out stay pending, and the run ends with them as its `DeferredToolRequests` output. That fails the run unless `DeferredToolRequests` is in the agent's `output_type`. An answer through the token that is not valid `DeferredToolResults`, or that names a call that is not pending (an answer sent for an earlier wait, say), fails the run with a [`UserError`][pydantic_ai.exceptions.UserError]. In a durable run the answer is already recorded, so a replay fails the same way.

## Timeouts and names

`timeout` and `name` configure the wait, so they need a handler that takes a token. Passing them with a handler that doesn't raises a [`UserError`][pydantic_ai.exceptions.UserError].

`timeout` bounds the wait. The wait can end without an answer in two ways: the timeout elapses, or the token is resolved with a failure. Either way, every pending approval is denied and every pending external call fails, with the message `No decision on this tool call arrived: <reason>`. The run then continues, so the model can tell the user what happened. In process, the timeout also bounds the handler: an async handler still running when it elapses is cancelled. Without a `timeout`, an in-process wait has no limit, and a durable one lasts as long as the engine allows, which on Temporal is the workflow's execution timeout, on DBOS a hundred years (its receive takes a finite timeout), on AWS Lambda the execution timeout and on Absurd until the event arrives.

`name` names the wait in a durable engine's history, `'deferred_tool_calls'` by default. On AWS Lambda, `HandleDeferredToolCalls(ask, name='approve_refund')` names the callback `{agent}__external_event.approve_refund` and the step that calls `ask` `{agent}__external_event.approve_refund.ask`. Keep it stable across deployments. On Temporal, it summarizes the timer that bounds the wait and, for a handler without an `id`, the local activity that calls it. On DBOS, it names the step that draws the token, `{agent}__external_event.approve_refund`, and the step that calls `ask`, `{agent}__external_event.approve_refund.ask`; DBOS raises `DBOSUnexpectedStepError` when a recovered workflow finds a step under another name. On Absurd, it names the event step `{agent}__external_event.approve_refund`, as the [Absurd page](../harness/absurd.md#waiting-for-approvals-and-answers) describes.

## Composition

Several deferred tool call handlers can share an agent. Each gets the calls the ones before it left pending.

- A handler without a token keeps the position you list it in.
- A handler that takes a token orders itself [innermost](custom.md#ordering), so it is only asked about what every other handler left pending, wherever it is listed. Those other handlers include a `HandleDeferredToolCalls` that auto-approves read-only tools, Pydantic AI Harness's [`ApprovalReviewer`](../harness/approval-reviewer.md) that approves low-risk calls on the person's behalf, and its [`AskUser`](../harness/ask-user.md) that answers its own questions with its answerer.

`HandleDeferredToolCalls` emits no telemetry of its own. The run's [`DeferredToolRequestsEvent`][pydantic_ai.messages.DeferredToolRequestsEvent] and [`DeferredToolResultsEvent`][pydantic_ai.messages.DeferredToolResultsEvent] mark the handler in the event stream, and a durable engine's execution history shows a wait.

[`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream] also gives the handlers a call to a tool declared with `requires_approval=True` or as external before ending the run on it, unless the model streamed text before the call: the run then ends on the unresolved [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests], or raises a `UserError` if `DeferredToolRequests` isn't in the agent's `output_type`.

See [Resolving deferred calls with a handler](../deferred-tools.md#resolving-deferred-calls-with-a-handler) for how this fits into the wider deferred-tools flow.

## Migrating from `RequestInput`

`RequestInput` is deprecated. `RequestInput(ask, timeout=..., name=...)` is `HandleDeferredToolCalls(ask, timeout=..., name=...)`: an `ask` that takes `(ctx, requests, token)` is a handler that takes a token, and works the same. `RequestInput` passes the token whatever `ask`'s signature, but `HandleDeferredToolCalls` only passes it to a handler whose third positional parameter is required. If `ask` declares the token with a default or as `*args`, make it a required parameter when you switch, or the handler is called without a token and its `None` declines instead of waiting. `RequestInput` keeps working, with a deprecation warning, until the next major version.

## Waiting for other external events

A handler that takes a token is built on [`wait_for_external_event`][pydantic_ai.external_events.wait_for_external_event], which you can call yourself to wait for any JSON payload, in or outside an agent run:

```python {title="wait_for_review.py"}
from datetime import timedelta

from pydantic_ai.external_events import resolve_external_event, wait_for_external_event


def send_review_request(token: str) -> None:
    resolve_external_event(token, {'verdict': 'publish'})  # (1)!


async def main():
    review = await wait_for_external_event(
        'editor_review', ask=send_review_request, timeout=timedelta(hours=4)
    )
    print(review)
    #> {'verdict': 'publish'}
```

1. Resolves the token right away to keep the example short. A real `ask` sends the token to the editor and returns `None`, and your review UI resolves it later. An `ask` that can answer itself returns the payload instead.

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

`wait_for_external_event` raises [`ExternalEventError`][pydantic_ai.external_events.ExternalEventError] when the timeout elapses or the token is resolved with a failure. Don't call it from a tool that runs in a durable unit: the wait has to be recorded by the run itself, so it raises a `UserError` there. In the agent runs of a durable engine that doesn't support waiting, the engine refuses it with a `UserError` too.

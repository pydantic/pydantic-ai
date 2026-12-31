---
description: "Serve Pydantic AI agents to CopilotKit and other AG-UI frontends, with streamed events, frontend tools, shared state, tool approval interrupts and Slack bots."
---

# Agent-User Interaction (AG-UI) Protocol

The [Agent-User Interaction (AG-UI) Protocol](https://docs.ag-ui.com/introduction) is an open standard introduced by the
[CopilotKit](https://webflow.copilotkit.ai/blog/introducing-ag-ui-the-protocol-where-agents-meet-users)
team that standardises how frontend applications communicate with AI agents, with support for streaming, frontend tools, shared state, and custom events.

!!! note
    The AG-UI integration was originally built by the team at [Rocket Science](https://www.rocketscience.gg/) and contributed in collaboration with the Pydantic AI and CopilotKit teams. Thanks Rocket Science!

## Installation

The only dependencies are:

- [ag-ui-protocol](https://docs.ag-ui.com/introduction): to provide the AG-UI types and encoder.
- [starlette](https://starlette.dev/): to handle [ASGI](https://asgi.readthedocs.io/en/latest/) requests from a framework like FastAPI.

You can install Pydantic AI with the `ag-ui` extra to ensure you have all the
required AG-UI dependencies:

```bash
pip/uv-add 'pydantic-ai-slim[ag-ui]'
```

To run the examples you'll also need:

- [uvicorn](https://uvicorn.dev) or another ASGI compatible server

```bash
pip/uv-add uvicorn
```

## Usage

There are three ways to run a Pydantic AI agent based on AG-UI run input with streamed AG-UI events as output, from most to least flexible. If you're using a Starlette-based web framework like FastAPI, you'll typically want to use the second method.

1. The [`AGUIAdapter.run_stream()`][pydantic_ai.ui.ag_ui.AGUIAdapter.run_stream] method, when called on an [`AGUIAdapter`][pydantic_ai.ui.ag_ui.AGUIAdapter] instantiated with an agent and an AG-UI [`RunAgentInput`](https://docs.ag-ui.com/sdk/python/core/types#runagentinput) object, will run the agent and return a stream of AG-UI events. It also takes optional [`Agent.iter()`][pydantic_ai.agent.Agent.iter] arguments including `deps`. Use this if you're using a web framework not based on Starlette (e.g. Django or Flask) or want to modify the input or output some way.
2. The [`AGUIAdapter.dispatch_request()`][pydantic_ai.ui.ag_ui.AGUIAdapter.dispatch_request] class method takes an agent and a Starlette request (e.g. from FastAPI) coming from an AG-UI frontend, and returns a streaming Starlette response of AG-UI events that you can return directly from your endpoint. It also takes optional [`Agent.iter()`][pydantic_ai.agent.Agent.iter] arguments including `deps`, that you can vary for each request (e.g. based on the authenticated user). This is a convenience method that combines [`AGUIAdapter.from_request()`][pydantic_ai.ui.ag_ui.AGUIAdapter.from_request], [`AGUIAdapter.run_stream()`][pydantic_ai.ui.ag_ui.AGUIAdapter.run_stream], and [`AGUIAdapter.streaming_response()`][pydantic_ai.ui.ag_ui.AGUIAdapter.streaming_response].
3. Build a stand-alone [`Starlette`](https://starlette.dev/applications/) app with a single `/` route that calls [`AGUIAdapter.dispatch_request()`][pydantic_ai.ui.ag_ui.AGUIAdapter.dispatch_request]. The same Starlette app can be [mounted](https://fastapi.tiangolo.com/advanced/sub-applications/) at a path in an existing FastAPI app.

When a run ends in [first-party cancellation](../agent.md#cancelling-a-run) — `ctx.cancel()`, `AgentRun.cancel()`, a [`CancellationToken`][pydantic_ai.CancellationToken] your server wires to a cancel endpoint, or a [`timeout=`](../timeouts.md#bounding-a-whole-run) running out — the adapter closes any open text or tool events and emits `RUN_FINISHED`, marked `cancelled` for clients that support it (see [Protocol version compatibility](#protocol-version-compatibility)). Cancellation is never reported as `RUN_ERROR`, unless the `on_cancel` callback raises: the stream then ends with `RUN_ERROR` in place of `RUN_FINISHED`, as it does when `on_complete` raises (see [Usage with Starlette/FastAPI](./overview.md#usage-with-starlettefastapi)). Nor does `RUN_FINISHED` follow a `RUN_ERROR` event that `on_complete` or `on_cancel` yields. Pass an `on_cancel` callback (see the `run_stream()` example below) to persist the resumable message history from [`RunCancelled.all_messages()`][pydantic_ai.exceptions.RunCancelled.all_messages].

!!! note "Client disconnects are external cancellation"
    A client that disconnects (or aborts its request) is seen by the server as an external `asyncio.CancelledError` rather than a first-party cancellation (see [the two kinds of cancellation](../agent.md#cancelling-a-run)), so that `RUN_FINISHED` and `on_cancel` do not fire on a disconnect. To observe a stop gesture this way, keep the stream connected and cancel the run first-party via a [`CancellationToken`][pydantic_ai.CancellationToken] triggered from a separate cancel endpoint. To have `on_cancel` fire on a disconnect itself, as a server that stores partial turns needs, [detach the run from the request](./overview.md#handling-a-client-disconnect).

### Handle run input and output directly

This example uses [`AGUIAdapter.run_stream()`][pydantic_ai.ui.ag_ui.AGUIAdapter.run_stream] and performs its own request parsing and response generation.
This can be modified to work with any web framework.

```py {title="run_ag_ui.py"}
import json
from http import HTTPStatus

from fastapi import FastAPI
from fastapi.requests import Request
from fastapi.responses import Response, StreamingResponse
from pydantic import ValidationError

from pydantic_ai import Agent, RunCancelled
from pydantic_ai.ui import SSE_CONTENT_TYPE
from pydantic_ai.ui.ag_ui import AGUIAdapter

agent = Agent('{{ openai:medium }}', instructions='Be fun!')

app = FastAPI()


async def on_cancel(cancelled: RunCancelled) -> None:
    messages = cancelled.all_messages()  # the resumable history to persist
    print(f'cancelled after {len(messages)} messages')


@app.post('/')
async def run_agent(request: Request) -> Response:
    accept = request.headers.get('accept', SSE_CONTENT_TYPE)
    try:
        run_input = AGUIAdapter.build_run_input(await request.body())  # (1)
    except ValidationError as e:
        return Response(
            content=json.dumps(e.json()),
            media_type='application/json',
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
        )

    adapter = AGUIAdapter(agent=agent, run_input=run_input, accept=accept)
    event_stream = adapter.run_stream(on_cancel=on_cancel)  # (2)

    sse_event_stream = adapter.encode_stream(event_stream)
    return StreamingResponse(sse_event_stream, media_type=accept) # (3)
```

1. [`AGUIAdapter.build_run_input()`][pydantic_ai.ui.ag_ui.AGUIAdapter.build_run_input] takes the request body as bytes and returns an AG-UI [`RunAgentInput`](https://docs.ag-ui.com/sdk/python/core/types#runagentinput) object. You can also use the [`AGUIAdapter.from_request()`][pydantic_ai.ui.ag_ui.AGUIAdapter.from_request] class method to build an adapter directly from a request.
2. [`AGUIAdapter.run_stream()`][pydantic_ai.ui.ag_ui.AGUIAdapter.run_stream] runs the agent and returns a stream of AG-UI events. It supports the same optional arguments as [`Agent.run_stream_events()`](../agent.md#running-agents), including `deps`. You can also use [`AGUIAdapter.run_stream_native()`][pydantic_ai.ui.ag_ui.AGUIAdapter.run_stream_native] to run the agent and return a stream of Pydantic AI events instead, which can then be transformed into AG-UI events using [`AGUIAdapter.transform_stream()`][pydantic_ai.ui.ag_ui.AGUIAdapter.transform_stream].
3. [`AGUIAdapter.encode_stream()`][pydantic_ai.ui.ag_ui.AGUIAdapter.encode_stream] encodes the stream of AG-UI events as strings according to the accept header value. You can also use [`AGUIAdapter.streaming_response()`][pydantic_ai.ui.ag_ui.AGUIAdapter.streaming_response] to generate a streaming response directly from the AG-UI event stream returned by `run_stream()`.

Since `app` is an ASGI application, it can be used with any ASGI server:

```shell
uvicorn run_ag_ui:app
```

This will expose the agent as an AG-UI server, and your frontend can start sending requests to it.

### Handle a Starlette request

This example uses [`AGUIAdapter.dispatch_request()`][pydantic_ai.ui.ag_ui.AGUIAdapter.dispatch_request] to directly handle a FastAPI request and return a response. Something analogous to this will work with any Starlette-based web framework.

```py {title="handle_ag_ui_request.py"}
from fastapi import FastAPI, HTTPException
from starlette.requests import Request
from starlette.responses import Response

from pydantic_ai import Agent
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.ui.ag_ui import AGUIAdapter

agent = Agent('{{ openai:medium }}', instructions='Be fun!')

app = FastAPI()

store = InMemoryConversationStore()  # (1)!


def authenticated_user_id(request: Request) -> str:
    """Replace with your own authentication: return the signed-in user's stable ID, or reject the request."""
    raise HTTPException(status_code=401)


@app.post('/')
async def run_agent(request: Request) -> Response:
    user_id = authenticated_user_id(request)  # (2)!
    return await AGUIAdapter.dispatch_request(
        request,
        agent=agent,
        conversation_store=store,  # (3)!
        conversation_scope=user_id,
    )  # (4)!
```

1. Use a database-backed store in production; see [Persistence](../persistence.md).
2. The signed-in user's stable ID from your own authentication, never an ID the client sends: the scope is what keeps one user from reading or appending to another's conversation.
3. The default `request_limit` of 50 counts model requests across the whole conversation, not each turn, and a failed run isn't saved, so a conversation that reaches it can't continue. Pass `usage_limits` sized for a whole chat; see [Usage limits](./overview.md#saving-to-a-conversation-store). Whether the default should cap a whole stored conversation is an open question: [#16915](https://github.com/pydantic/pydantic-ai/issues/16915).
4. This method essentially does the same as the previous example, but it's more convenient to use when you're already using a Starlette/FastAPI app, and the `conversation_store` [keeps the history on the server](#keeping-the-history-on-the-server), which we recommend over letting the frontend hold it.

Since `app` is an ASGI application, it can be used with any ASGI server:

```shell
uvicorn handle_ag_ui_request:app
```

This will expose the agent as an AG-UI server, and your frontend can start sending requests to it.

### Stand-alone ASGI app

When you don't already have a Starlette/FastAPI app to mount the route on, build a minimal [`Starlette`](https://starlette.dev/applications/) app whose single `/` route calls [`AGUIAdapter.dispatch_request()`][pydantic_ai.ui.ag_ui.AGUIAdapter.dispatch_request]:

```py {title="ag_ui_app.py"}
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from pydantic_ai import Agent
from pydantic_ai.ui.ag_ui import AGUIAdapter

agent = Agent('{{ openai:medium }}', instructions='Be fun!')


async def run_agent(request: Request) -> Response:
    return await AGUIAdapter.dispatch_request(request, agent=agent)


app = Starlette(routes=[Route('/', run_agent, methods=['POST'])])
```

Since `app` is an ASGI application, it can be used with any ASGI server:

```shell
uvicorn ag_ui_app:app
```

This will expose the agent as an AG-UI server, and your frontend can start sending requests to it.

## Design

The Pydantic AI AG-UI integration supports all features of the spec:

- [Events](https://docs.ag-ui.com/concepts/events)
- [Messages](https://docs.ag-ui.com/concepts/messages)
- [State Management](https://docs.ag-ui.com/concepts/state)
- [Tools](https://docs.ag-ui.com/concepts/tools)

The integration receives messages in the form of a
[`RunAgentInput`](https://docs.ag-ui.com/sdk/python/core/types#runagentinput) object
that describes the details of the requested agent run including message history, state, and available tools.

These are converted to Pydantic AI types and passed to the agent's run method. Events from the agent, including tool calls, are converted to AG-UI events and streamed back to the caller as Server-Sent Events (SSE).

A user request may require multiple round trips between client UI and Pydantic AI
server, depending on the tools and events needed.

## Features

### State management

The integration provides full support for
[AG-UI state management](https://docs.ag-ui.com/concepts/state), which enables
real-time synchronization between agents and frontend applications.

In the example below we have document state which is shared between the UI and
server using the [`StateDeps`][pydantic_ai.ui.StateDeps] [dependencies type](../dependencies.md) that can be used to automatically
validate state contained in [`RunAgentInput.state`](https://docs.ag-ui.com/sdk/js/core/types#runagentinput) using a Pydantic `BaseModel` specified as a generic parameter.

!!! note "Custom dependencies type with AG-UI state"
    If you want to use your own dependencies type to hold AG-UI state as well as other things, it needs to implement the
    [`StateHandler`][pydantic_ai.ui.StateHandler] protocol, meaning it needs to be a [dataclass](https://docs.python.org/3/library/dataclasses.html) with a non-optional `state` field. This lets Pydantic AI ensure that state is properly isolated between requests by building a new dependencies object each time.

    If the `state` field's type is a Pydantic `BaseModel` subclass, the raw state dictionary on the request is automatically validated. If not, you can validate the raw value yourself in your dependencies dataclass's `__post_init__` method.

    If AG-UI state is provided but your dependencies do not implement [`StateHandler`][pydantic_ai.ui.StateHandler], Pydantic AI will emit a warning and ignore the state. Use [`StateDeps`][pydantic_ai.ui.StateDeps] or a custom [`StateHandler`][pydantic_ai.ui.StateHandler] implementation to receive and validate the incoming state.


```python {title="ag_ui_state.py"}
from dataclasses import replace

from pydantic import BaseModel
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from pydantic_ai import Agent
from pydantic_ai.ui import StateDeps
from pydantic_ai.ui.ag_ui import AGUIAdapter


class DocumentState(BaseModel):
    """State for the document being written."""

    document: str = ''


agent = Agent(
    '{{ openai:medium }}',
    instructions='Be fun!',
    deps_type=StateDeps[DocumentState],
)
deps = StateDeps(DocumentState())


async def run_agent(request: Request) -> Response:
    # `dispatch_request` mutates `deps.state` from the request, so give each request its own copy.
    return await AGUIAdapter.dispatch_request(request, agent=agent, deps=replace(deps))


app = Starlette(routes=[Route('/', run_agent, methods=['POST'])])
```

Since `app` is an ASGI application, it can be used with any ASGI server:

```bash
uvicorn ag_ui_state:app --host 0.0.0.0 --port 9000
```

### Tools

AG-UI frontend tools are seamlessly provided to the Pydantic AI agent, enabling rich
user experiences with frontend user interfaces.

### Context

Alongside messages, an AG-UI client can send a `context` array of `description`/`value` pairs describing things it considers relevant to the run: the originating platform, the requesting user, or a channel's standing instructions. Every entry is a claim the client made — it can send any `description`/`value` it likes — so they describe a request, they never establish who is making it.

These entries are not passed to the model automatically, and they don't belong in [instructions][pydantic_ai.agent.Agent.instructions]. Instructions carry operator authority — they're treated as *your* instruction to the model — so building them out of text a client sent lets a prompt injection inherit that authority. Delivering them as data denies them that authority but doesn't make them safe: they're still indirect prompt-injection input, so scope and re-authorize side-effecting tools from `deps` your server established, never from an entry's `description` or `value`. See [Mid-conversation system prompts](../message-history.md#mid-conversation-system-prompts) and the [trust model](./overview.md#trust-model-for-client-submitted-messages).

Read the entries off `adapter.run_input.context` and deliver them to the model as **data**. Facts your server established — the authenticated user, the workspace — are what go in instructions:

```py {title="ag_ui_context.py"}
from dataclasses import dataclass

from ag_ui.core import Context
from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import Response

from pydantic_ai import Agent, RunContext
from pydantic_ai.ui.ag_ui import AGUIAdapter


@dataclass
class ChannelDeps:
    workspace: str  # (1)!
    context: list[Context]  # (2)!


agent = Agent('{{ openai:medium }}', deps_type=ChannelDeps)
app = FastAPI()


@agent.instructions
def workspace(ctx: RunContext[ChannelDeps]) -> str:
    return f'You are answering in the {ctx.deps.workspace} workspace.'


@agent.tool
def frontend_context(ctx: RunContext[ChannelDeps]) -> list[str]:
    """Context the frontend says is relevant to this conversation."""
    return [f'{entry.description}: {entry.value}' for entry in ctx.deps.context]


def authenticated_workspace(request: Request) -> str:
    """Whatever your auth layer already established — a session, a signed token, an API key."""
    ...


@app.post('/')
async def run_agent(request: Request) -> Response:
    adapter = await AGUIAdapter[ChannelDeps, str].from_request(request, agent=agent)
    deps = ChannelDeps(workspace=authenticated_workspace(request), context=adapter.run_input.context or [])
    return adapter.streaming_response(adapter.run_stream(deps=deps))
```

1. Established by your server, so it can shape how the agent behaves.
2. Sent by the client, so it reaches the model as tool output the agent can read — never as an instruction.

To let a client-supplied fact change how the agent behaves, authenticate it first: verify the caller or channel, look up the policy *your* server holds for it, and write the instruction from that. The entry itself stays data.

Anything that isn't meant for the model at all — a Slack channel ID, a locale — is better carried in `forwardedProps`, which the adapter passes through untouched as `adapter.run_input.forwarded_props`. Validating it proves shape, not identity: who the user is, what tenant they're in, and what they're allowed to do come from authenticated server state.

When the agent's events reach you outside the request that serves the frontend, there's no run input to read them off at all — see ["Encoding events without a request"](./overview.md#encoding-events-without-a-request), where [`AGUIEventStream.thread_id`][pydantic_ai.ui.ag_ui.AGUIEventStream.thread_id] and [`run_id`][pydantic_ai.ui.ag_ui.AGUIEventStream.run_id] take over as the source of the identity the protocol requires.

`context`, `forwardedProps` and `parentRunId` are read straight off [`run_input`][pydantic_ai.ui.UIAdapter.run_input] rather than through adapter properties of their own. The adapter's properties — `messages`, `toolset`, `state`, `conversation_id`, `deferred_tool_results` — are the concepts every UI protocol shares and that the adapter itself feeds into the agent run. These three are AG-UI-specific and consumed only by your code, so they stay on the protocol object where their types are the protocol's own. The one exception is a `pydanticAiEntryId` key in `forwardedProps`, which the adapter reads as [`conversation_entry_id`][pydantic_ai.ui.UIAdapter.conversation_entry_id] to [reject a turn from a tab the stored conversation has moved on from](./overview.md#keeping-the-history-on-the-server).

### Tool approval (interrupts)

Tools declared with `requires_approval=True` map onto AG-UI's [interrupt-aware run lifecycle](https://docs.ag-ui.com/concepts/interrupts). When the model proposes such a call, the run pauses and the adapter ends the SSE stream with a `RUN_FINISHED` event whose `outcome.type` is `"interrupt"` and whose `outcome.interrupts[]` describes each pending approval. The client renders an approval UI from that list and POSTs the next `RunAgentInput` with a `resume[]` array of `ResumeEntry` items addressing each interrupt.

The mapping the adapter applies (matching the AG-UI Python SDK field names):

| AG-UI direction         | Pydantic AI source / sink                                                                                       |
| ----------------------- | --------------------------------------------------------------------------------------------------------------- |
| `Interrupt.reason`      | Always `"tool_call"` for `requires_approval=True` tools                                                         |
| `Interrupt.tool_call_id`| The `ToolCallPart.tool_call_id` of the proposed call                                                            |
| `Interrupt.id`          | `f"int-{tool_call_id}"` (round-trips back to `tool_call_id` on resume)                                          |
| `Interrupt.message`     | `Approve <tool_name>(<args>)?`: each argument the model sent, as JSON, with the value the tool will receive from [`DeferredToolRequests.validated_args`][pydantic_ai.tools.DeferredToolRequests.validated_args]. A default and an argument a validation hook added stay on the server, at any depth; an argument whose validated value can't be matched to it, such as one under a validation alias, shows the model's value |
| `Interrupt.metadata`    | `DeferredToolRequests.metadata.get(tool_call_id)`                                                               |
| `ResumeEntry.payload`   | `{ "approved": bool, "editedArgs"?: object, "reason"?: string }`, validated against `Interrupt.response_schema`; omitting either optional field or sending it as `null` is accepted |
| `payload.approved=True` | [`ToolApproved`][pydantic_ai.tools.ToolApproved]                                                                |
| `payload.editedArgs`    | [`ToolApproved.override_args`][pydantic_ai.tools.ToolApproved.override_args] (fully replaces the proposed args) |
| `payload.approved=False`| [`ToolDenied`][pydantic_ai.tools.ToolDenied] with `message=payload.reason`                                      |
| `status="cancelled"`    | [`ToolDenied`][pydantic_ai.tools.ToolDenied] with `message="Cancelled by user."` regardless of payload          |
| A payload that fails validation, an `interruptId` repeated with different answers, an `interruptId` that maps to no call the agent proposed, or a `resume[]` that leaves a pending tool call without a result | A `RUN_ERROR` event that ends the run — see below |

A payload that doesn't validate against the advertised `Interrupt.response_schema` is a protocol error, not an outcome the user chose, so the run ends with a `RUN_ERROR` event naming the offending interrupt. This is the spec's prescribed outcome once an agent validates against `responseSchema` ("Agents should handle missing or invalid resume payloads via `RunError`, not silent failures"), and it means a client-side serialization bug — a double-encoded `editedArgs`, a stringly-typed `approved` — is reported rather than looking to the user like the tool was denied. `approved` is required, so a payload that omits it is invalid too: send `approved: false` explicitly to deny, and to have your `reason` reach the model. One invalid entry fails the whole run, so no sibling approval in the same `resume[]` is applied. An `interruptId` that appears more than once with different answers, such as `approved: false` and then `approved: true`, ends the run the same way, since no single answer can be taken from them; repeating the same answer is accepted. An `interruptId` without the `int-` prefix the adapter assigned can't be mapped back to a tool call id at all, so it ends the run the same way. A prefixed id that matches no tool call the agent proposed ends the run the same way, since the agent rejects a result for a call it never made. With [`manage_message_history='server'`](overview.md#keeping-the-history-on-the-server), which is recommended for approval-gated tools, the adapter checks this itself against the stored history before the run starts: every entry has to answer a tool call that history is waiting on, so an entry for a call that isn't pending, including one that was already answered, ends the run with a `RUN_ERROR` and no tool runs.

A `resume[]` that leaves a pending tool call without a result ends the run the same way, before any tool runs: the spec requires a `resume` to address every open interrupt, and this adapter applies the same rule to every pending call at the end of a client-held history, including a deferred call awaiting its result, so the answered siblings don't run either. A call to a frontend tool is excluded, since a tool message answers those. A turn can mix approvals with a server-side call that deferred its execution ([`CallDeferred`](../deferred-tools.md#external-tool-execution)); supply that call's result as a tool message sent with the `resume`, in your own [`deferred_tool_results`](../deferred-tools.md#human-in-the-loop-tool-approval) passed to the run method (which then has to cover the approvals too, since it replaces the client's answers), or in a history kept on the server, where the stored result answers it. Without a `resume`, unresolved calls at the end of a client-held history are stripped as before, with a warning.

A validation failure stops the run before the agent resumes, so it never results in the tool running. Note that this is a guard against a *malformed* response, not an authorization boundary against the client — see [Trust model for client-submitted messages](overview.md#trust-model-for-client-submitted-messages).

This whole mapping applies to the `resume[]` the client sends. If you follow the trust-model advice and pass your own `deferred_tool_results` to the run method instead, the entries in the client's `resume[]` are neither read nor validated — including a malformed one, which is then not reported — but a non-empty `resume` still makes the check above apply: every pending tool call needs a result, and yours have to cover the approvals too, since they replace the client's answers.

The agent must include [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] in its `output_type` so the run can pause cleanly instead of erroring on the proposed call:

```python {title="ag_ui_tool_approval.py"}
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from pydantic_ai import Agent
from pydantic_ai.tools import DeferredToolRequests
from pydantic_ai.ui.ag_ui import AGUIAdapter

agent = Agent('{{ openai:medium }}', output_type=[str, DeferredToolRequests])


@agent.tool_plain(requires_approval=True)
def delete_file(path: str) -> str:
    """Delete a file. Pauses on a `RUN_FINISHED` interrupt outcome until the user approves."""
    return f'deleted {path}'


async def run_agent(request: Request) -> Response:
    return await AGUIAdapter.dispatch_request(request, agent=agent)


app = Starlette(routes=[Route('/', run_agent, methods=['POST'])])
```

On the resumed turn the agent re-executes the tool against the **original** `tool_call_id`, so only a `TOOL_CALL_RESULT` event is emitted for that id — no fresh `TOOL_CALL_START`. This preserves the audit trail the AG-UI spec requires.

See [Deferred tools and human-in-the-loop tool approval](../deferred-tools.md) for the underlying Pydantic AI primitive that also works outside AG-UI.

!!! note "Version requirement"
    Interrupts require `ag-ui-protocol >= 0.1.19` ([PR #1569](https://github.com/ag-ui-protocol/ag-ui/pull/1569)). On older installs the adapter silently falls back to emitting a bare `RUN_FINISHED` event without an outcome, and `resume[]` is ignored even if a client sends it.

### Events

To send events to the client while a run is in progress — for example progress updates from a long-running tool — emit a [`CustomEvent`](../agent.md#custom-events) via [`ctx.emit()`][pydantic_ai.tools.RunContext.emit]:

```python {title="ag_ui_custom_events.py"}
from dataclasses import dataclass

from pydantic_ai import Agent, CustomEvent, RunContext

agent = Agent('{{ openai:medium }}')


@dataclass(kw_only=True)
class SearchIndexProgressEvent(CustomEvent):
    done: int
    total: int


@agent.tool
async def reindex(ctx: RunContext, total: int) -> str:
    for done in range(1, total + 1):
        # Do a unit of work, then tell the frontend how far along we are.
        await ctx.emit(SearchIndexProgressEvent(done=done, total=total))
    return f'Reindexed {total} documents'
```

Each event reaches the client as an AG-UI [`CustomEvent`](https://docs.ag-ui.com/sdk/python/core/events#customevent) with its `name` and the result of [`to_payload()`][pydantic_ai.messages.CustomEvent.to_payload] as its `value` — here, `name='search_index_progress'` and `value={'done': 1, 'total': 3}`. Events arrive as they are emitted, while the tool is still running.

The `value` shape is the same whether or not the event was emitted from inside a tool call, so a frontend written against one shape doesn't break when the same event class is later emitted from somewhere else. Override [`to_payload()`][pydantic_ai.messages.CustomEvent.to_payload] to control the shape — to name the fields the way the frontend expects, or to put the tool attribution on the wire:

```python {title="ag_ui_custom_event_payload.py"}
from dataclasses import dataclass
from typing import Any

from pydantic_ai import CustomEvent


@dataclass(kw_only=True)
class SearchIndexPhaseEvent(CustomEvent):
    done: int
    total: int

    def to_payload(self) -> dict[str, Any]:
        return {
            'completed': self.done,
            'total': self.total,
            'toolCallId': self.tool_call_id,
        }
```

Returning an AG-UI [`BaseEvent`](https://docs.ag-ui.com/sdk/python/core/events#baseevent) from `to_payload()` sends that event verbatim instead, so an emitted event can also carry a protocol event such as a state snapshot. An event class declared [`ui=False`](../agent.md#custom-events) is never forwarded, so events meant only for server-side consumers stay off the wire; nor is an event whose class this process never imported, since its opt-out travels on the class rather than the wire.

Pydantic AI tools can also attach [AG-UI events](https://docs.ag-ui.com/concepts/events) to a **tool result**, by returning a
[`ToolReturn`](../tools-advanced.md#advanced-tool-returns) object with a
[`BaseEvent`](https://docs.ag-ui.com/sdk/python/core/events#baseevent) (or a list of events) as `metadata`.
Unlike emitted events, these are stored with the tool result in the message history; the trade-off is that they are sent when the tool returns rather than while it runs.
Only the event stream sends them: [`AGUIAdapter.dump_messages`][pydantic_ai.ui.ag_ui.AGUIAdapter.dump_messages] doesn't write them.
An event that has been through JSON, such as when a [durable execution](../durable_execution/overview.md) engine journals the tool result, comes back as a plain `dict`: the adapter validates a metadata `dict` with a `type` key back into a `STATE_SNAPSHOT`, `STATE_DELTA` or `CUSTOM` event, or, when [`ag_ui_version`][pydantic_ai.ui.ag_ui.AGUIAdapter.ag_ui_version] is 0.1.19 or later, an `ACTIVITY_SNAPSHOT` or `ACTIVITY_DELTA` event. Any other event type isn't sent once it has been through JSON.
So a `dict` in `metadata` that validates as one of these events is sent as that event, even if your application wrote it as a plain `dict`.

```python {title="ag_ui_tool_events.py"}
from dataclasses import replace

from ag_ui.core import CustomEvent, EventType, StateSnapshotEvent
from pydantic import BaseModel
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from pydantic_ai import Agent, RunContext, ToolReturn
from pydantic_ai.ui import StateDeps
from pydantic_ai.ui.ag_ui import AGUIAdapter


class DocumentState(BaseModel):
    """State for the document being written."""

    document: str = ''


agent = Agent(
    '{{ openai:medium }}',
    instructions='Be fun!',
    deps_type=StateDeps[DocumentState],
)
deps = StateDeps(DocumentState())


async def run_agent(request: Request) -> Response:
    return await AGUIAdapter.dispatch_request(request, agent=agent, deps=replace(deps))


app = Starlette(routes=[Route('/', run_agent, methods=['POST'])])


@agent.tool
async def update_state(ctx: RunContext[StateDeps[DocumentState]]) -> ToolReturn:
    return ToolReturn(
        return_value='State updated',
        metadata=[
            StateSnapshotEvent(
                type=EventType.STATE_SNAPSHOT,
                snapshot=ctx.deps.state,
            ),
        ],
    )


@agent.tool_plain
async def custom_events() -> ToolReturn:
    return ToolReturn(
        return_value='Count events sent',
        metadata=[
            CustomEvent(
                type=EventType.CUSTOM,
                name='count',
                value=1,
            ),
            CustomEvent(
                type=EventType.CUSTOM,
                name='count',
                value=2,
            ),
        ]
    )
```

Since `app` is an ASGI application, it can be used with any ASGI server:

```bash
uvicorn ag_ui_tool_events:app --host 0.0.0.0 --port 9000
```

### Protocol version compatibility

Pydantic AI supports every `ag-ui-protocol` release from `0.1.10` on, and features added after that floor are gated on the version you have installed rather than requiring an upgrade. With `ag-ui-protocol >= 1.0`:

- A cancelled run's `RUN_FINISHED` is marked `cancelled`, and tool calls left for the frontend to run are listed in `pendingToolCallIds`. Clients on older AG-UI versions, such as CopilotKit's current `@ag-ui/core`, reject both, so they are only sent when the request's `protocolVersion` is 1.0 or newer.
- With [`include_usage`][pydantic_ai.ui.ag_ui.AGUIAdapter.include_usage], `RUN_FINISHED` carries token `usage` per provider and model. It is off by default because it tells the client which provider and model your server uses.
- A `file` input part loads as [`UploadedFile`][pydantic_ai.messages.UploadedFile] when its provider is one Pydantic AI supports, and still only reaches the model with [`allow_uploaded_files`][pydantic_ai.ui.UIAdapter.allow_uploaded_files]; other `file` references are dropped with a warning.
- `dump_messages` writes images, audio, video and documents as typed parts at any `ag_ui_version`, since 1.0 has no generic `binary` part.
- A tool message can carry content parts. Text parts load as the tool's return text and media parts as typed content, so they pass the same [`allow_uploaded_files`][pydantic_ai.ui.UIAdapter.allow_uploaded_files] and URL checks as a user message's. Older installs reject tool messages with content parts with `422`.

That gate runs in both directions. On the way out, content an older protocol version can't express is downgraded or omitted — see [`AGUIAdapter.ag_ui_version`][pydantic_ai.ui.ag_ui.AGUIAdapter.ag_ui_version] for the negotiated thresholds. On the way in, a message `role`, an input content `type` or a media `source` type your installed `ag-ui-protocol` has no class for is skipped with a `UserWarning` naming the tag, and the rest of the request runs — so a frontend on a newer protocol version than your server keeps working, minus the content your install has no type for. For instance, a gateway that forwards image attachments as typed multimodal content (`ag-ui-protocol >= 0.1.15`) still delivers the accompanying text to an agent running on an older install. AG-UI 1.0 removed the generic `binary` input part; a 1.0 install still accepts it and converts it to an image, audio, video or document part, and drops one that only has an `id` with a warning.

What gets skipped is decided by the tag alone: any `role`, `type` or source `type` string the installed models don't declare qualifies. A client that misspells `"txet"` is skipped with the same warning as genuinely newer content — the server has no way to tell those apart. The skip is scoped to well-formed items: a message must still carry a string `id`, the field every AG-UI message type requires.

Everything else is still rejected with `422 Unprocessable Entity` — a payload that is malformed under a `role` or `type` the install *does* know, a `role` or `type` that isn't a string at all, and a body that isn't valid JSON. If you see the warning and the content was real, upgrading `ag-ui-protocol` is what makes it reach your agent.

### Trust model

AG-UI's `RunAgentInput.messages` is fully client-controlled. So is `RunAgentInput.tools`: the adapter offers each [frontend tool](#tools) to the model with the name, description and argument schema the client sent. To limit which tools a client can offer, filter `run_input.tools` after [`AGUIAdapter.build_run_input()`][pydantic_ai.ui.ag_ui.AGUIAdapter.build_run_input] and before you construct the adapter, as in [Handle run input and output directly](#handle-run-input-and-output-directly). The [`AGUIAdapter`][pydantic_ai.ui.ag_ui.AGUIAdapter] applies defaults to strip untrusted parts before the agent runs — see [Trust model for client-submitted messages](./overview.md#trust-model-for-client-submitted-messages) in the UI adapter overview, which covers system prompts, file URL schemes, uploaded files ([`allow_uploaded_files`][pydantic_ai.ui.UIAdapter.allow_uploaded_files]), workspace references ([`strip_workspace_refs`][pydantic_ai.ui.UIAdapter.strip_workspace_refs]), and unresolved tool calls. Those defaults don't make client-submitted history authentic — see [Trust boundary for client-supplied history](../message-history.md#trust-boundary-for-client-supplied-history).

### Records carried as activity messages {#activity-records}

Some of what Pydantic AI keeps in message history isn't a chat message, so the adapter sends it to the frontend as an [activity message](https://docs.ag-ui.com/concepts/messages) with a reserved `activityType`, streamed as an `ACTIVITY_SNAPSHOT` (`ag-ui-protocol` 0.1.19 or later) or included in [`AGUIAdapter.dump_messages`][pydantic_ai.ui.ag_ui.AGUIAdapter.dump_messages] output:

- `pydantic_ai_tool_availability_delta`, streamed and dumped: a [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart], which records tools that became available, for example deferred tools revealed through [`ToolReturn(tools=[...])`](../tools-advanced.md#advanced-tool-returns) or tools that [appeared mid-run](../tools-advanced.md#mid-run-tool-additions).
- `pydantic_ai_capability_load_delta`, streamed and dumped: a [`CapabilityLoadDeltaPart`][pydantic_ai.messages.CapabilityLoadDeltaPart], which records an [on-demand capability loaded from code](../capabilities/on-demand.md#loading-from-code). Without it, the capability is no longer loaded on the next run.
- `pydantic_ai_model_settings_delta`, streamed and dumped: a [`ModelSettingsDeltaPart`][pydantic_ai.messages.ModelSettingsDeltaPart], which records a mid-conversation change to model settings such as the [thinking effort](../capabilities/thinking.md). Without it, the next run sends the conversation's effort as a request-level setting, which moves the prompt cache on OpenAI Responses.
- `pydantic_ai_compaction`, streamed and dumped: a [`CompactionPart`][pydantic_ai.messages.CompactionPart]; see [Compaction](#compaction).
- `pydantic_ai_enqueued_messages`, streamed: messages [injected mid-run](#enqueued-messages). `dump_messages` gives them as ordinary messages.
- `pydantic_ai_file` and `pydantic_ai_uploaded_file`, dumped under [`preserve_file_data`](#preserving-files-across-round-trips): files.

[`AGUIAdapter.load_messages`][pydantic_ai.ui.ag_ui.AGUIAdapter.load_messages] turns these activity messages back into the history they came from, but only if the frontend sends them. The JavaScript client, `@ag-ui/client`, whose `HttpAgent` most AG-UI frontends use, doesn't: it keeps activity messages in `agent.messages` for the UI to render, and leaves them out of every request it sends. AG-UI treats activities as client-side state, which a backend that needs them keeps itself. It has done so since it added activity messages in 0.0.42; see the filter in [`prepareRunAgentInput`](https://github.com/ag-ui-protocol/ag-ui/blob/89cedd3fd549feeee41e50e1d7c6d373e549241a/sdks/typescript/packages/client/src/agent/agent.ts#L578-L608).

So when the frontend holds the message history through `@ag-ui/client`, these records are missing from the history the next run loads:

- Deferred tools a `ToolAvailabilityDeltaPart` made available are hidden from the model again, and tools that appeared mid-run are sent in `tools[]` instead.
- The model's request includes everything before a compaction again, without the compaction item.
- Enqueued messages, such as a background task's result, are no longer in the history.
- Files kept with `preserve_file_data` are dropped.

The model then sees a different conversation than it did on the earlier run, and the request no longer starts with the same bytes, so the [prompt cache](../capabilities/caching.md) misses as well.

To keep these records, [keep the history on the server](#keeping-the-history-on-the-server): persist the agent's messages keyed by the thread ID, pass them to the adapter as `message_history`, and set `manage_message_history='server'`, so that only the client's new turn is used. The records then never depend on the client. Or have the adapter load and save the conversation for you through a [conversation store](./overview.md#saving-to-a-conversation-store).

If the frontend must hold the history, which we recommend against, it can send the records back itself. This middleware puts the `pydantic_ai_*` activity messages from `agent.messages` back into each request, in their original positions:

```ts
import { HttpAgent } from '@ag-ui/client';

const agent = new HttpAgent({ url: '/agent' });
agent.use((input, next) => {
  const sent = new Map(input.messages.map((message) => [message.id, message]));
  const messages = agent.messages.flatMap((message) =>
    sent.has(message.id)
      ? [sent.get(message.id)!]
      : message.role === 'activity' && message.activityType.startsWith('pydantic_ai_')
        ? [message]
        : [],
  );
  return next.run({ ...input, messages });
});
```

The records the client sends back this way are under its control, like the rest of a client-held history; see [Trust model](#trust-model).

### Keeping the history on the server

With [`manage_message_history='server'`](./overview.md#keeping-the-history-on-the-server), the adapter uses only the new turn from the messages `@ag-ui/client` sends, so the client can keep sending its whole history. To send only the new turn instead, add a middleware that keeps the messages after the last assistant message: the user's new message, or the results of the frontend tools that message called. A run that [resumes after an interrupt](#tool-approval-interrupts) then sends no messages, which is all it needs.

```ts
import { HttpAgent } from '@ag-ui/client';

const agent = new HttpAgent({ url: '/agent' });
agent.use((input, next) => {
  const lastAssistant = input.messages.findLastIndex((message) => message.role === 'assistant');
  return next.run({ ...input, messages: input.messages.slice(lastAssistant + 1) });
});
```

### Compaction

[`CompactionPart`][pydantic_ai.messages.CompactionPart]s are carried as `pydantic_ai_compaction` activity messages, so [compacted](../capabilities/compaction.md) conversations keep working when the frontend holds the message history and sends those activity messages back. `@ag-ui/client` doesn't send them back; see [Records carried as activity messages](#activity-records). A compaction item submitted by the frontend is honored — the conversation stays compacted — with two caveats. First, it is never trusted to stand in for the system prompt: whichever prompt applies per [System prompts and instructions](#system-prompts-and-instructions) still reaches the model on every request. Second, if the run also receives server-side `message_history` (see [Keeping the history on the server](#keeping-the-history-on-the-server)), frontend compaction items are ignored — everything before a compaction item is hidden from the model, so honoring one from the frontend would let it hide the server's stored history. See [Client-held history](../capabilities/compaction.md#client-held-history) for the trade-offs and the recommended server-side pattern.

### Enqueued messages

Messages [injected mid-run](../message-history.md#injecting-messages-mid-run) with [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue], such as a background task's result, are streamed as an `ACTIVITY_SNAPSHOT` with `activityType: "pydantic_ai_enqueued_messages"` and `messageId` set to the enqueue ID (`ag-ui-protocol` 0.1.19 or later). Its `content.messages` holds the delivered messages in the shape [`AGUIAdapter.dump_messages`][pydantic_ai.ui.ag_ui.AGUIAdapter.dump_messages] gives them. The client keeps the activity in its message list, and a UI only shows activity types it has a renderer for. If the frontend sends the activity back on the next run, [`AGUIAdapter.load_messages`][pydantic_ai.ui.ag_ui.AGUIAdapter.load_messages] restores the messages at the position they were delivered in. `@ag-ui/client` doesn't send activity messages back, so unless the history is kept on the server or the frontend sends them back as described under [Records carried as activity messages](#activity-records), the enqueued messages are missing from the next run's history.

An enqueued system prompt, such as a capability's announcement, is only sent when the frontend [owns the system prompt](#system-prompts-and-instructions). Otherwise it would come back lowered to user-level text next to the server's own, like any other system prompt the client sends, so it stays on the server. The other messages get the same handling as the rest of the submitted history. They round-trip as `dump_messages` output does, so [`TextContent.metadata`][pydantic_ai.messages.TextContent.metadata] is dropped and the text comes back as plain user text, except a [`StructuredContent`](#structured-content), which keeps its value.

### MCP Apps

After the result of an [MCP Apps](../mcp/client.md#mcp-apps) tool call, the stream carries an `ACTIVITY_SNAPSHOT` with `activityType: "mcp-apps"` (`ag-ui-protocol` 0.1.19 or later). Its `content`: `resourceUri`, `toolInput`, `result` (the full MCP `CallToolResult`), and `serverId` and `serverHash` (both the toolset `id`, when set). A [`'redacted'` or `'private'`](./overview.md#tool-visibility) tool's result gets no snapshot, since the snapshot holds the full result. This is the shape the AG-UI [MCP Apps middleware](https://www.npmjs.com/package/@ag-ui/mcp-apps-middleware) emits, so renderers built for it can show it; they load the page through your route, as below. Dumped history keeps it as an `ActivityMessage`; loading ignores it.

CopilotKit's MCP Apps renderer loads the page and relays its requests by posting a run with `forwardedProps.__proxiedMCPRequest` (`serverId`, `method`, `params`) to your AG-UI endpoint, and reads the answer from `RUN_FINISHED.result`. `AGUIAdapter` runs the agent for these, so answer them in your route before calling `dispatch_request`: get the result from the [MCP Apps relay](../mcp/client.md#mcp-apps), and send it as `RUN_STARTED` followed by `RUN_FINISHED` with that `result`.

### Assistant message identity

Every streamed tool call carries a `parentMessageId` naming the assistant message that owns it, and that message is always announced by a [`TEXT_MESSAGE_START`](https://github.com/ag-ui-protocol/ag-ui/blob/11f03fa65c4fa22a8637d3f6e06e77d8c1b9ae78/docs/sdk/python/core/events.mdx#L170-L187) first — including when the model's response is nothing but tool calls, in which case the message carries no content and is closed immediately. A frontend that rebuilds the conversation from the event stream alone therefore never has to infer that a message exists.

Tool calls attach to whichever assistant message is open when they stream: text appearing before them in the same response shares their message, and text appearing after starts a new one that any later tool calls attach to instead. A compaction part also starts a new assistant message, as does a reasoning part from `ag-ui-protocol` 0.1.11 and a file part under [`AGUIAdapter.preserve_file_data`][pydantic_ai.ui.ag_ui.AGUIAdapter.preserve_file_data]: each of those is a message of its own in history, so a tool call after it can't join the assistant message before it without moving ahead of it. [`AGUIAdapter.dump_messages`][pydantic_ai.ui.ag_ui.AGUIAdapter.dump_messages] splits a response at the same places, so a frontend holds the same assistant messages whether it built the conversation from the stream or loaded it.

A reasoning message is announced the same way. From `ag-ui-protocol` 0.1.11, a reasoning part's metadata, such as its signature, streams as a `REASONING_ENCRYPTED_VALUE` naming the part's reasoning message. A part with no text, such as redacted thinking, still streams a `REASONING_MESSAGE_START` and `REASONING_MESSAGE_END` with no content before it, so the client holds an empty reasoning message for the part and sends it back with the history, as [`AGUIAdapter.dump_messages`][pydantic_ai.ui.ag_ui.AGUIAdapter.dump_messages] writes it.

### Rejected responses

When a streamed response is [rejected](../agent.md#rejected-responses) and another takes its place, such as when an output validator asks the model again, a `CUSTOM` event named `pydantic_ai_model_response_rejected` follows the rejected response's events, and the response replacing it streams as a new assistant message. The event's `value` holds the `message_id` of the assistant message that streamed the rejected response, left out when it streamed none, such as an empty response; the `run_step` and `attempt` that produced it, and its `outcome`: `'retried'` when the model was asked again, with the retry's `cause`, or `'replaced'` when a capability or another attempt at the request answered instead. The feedback the model is asked again with isn't included, as it's addressed to the model. A message the rejected response left open, because a capability cut it short, is ended first. Use the event to set that message apart from the answer that follows.

### Message ids across round-trips

[`AGUIAdapter.load_messages`][pydantic_ai.ui.ag_ui.AGUIAdapter.load_messages] keeps each inbound message's `id` in the reserved `__pydantic_ai__` key of the message it produces, and [`AGUIAdapter.dump_messages`][pydantic_ai.ui.ag_ui.AGUIAdapter.dump_messages] uses it as the id again, so a history the client sent comes back with the ids the client assigned. Each `ModelRequest` or `ModelResponse` holds one id, so when consecutive AG-UI messages merge into one message, such as the tool results of parallel tool calls or a system message followed by a user message, only the last id is kept and it goes on the last chat message dumped from it; the others get fresh ids. [Activity messages](#activity-records) never take a chat message's id: the ones dumped beside a chat message don't get the kept id, even when they come last, and one loaded after a chat message doesn't replace the id the chat message kept. They carry records the run added, such as the settings change recorded behind a user prompt, and `@ag-ui/client` doesn't send them back, so the id stays on the user message the client resends to [regenerate or edit](overview.md#keeping-the-history-on-the-server) a turn, and a history dumped and loaded again on the server keeps it too. A message made of activity messages alone keeps the id of the last of them. Messages produced by an agent run have no kept id and get a fresh UUID on every dump.

### Preserving failed tool outcomes

AG-UI's [`ToolCallResultEvent`](https://github.com/ag-ui-protocol/ag-ui/blob/11f03fa65c4fa22a8637d3f6e06e77d8c1b9ae78/docs/sdk/python/core/events.mdx#L284-L304) has no error or outcome field. Although [encrypted reasoning continuity](https://github.com/ag-ui-protocol/ag-ui/blob/11f03fa65c4fa22a8637d3f6e06e77d8c1b9ae78/docs/concepts/reasoning.mdx#L6-L29) is the intended use of [`ReasoningEncryptedValueEvent`](https://github.com/ag-ui-protocol/ag-ui/blob/11f03fa65c4fa22a8637d3f6e06e77d8c1b9ae78/docs/sdk/python/core/events.mdx#L555-L577), it is also AG-UI's standard event for attaching `encrypted_value` to a message or tool call. Pydantic AI uses that attachment mechanism with a namespaced payload to preserve a non-`'success'` [`outcome`][pydantic_ai.messages.BaseToolReturnPart.outcome] on a [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] when using `ag-ui-protocol >= 0.1.11`. That covers `'retried'`, which is how a [tool retry](../retries.md#tool-retries) answers its call, as well as `'failed'`, `'denied'`, `'interrupted'`, and `'skipped'` (a call the agent didn't execute because a final result was already processed).

If the client sends those messages back on a later run, the adapter restores the outcome. This is a history-continuity mechanism: a `'failed'`, `'denied'`, or `'retried'` result also carries its content in [`ToolMessage.error`](https://github.com/ag-ui-protocol/ag-ui/blob/11f03fa65c4fa22a8637d3f6e06e77d8c1b9ae78/docs/concepts/messages.mdx#L143-L163), but neither carrier guarantees that a frontend visually renders the result as an error. A [`'redacted'`](./overview.md#what-a-placeholder-replaces) tool's `error` carries the placeholder instead, and a `'private'` tool's result isn't sent at all. Event streams produced with earlier protocol versions have no metadata carrier for the outcome, so reloading them reconstructs a `'retried'` or `'denied'` result as `'failed'` (from that `error` field) and an `'interrupted'` or `'skipped'` one as `'success'`.

### Preserving retry feedback

[`AGUIAdapter.dump_messages`][pydantic_ai.ui.ag_ui.AGUIAdapter.dump_messages] writes each [`RetryFeedbackPart`][pydantic_ai.messages.RetryFeedbackPart] as a message in the voice the model was shown it in — a `UserMessage` for [validation errors and `ModelRetry` feedback](../retries.md#feedback-that-belongs-to-no-tool-call), a `SystemMessage` for `'no_output'` feedback, the one cause that speaks for the harness — holding the same rendered text. A dumped history therefore carries one of those wherever the agent retried its own output, including for an agent with no configured `system_prompt` at all. The part itself rides in that message's `encrypted_value` under the same namespaced payload as [failed tool outcomes](#preserving-failed-tool-outcomes), because neither message type has another metadata slot, and the rendered text alone can't give back the part's `retry` or its raw content.

On the way back in, only that marker rebuilds a `RetryFeedbackPart`: a message the frontend wrote loads as a plain [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] or [`UserPromptPart`][pydantic_ai.messages.UserPromptPart]. The marker separates provenance rather than proving it — the frontend echoes it, so it can also forge it, and can name any cause — which is why a rebuilt `'no_output'` part is demoted to fenced user text rather than sent in the system voice, as the frontend's system messages are lowered to the user's authority.

The carrier here is the `encrypted_value` *field*, which `ag-ui-protocol` added to `BaseMessage` (and so to both `SystemMessage` and `UserMessage`) in 0.1.11 — the same floor as [tool outcomes](#preserving-failed-tool-outcomes), which ride the same payload on the live event stream via [`ReasoningEncryptedValueEvent`](https://github.com/ag-ui-protocol/ag-ui/blob/11f03fa65c4fa22a8637d3f6e06e77d8c1b9ae78/docs/sdk/python/core/events.mdx#L555-L577). Below 0.1.11 the field doesn't exist, so the feedback reloads as a plain `SystemPromptPart` or `UserPromptPart` — the message's own voice — holding the rendered text, and `dump_messages` warns whenever the history holds a `RetryFeedbackPart`. Upgrading to 0.1.11 or later preserves the part and silences the warning.

### Preserving system prompt identity

With `ag-ui-protocol >= 0.1.11`, [`AGUIAdapter.dump_messages`][pydantic_ai.ui.ag_ui.AGUIAdapter.dump_messages] keeps what links a system prompt to its function. Consecutive system prompts normally share one `SystemMessage`, but one with a [`context_id`][pydantic_ai.messages.SystemPromptPart.context_id] or [`dynamic_ref`][pydantic_ai.messages.SystemPromptPart.dynamic_ref] gets its own, with both in its `encrypted_value` under the same namespaced payload as [failed tool outcomes](#preserving-failed-tool-outcomes), and `load_messages` restores them. So when the frontend holds the history, an [`on_change='append'`](../agent.md#appending-system-prompt-changes) prompt's earlier statements stay linked to it: a change to its value is still appended as their replacement, and a withdrawn prompt stays withdrawn. Like the frontend's other claims, it's client-echoed: [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] keeps a client's `context_id` only with `manage_system_prompt='client'`, and an agent honors a `dynamic_ref` only for a system prompt it has.

Below 0.1.11 there is no `encrypted_value` field, so those prompts are merged into the shared `SystemMessage` as plain text, and they reload without their identity: an earlier statement comes back as a standing system prompt, and a later change is no longer recorded as its replacement.

### Preserving provider data on text and tool calls

Some models keep data they need sent back on later requests in the [`provider_details`][pydantic_ai.messages.TextPart.provider_details] of a [`TextPart`][pydantic_ai.messages.TextPart] or [`ToolCallPart`][pydantic_ai.messages.ToolCallPart], such as the thought signatures [Gemini](../models/google.md) attaches to its text and function calls. With `ag-ui-protocol >= 0.1.11`, [`AGUIAdapter.dump_messages`][pydantic_ai.ui.ag_ui.AGUIAdapter.dump_messages] writes a text part's provider fields to the `AssistantMessage`'s `encrypted_value`, and a tool call's to the `ToolCall`'s, under the same namespaced payload as [failed tool outcomes](#preserving-failed-tool-outcomes). A client that sends the messages back unchanged gets them back, so the model is sent its own data again, and only to the system that issued it. For a text or tool-call part, the client receives only the `provider_details` keys that `sanitize_messages` keeps for a client-held history (`thought_signature`, `phase`, `tool_plan`, `type`, `format`, `index`, and an `extra_content` that holds only Gemini's thought signature), with their values unfiltered, together with the part's `provider_name` and the response's `canonical_system`. Other keys on those parts, such as a text's citations, stay on the server. The filter applies to text and tool-call parts; thinking, file and compaction parts carry their `provider_details` unchanged. Text parts that share an assistant message come back as one text part, which keeps the fields only when every part that has a kept key agrees on them. A [computer use](../harness/computer-use.md) call comes back without them and goes back as a plain call with its result: its provider replays its own call from them, and whether a person confirmed a flagged call is on the result's `metadata`, which isn't carried. Empty text beside tool calls isn't restored, so a signature Gemini put on it is lost, but the function call's own signature is kept. Below 0.1.11 there is no such field, so they are dropped. The event stream doesn't send them either, so history a frontend builds from a run's events comes back without them. Like the rest of [client-submitted history](#trust-model), the client controls what it sends back in that field.

### Preserving files across round-trips

AG-UI has no native representation for agent-generated files ([`FilePart`][pydantic_ai.messages.FilePart]), and `dump_messages` doesn't write [`UploadedFile`][pydantic_ai.messages.UploadedFile] references as AG-UI file parts, so both are omitted from its output by default. Set [`AGUIAdapter.preserve_file_data`][pydantic_ai.ui.ag_ui.AGUIAdapter.preserve_file_data] to `True` to round-trip them through reserved `pydantic_ai_*` [activity messages](https://docs.ag-ui.com/concepts/messages), which a frontend completes by sending those activity messages back on the next request. `@ag-ui/client` doesn't do that; see [Records carried as activity messages](#activity-records). This is a representation opt-in, not a security one: an `UploadedFile` reconstructed from a round-tripped activity message is still subject to the inbound [`allow_uploaded_files`][pydantic_ai.ui.UIAdapter.allow_uploaded_files] gate before it reaches the agent.

!!! warning "Behavior change"
    `preserve_file_data` used to gate honoring inbound client-submitted `UploadedFile` references. It is now representation-only. If your app set `AGUIAdapter(preserve_file_data=True)` to accept inbound uploaded files, you must now also set [`allow_uploaded_files`][pydantic_ai.ui.UIAdapter.allow_uploaded_files]`=True`, since the two concerns are now separate flags.

### Structured content

A [`StructuredContent`][pydantic_ai.StructuredContent] item in a user prompt is dumped as a text item of the `UserMessage`, so a frontend shows its rendered text like any other user text. AG-UI has no structured user input, so its `value`, and its `tag` and `description` when set, ride the message's `encrypted_value`, namespaced under `pydantic_ai` and keyed by the item's position. A client that echoes the message back unchanged gets the item back whole; it comes back as plain text when the client drops `encrypted_value`, or when either side's `ag-ui-protocol` (or the `ag_ui_version` the messages are dumped for) is older than 0.1.11, which has no such field on `UserMessage`. Like the rest of [client-submitted history](#trust-model), an item the client sends back is not re-rendered: the client controls its text and its `value`, which can disagree, and a [decision model](../models/decision.md#structured-input) is sent the `value`. See [Structured input](../input.md#structured-input).

### System prompts and instructions

Pydantic AI supports two ways to provide guidance to the model: [`system_prompt`](../agent.md#system-prompts) (stored in the message history as [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart]s) and [`instructions`](../agent.md#instructions) (injected fresh on every request, never persisted). When you control the server side, `instructions` is the recommended default.

The `manage_system_prompt` setting below only matters if you use `system_prompt`. If you only use `instructions`, it doesn't affect you, since they're always applied regardless of the AG-UI message history.

For `system_prompt`, you choose who owns it with the `manage_system_prompt` parameter on [`AGUIAdapter`][pydantic_ai.ui.ag_ui.AGUIAdapter]:

- `'server'` (default): the agent's configured `system_prompt` is authoritative. Any `SystemMessage` sent by the frontend is lowered to the user's authority with a warning: it reaches the model as framed user-level text, which the client could have typed anyway, never as a system message (a malicious client could otherwise inject arbitrary instructions via crafted API requests). The agent's own system prompt is reinjected at the head of the first request via the [`ReinjectSystemPrompt`][pydantic_ai.capabilities.ReinjectSystemPrompt] capability, which also replaces the copies of it the frontend sent back, so they aren't repeated. A copy of a [dynamic system prompt](../agent.md#appending-system-prompt-changes) that the frontend sent back keeps what links it to its function (see [Preserving system prompt identity](#preserving-system-prompt-identity)), so it's replaced by the prompt's current rendering, even after its value changed, instead of reaching the model as framed user text. When the history comes from the server (a `message_history` you pass, or a stored conversation), the reinjector replaces the system prompt that history opens with, which can be a stale copy of the agent's own, plus any other copy or dynamic rendering of the agent's prompt. It keeps the history's other system prompts, such as one an earlier run enqueued. A system prompt the server put right after the agent's, in the opening request, is replaced along with it.
- `'client'`: the frontend owns the system prompt. Frontend `SystemMessage`s are preserved as-is, and the agent's configured `system_prompt` is not injected — the caller is fully responsible for sending it on every turn if desired. To opt into fallback-to-configured behavior, add the [`ReinjectSystemPrompt`][pydantic_ai.capabilities.ReinjectSystemPrompt] capability to your agent. [Retry feedback](#preserving-retry-feedback) is preserved along with them, so a frontend that attaches the `encrypted_value` marker to a `SystemMessage` of its own writing also reaches the model in the system voice. With `ag-ui-protocol >= 0.1.11`, a frontend can also set a [`context_id`][pydantic_ai.messages.SystemPromptPart.context_id] on a `SystemMessage` it sends, with an `encrypted_value` such as `{"pydantic_ai": {"system_prompt": {"context_id": "app:page"}}}`: the model gets that message as a `<pyai:context id="app:page">` element, which a later system message with the same `context_id` replaces. In this mode the ceiling is `max_authority='operator'`, since you chose to trust the frontend with the system prompt; reach for it only when the frontend is as trusted as the server.

```python {title="ag_ui_client_managed_system_prompt.py"}
from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import Response

from pydantic_ai import Agent
from pydantic_ai.ui.ag_ui import AGUIAdapter

agent = Agent('{{ openai:medium }}')

app = FastAPI()


@app.post('/')
async def run_agent(request: Request) -> Response:
    return await AGUIAdapter.dispatch_request(
        request, agent=agent, manage_system_prompt='client'
    )
```

On a model without a mid-conversation system role, set [`framing_announcement='always'`](../message-history.md#when-the-announcement-is-sent) if your app sends mid-conversation system prompts or uses [append-on-change instructions](../agent.md#appending-instruction-changes): AG-UI frontends don't send those back, so with the default `'when_needed'` the announcement can drop out of the system prompt and change the cached prefix on later turns.

## Channels

The agent you exposed over AG-UI can also power a bot in Slack or another messaging platform. The [CopilotKit Channels SDK](https://docs.copilotkit.ai/slack/pydantic-ai) receives platform events, runs your agent over AG-UI, and renders its response as native platform content.

!!! note
    CopilotKit maintains the platform setup and deployment instructions. This section shows the Pydantic AI integration; use the [CopilotKit Slack guide for Pydantic AI](https://docs.copilotkit.ai/slack/pydantic-ai/connect) for the complete walkthrough.

### How it fits together

For managed Slack, [CopilotKit Intelligence](https://docs.copilotkit.ai/slack/pydantic-ai) holds the Slack credentials and delivers each turn to a long-running Node process built with [`@copilotkit/channels`](https://www.npmjs.com/package/@copilotkit/channels). That process sends the conversation to your Pydantic AI server over AG-UI and returns the streamed response to Slack.

```
Slack  ──►  CopilotKit Intelligence  ──►  channel process (Node)  ──►  Pydantic AI server (AG-UI)
```

Follow the [CopilotKit guide](https://docs.copilotkit.ai/slack/pydantic-ai/connect) to create the channel process and point its AG-UI client at your Pydantic AI server. When the process handles a platform event, it passes the triggering message to the agent and can attach platform and user details as AG-UI `context` entries.

AG-UI `context` is client-provided data, so Pydantic AI deliberately does not put it in the model prompt automatically. Run the channel process alongside the [`ag_ui_context.py`](#context) server above: it reads `adapter.run_input.context`, keeps authenticated workspace data separate, and exposes the channel entries through the `frontend_context` tool rather than treating them as instructions.

```bash
uvicorn ag_ui_context:app
```

Start the channel process as described in the CopilotKit guide. It needs a long-running host because a serverless request handler cannot own its persistent gateway connection.

### Slack

The managed Slack connection is configured in CopilotKit Intelligence, which walks you through creating the Slack app and holds its credentials. Mention the bot in a real workspace and test a direct message to verify the platform connection, gateway listener, AG-UI server, and reply path together.

### Other platforms

Managed and developer-operated connections have different setup and support. See the [Channels SDK reference](https://docs.copilotkit.ai/reference/channels) for the current managed platforms, direct adapters, and provider-specific guides.

!!! note
    CopilotKit Intelligence reconstructs managed conversation history, but SDK workflow state and interactive callback snapshots use an in-memory store by default. Configure a durable store before promising restart-safe state or interactions; see [Persistence and scaling](https://docs.copilotkit.ai/slack/pydantic-ai/persistence-and-scaling).

## OpenBot

[OpenBot](https://open.bot), by CopilotKit, is an open-source, self-hostable workspace for AI coworkers. It can run the agent you exposed over AG-UI as a Bot, which can then work on a schedule and use the workspace's connected apps and tools under OpenBot's approvals and audit log. To connect it, create a Bot in OpenBot, choose **Bring your own agent** and then **Pydantic AI**, and enter your endpoint as the **Agent address**. OpenBot sends the endpoint one short test run before it saves the Bot.

OpenBot sends the Bot's role and its tool guidance as AG-UI system messages, which the adapter strips by default. Serve the endpoint with [`manage_system_prompt='client'`](#system-prompts-and-instructions) so they reach the model, and keep your agent's own guidance in `instructions`. With `'client'`, anyone who can reach the endpoint can set the system prompt, so accept runs only from OpenBot: put the whole header value, such as `Bearer <token>`, in the Bot's **Key**, which OpenBot sends as the `Authorization` header, and check it in your server. OpenBot's [Pydantic AI setup](https://github.com/CopilotKit/OpenBot/blob/main/docs/agent-frameworks.md#pydantic-ai) has the details.

## Examples

For more examples see
[`pydantic_ai_examples.ag_ui`](https://github.com/pydantic/pydantic-ai/tree/main/examples/pydantic_ai_examples/ag_ui),
which includes a server for use with the
[AG-UI Dojo](https://docs.ag-ui.com/tutorials/debugging#the-ag-ui-dojo).

The examples above serve AG-UI over SSE, where each run is its own request.
[pydantic-ai-ws-agent](https://github.com/huynguyengl99/pydantic-ai-ws-agent) is a
community example that carries the same protocol over a WebSocket instead, using
[chanx](https://github.com/huynguyengl99/chanx). Because the connection is bidirectional
and long-lived, one run streams to several browser tabs at once and any of them can
approve a tool call; message history is kept on the server. The adapter it builds on is a
copy-in [chanx-kit](https://github.com/huynguyengl99/chanx-kit) component.

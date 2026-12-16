---
description: "Stream Pydantic AI agent runs to frontends built with Vercel AI SDK UI hooks like useChat, using the Vercel AI Data Stream Protocol adapter."
---

# Vercel AI Data Stream Protocol

Pydantic AI natively supports the [Vercel AI Data Stream Protocol](https://ai-sdk.dev/docs/ai-sdk-ui/stream-protocol#data-stream-protocol) to receive agent run input from, and stream events to, a frontend using [AI SDK UI](https://ai-sdk.dev/docs/ai-sdk-ui/overview) hooks like [`useChat`](https://ai-sdk.dev/docs/reference/ai-sdk-ui/use-chat). You can optionally use [AI Elements](https://ai-sdk.dev/elements) for pre-built UI components.

!!! note
    By default, the adapter targets AI SDK v5 for backwards compatibility. To use features introduced in AI SDK v6, set `sdk_version=6` on the adapter.

## Usage

The [`VercelAIAdapter`][pydantic_ai.ui.vercel_ai.VercelAIAdapter] class is responsible for transforming agent run input received from the frontend into arguments for [`Agent.run_stream_events()`](../agent.md#running-agents), running the agent, and then transforming Pydantic AI events into Vercel AI events. The event stream transformation is handled by the [`VercelAIEventStream`][pydantic_ai.ui.vercel_ai.VercelAIEventStream] class, which you typically won't use directly unless the agent's events reach you outside the request that serves the frontend, as covered in ["Encoding events without a request"](./overview.md#encoding-events-without-a-request).

If you're using a Starlette-based web framework like FastAPI, you can use the [`VercelAIAdapter.dispatch_request()`][pydantic_ai.ui.UIAdapter.dispatch_request] class method from an endpoint function to directly handle a request and return a streaming response of Vercel AI events. This is demonstrated in the next section.

If you're using a web framework not based on Starlette (e.g. Django or Flask) or need fine-grained control over the input or output, you can create a `VercelAIAdapter` instance and directly use its methods. This is demonstrated in the "Advanced Usage" section below.

### Usage with Starlette/FastAPI

Besides the request, [`VercelAIAdapter.dispatch_request()`][pydantic_ai.ui.UIAdapter.dispatch_request] takes the agent, the same optional arguments as [`Agent.run_stream_events()`](../agent.md#running-agents), an optional `on_complete` callback for successful runs, and an optional `on_cancel` callback for cancelled runs. Both callbacks can optionally yield additional Vercel AI events.

```py {title="dispatch_request.py"}
from fastapi import FastAPI, HTTPException
from starlette.requests import Request
from starlette.responses import Response

from pydantic_ai import Agent
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.ui.vercel_ai import VercelAIAdapter

agent = Agent('{{ openai:medium }}')

app = FastAPI()

store = InMemoryConversationStore()  # (1)!


def authenticated_user_id(request: Request) -> str:
    """Replace with your own authentication: return the signed-in user's stable ID, or reject the request."""
    raise HTTPException(status_code=401)


@app.post('/chat')
async def chat(request: Request) -> Response:
    user_id = authenticated_user_id(request)  # (2)!
    return await VercelAIAdapter.dispatch_request(
        request,
        agent=agent,
        conversation_store=store,  # (3)!
        conversation_scope=user_id,
    )
```

1. Use a database-backed store in production; see [Persistence](../persistence.md).
2. The signed-in user's stable ID from your own authentication, never an ID the client sends: the scope is what keeps one user from reading or appending to another's conversation.
3. The default `request_limit` of 50 counts model requests across the whole conversation, not each turn, and a failed run isn't saved, so a conversation that reaches it can't continue. Pass `usage_limits` sized for a whole chat; see [Usage limits](./overview.md#saving-to-a-conversation-store). Whether the default should cap a whole stored conversation is an open question: [#16915](https://github.com/pydantic/pydantic-ai/issues/16915).

The `conversation_store` [keeps the history on the server](#keeping-the-history-on-the-server), which we recommend over letting `useChat` hold it; see [why](./overview.md#keeping-the-history-on-the-server).

### Advanced Usage

If you're using a web framework not based on Starlette (e.g. Django or Flask) or need fine-grained control over the input or output, you can create a `VercelAIAdapter` instance and directly use its methods, which can be chained to accomplish the same thing as the `VercelAIAdapter.dispatch_request()` class method shown above:

1. The [`VercelAIAdapter.build_run_input()`][pydantic_ai.ui.vercel_ai.VercelAIAdapter.build_run_input] class method takes the request body as bytes and returns a Vercel AI [`RequestData`][pydantic_ai.ui.vercel_ai.request_types.RequestData] run input object, which you can then pass to the [`VercelAIAdapter()`][pydantic_ai.ui.vercel_ai.VercelAIAdapter] constructor along with the agent.
    - You can also use the [`VercelAIAdapter.from_request()`][pydantic_ai.ui.UIAdapter.from_request] class method to build an adapter directly from a Starlette/FastAPI request.
2. The [`VercelAIAdapter.run_stream()`][pydantic_ai.ui.UIAdapter.run_stream] method runs the agent and returns a stream of Vercel AI events. It supports the same optional arguments as [`Agent.run_stream_events()`](../agent.md#running-agents), including the `on_complete` and `on_cancel` callbacks.
    - You can also use [`VercelAIAdapter.run_stream_native()`][pydantic_ai.ui.UIAdapter.run_stream_native] to run the agent and return a stream of Pydantic AI events instead, which can then be transformed into Vercel AI events using [`VercelAIAdapter.transform_stream()`][pydantic_ai.ui.UIAdapter.transform_stream].
3. The [`VercelAIAdapter.encode_stream()`][pydantic_ai.ui.UIAdapter.encode_stream] method encodes the stream of Vercel AI events as SSE (HTTP Server-Sent Events) strings, which you can then return as a streaming response.
    - You can also use [`VercelAIAdapter.streaming_response()`][pydantic_ai.ui.UIAdapter.streaming_response] to generate a Starlette/FastAPI streaming response directly from the Vercel AI event stream returned by `run_stream()`.

To keep the history on the server here too, pass the same `conversation_store` and `conversation_scope` to the `VercelAIAdapter()` constructor, or to [`VercelAIAdapter.from_request()`][pydantic_ai.ui.UIAdapter.from_request].

!!! note
    This example uses FastAPI, but can be modified to work with any web framework.

### Cancellation

When a run ends in [first-party cancellation](../agent.md#cancelling-a-run) — `ctx.cancel()` from a tool, `AgentRun.cancel()`, a [`CancellationToken`][pydantic_ai.CancellationToken] your server wires to a cancel endpoint, or a [`timeout=`](../timeouts.md#bounding-a-whole-run) running out — the adapter emits a Vercel `abort` chunk, whose `reason` says whether the run was cancelled or timed out. [`useChat`](https://ai-sdk.dev/docs/reference/ai-sdk-ui/use-chat) keeps the partial message and reports `isAbort` to `onFinish` instead of entering an error state. Pass an `on_cancel` callback to persist the resumable message history, as shown in the example below. If `on_cancel` raises, an `error` chunk takes the place of `abort` (see [Usage with Starlette/FastAPI](./overview.md#usage-with-starlettefastapi)). The run was still cancelled, so no `finish` chunk follows, as after `abort`.

!!! note "Client disconnects are external cancellation"
    Calling `stop()` on the client aborts the browser's request, which the server sees as a *disconnect*, not a first-party cancellation. That tears the run down as an external `asyncio.CancelledError` (see [the two kinds of cancellation](../agent.md#cancelling-a-run)), so no `abort` chunk is emitted and `on_cancel` does not fire — and the client has disconnected anyway. To get the `abort` chunk and run `on_cancel` on a stop gesture, keep the stream connected and cancel the run *first-party*: give the run a [`CancellationToken`][pydantic_ai.CancellationToken] and expose a separate endpoint (e.g. `POST /chat/{id}/cancel`) that calls `token.cancel()`. To have `on_cancel` fire on a disconnect itself, as a server that stores partial turns needs, [detach the run from the request](./overview.md#handling-a-client-disconnect).

!!! note
    The in-memory token registry below requires a single server process or sticky routing. In a multi-worker deployment, route the cancel request to the worker that owns the run using shared coordination such as a message broker.

```py {title="run_stream.py"}
import json
from collections.abc import AsyncIterator
from http import HTTPStatus

from fastapi import FastAPI
from fastapi.requests import Request
from fastapi.responses import Response, StreamingResponse
from pydantic import ValidationError

from pydantic_ai import Agent, CancellationToken, RunCancelled
from pydantic_ai.ui import SSE_CONTENT_TYPE
from pydantic_ai.ui.vercel_ai import VercelAIAdapter

agent = Agent('{{ openai:medium }}')

app = FastAPI()

cancellation_tokens: dict[str, CancellationToken] = {}


async def on_cancel(cancelled: RunCancelled) -> None:
    messages = cancelled.all_messages()  # (1)!
    print(f'cancelled after {len(messages)} messages')


@app.post('/chat/{chat_id}')
async def chat(chat_id: str, request: Request) -> Response:
    accept = request.headers.get('accept', SSE_CONTENT_TYPE)
    try:
        run_input = VercelAIAdapter.build_run_input(await request.body())
    except ValidationError as e:
        return Response(
            content=json.dumps(e.json()),
            media_type='application/json',
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
        )

    adapter = VercelAIAdapter(agent=agent, run_input=run_input, accept=accept)
    cancellation_token = CancellationToken()
    cancellation_tokens[chat_id] = cancellation_token
    event_stream = adapter.run_stream(
        cancellation_token=cancellation_token, on_cancel=on_cancel
    )

    async def encode_stream() -> AsyncIterator[str]:
        try:
            async for event in adapter.encode_stream(event_stream):
                yield event
        finally:
            if cancellation_tokens.get(chat_id) is cancellation_token:
                cancellation_tokens.pop(chat_id, None)

    return StreamingResponse(encode_stream(), media_type=accept)


@app.post('/chat/{chat_id}/cancel', status_code=HTTPStatus.NO_CONTENT)
async def cancel_chat(chat_id: str) -> None:
    if token := cancellation_tokens.get(chat_id):
        token.cancel()
```

1. The resumable history to persist -- pass it as `message_history` to a later run to resume the conversation.

### Data Chunks

To send data to the client while a run is in progress — for example progress updates from a long-running tool — emit a [`CustomEvent`](../agent.md#custom-events) via [`ctx.emit()`][pydantic_ai.tools.RunContext.emit]:

```python {title="vercel_ai_custom_events.py"}
from dataclasses import dataclass

from pydantic_ai import Agent, CustomEvent, RunContext

agent = Agent('{{ openai:medium }}')


@dataclass(kw_only=True)
class FileUploadProgressEvent(CustomEvent):
    done: int
    total: int


@agent.tool
async def upload_files(ctx: RunContext, total: int) -> str:
    for done in range(1, total + 1):
        # Do a unit of work, then tell the frontend how far along we are.
        await ctx.emit(FileUploadProgressEvent(done=done, total=total))
    return f'Uploaded {total} files'
```

Each event reaches the client as a [`DataChunk`][pydantic_ai.ui.vercel_ai.response_types.DataChunk] with `type` set to `data-{name}` and the result of [`to_payload()`][pydantic_ai.messages.CustomEvent.to_payload] as its `data` — here, `type='data-file_upload_progress'` and `data={'done': 1, 'total': 3}`. Chunks arrive as the events are emitted, while the tool is still running.

The `data` shape is the same whether or not the event was emitted from inside a tool call, so a frontend written against one shape doesn't break when the same event class is later emitted from somewhere else. Override [`to_payload()`][pydantic_ai.messages.CustomEvent.to_payload] to control the shape — to name the fields the way the frontend expects, or to put the tool attribution on the wire:

```python {title="vercel_ai_custom_event_payload.py"}
from dataclasses import dataclass
from typing import Any

from pydantic_ai import CustomEvent


@dataclass(kw_only=True)
class FileUploadPhaseEvent(CustomEvent):
    done: int
    total: int

    def to_payload(self) -> dict[str, Any]:
        return {
            'completed': self.done,
            'total': self.total,
            'toolCallId': self.tool_call_id,
        }
```

Returning a data-carrying chunk (see below) from `to_payload()` sends that chunk verbatim instead. An event class declared [`ui=False`](../agent.md#custom-events) is never forwarded, so events meant only for server-side consumers stay off the wire; nor is an event whose class this process never imported, since its opt-out travels on the class rather than the wire.

Pydantic AI tools can also attach [Vercel AI data stream chunks](https://ai-sdk.dev/docs/ai-sdk-ui/stream-protocol#data-stream-protocol) to a **tool result**, by returning a
[`ToolReturn`](../tools-advanced.md#advanced-tool-returns) object with a data-carrying chunk
(or a list of chunks) as `metadata`.
The supported chunk types are [`DataChunk`][pydantic_ai.ui.vercel_ai.response_types.DataChunk],
[`SourceUrlChunk`][pydantic_ai.ui.vercel_ai.response_types.SourceUrlChunk],
[`SourceDocumentChunk`][pydantic_ai.ui.vercel_ai.response_types.SourceDocumentChunk],
and [`FileChunk`][pydantic_ai.ui.vercel_ai.response_types.FileChunk].
Unlike emitted events, these are part of the message and survive a message-history round-trip, which is what you want for data the frontend must be able to rebuild, such as the source URLs behind an answer; the trade-off is that they are sent when the tool returns rather than while it runs.
That includes a JSON round trip, such as [storing the history](../message-history.md#storing-and-loading-messages-to-json) or a [durable execution](../durable_execution/overview.md) engine journaling the tool result, which turns a chunk into a `dict`: the adapter validates a metadata `dict` with a `type` key back into its chunk. So a `dict` in `metadata` that matches one of these chunks' fields exactly is sent as that chunk, even if your application wrote it as a plain `dict`.

```python {title="vercel_ai_tool_chunks.py"}
from pydantic_ai import Agent, ToolReturn
from pydantic_ai.ui.vercel_ai.response_types import DataChunk, SourceUrlChunk

agent = Agent('{{ openai:medium }}')


@agent.tool_plain
async def search_docs(query: str) -> ToolReturn:
    return ToolReturn(
        return_value=f'Found 2 results for "{query}"',
        metadata=[
            SourceUrlChunk(
                source_id='doc-1',
                url='https://example.com/docs/intro',
                title='Introduction',
            ),
            DataChunk(
                type='data-search-results',
                data={'query': query, 'count': 2},
            ),
        ],
    )
```

!!! note
    Protocol-control chunks such as `StartChunk`, `FinishChunk`, `StartStepChunk`, or `FinishStepChunk` are automatically filtered out — only the four data-carrying chunk types listed above are forwarded to the stream and preserved in `dump_messages`.

### Files from client-side tools

Vercel AI SDK [client-side tools](https://ai-sdk.dev/docs/ai-sdk-ui/chatbot-tool-usage#client-side-tools) run in the browser and submit their result back to the server, where Pydantic AI resolves them as [external tool calls](../deferred-tools.md#external-tool-execution). Such a tool can return a file by putting a shape in its output that matches one of Pydantic AI's [multimodal content types](../input.md); Pydantic AI deserializes it into that type (via the same `ToolReturnContent` union used for round-tripping) before the run continues. Use the type's snake_case field names — these are validated as Pydantic AI models, not Vercel-cased payloads, so `media_type` deserializes but `mediaType` stays an opaque dict. A URL shape may carry `media_type`; when it's absent, `null` or empty, the adapter infers one from the URL. A URL it can't infer a media type from reaches the agent as an ordinary mapping instead of as a file, unless `media_type` is `null`, which is how Pydantic AI itself dumps such a URL: then it's a file with no media type. An output that does spell out one of the shapes below *is* that file, and the keys the type doesn't declare are dropped with the mapping — so keep `kind` off any output you want handed back verbatim. Three shapes are supported:

- **Inline bytes** — a [`BinaryContent`][pydantic_ai.messages.BinaryContent] shape, `{ kind: 'binary', media_type: 'image/png', data: <bytes> }` (image media types become [`BinaryImage`][pydantic_ai.messages.BinaryImage]). The `data` field accepts a base64 string, or the raw byte shapes a JavaScript frontend produces when it forwards a `Uint8Array` or Node `Buffer` through `JSON.stringify` without encoding it first (`{ "0": 137, "1": 80, ... }` or `{ "type": "Buffer", "data": [137, 80, ...] }`) — all normalized to bytes at the wire boundary, so a client-side tool can return binary data without base64-encoding it by hand.
- **A file URL** — a [`FileUrl`][pydantic_ai.messages.FileUrl] shape such as `{ kind: 'image-url', url: 'https://example.com/chart.png' }` or `{ kind: 'document-url', url: 'https://example.com/report.pdf' }`. This is often more efficient than inlining the bytes, since only the reference crosses the wire and the provider fetches the file directly — a good fit when the file already lives at a URL the frontend trusts. The URL is honored only if its scheme passes the adapter's [`allowed_file_url_schemes`][pydantic_ai.ui.UIAdapter.allowed_file_url_schemes] allowlist (`http`/`https` by default). A URL that names a file in the provider's storage, such as a Cloud Storage URL on `storage.googleapis.com`, a Gemini Files API URL or a URL without a scheme, or that the provider fetches with the application's credentials, such as a YouTube URL, is honored only when [`allow_uploaded_files`][pydantic_ai.ui.UIAdapter.allow_uploaded_files] is `True`, as for a provider-hosted file below; see the [trust model](#trust-model).
- **A provider-hosted file** — an [`UploadedFile`][pydantic_ai.messages.UploadedFile] shape, `{ kind: 'uploaded-file', file_id: 'file-123', provider_name: 'openai' }`, referencing a file already uploaded to the provider's storage. Honored only when [`allow_uploaded_files`][pydantic_ai.ui.UIAdapter.allow_uploaded_files] is `True`, since the server resolves it against the provider's file API using its own credentials.

## Message metadata

[`VercelAIAdapter.dump_messages`][pydantic_ai.ui.vercel_ai.VercelAIAdapter.dump_messages] writes application keys from [`ModelRequest.metadata`][pydantic_ai.messages.ModelRequest.metadata] and [`ModelResponse.metadata`][pydantic_ai.messages.ModelResponse.metadata] into Vercel AI [`UIMessage.metadata`](https://ai-sdk.dev/docs/ai-sdk-ui/message-metadata), and stores the message `timestamp` under a reserved `pydantic_ai` key so it survives the round-trip. [`VercelAIAdapter.load_messages`][pydantic_ai.ui.vercel_ai.VercelAIAdapter.load_messages] restores those application keys and the timestamp on the way back. The framework-reserved `__pydantic_ai__` namespace is excluded in both directions.

`load_messages` also keeps the `UIMessage.id` in that reserved namespace, and `dump_messages` uses it as the id again, so a history the browser sent comes back with the ids the browser assigned. Each `ModelRequest` or `ModelResponse` holds one id, so when consecutive `UIMessage`s merge into one message, such as a system message followed by a user message, only the last id is kept, and it goes back on the last `UIMessage` dumped from that message, the one it came from. The others get generated ids, so no two messages share one. Pass `generate_message_id` to `dump_messages` to choose ids yourself instead.

If you serialize `dump_messages` output yourself, use `model_dump_json(by_alias=True)` or `model_dump(mode='json', by_alias=True)` so unset fields are omitted, as the AI SDK requires.

When streaming, the timestamp is also emitted as a Vercel AI `message-metadata` chunk after the final step, so frontends using AI SDK UI can persist it with the assistant message. Request-side messages have no analogous chunk — frontends rebuilding history purely from streamed chunks see timestamps only on assistant responses, whereas `dump_messages` populates both sides.

`dump_messages` also writes a `UIMessage` wherever a run produced [retry feedback that belongs to no tool call](../retries.md#feedback-that-belongs-to-no-tool-call), including for an agent with no configured `system_prompt` at all. Its `role` is the voice the model was shown the feedback in — `'user'` for a `'validation_error'` or `'model_retry'`, and `'system'` for `'no_output'` feedback in the framework's own words — and it holds the same text, with the [`RetryFeedbackPart`][pydantic_ai.messages.RetryFeedbackPart] itself under a `retry_feedback` claim in the reserved `pydantic_ai` key of that text part's `providerMetadata` (not `UIMessage.metadata`). `load_messages` rebuilds the part from that claim alone, so a message the frontend wrote stays a plain [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] or [`UserPromptPart`][pydantic_ai.messages.UserPromptPart]. A [`ModelRequest`][pydantic_ai.messages.ModelRequest] that mixes system-voice parts with user content goes out as one `UIMessage` per run of same-role parts, in the order the parts were authored, so feedback authored after a `UserPromptPart` reloads after it and the request re-sends the same bytes. The request's metadata rides on its last `role='user'` message, or on its last message when it has none, and is applied once on reload.

`UIMessage.metadata` is fully client-controlled, so `timestamp` is the only server-owned field that is round-tripped. The `__pydantic_ai__` namespace and fields such as `usage`, `model_name`, and `provider_*` are deliberately excluded — dumping them could leak infrastructure details, and restoring them would trust client-submitted history for values the server owns. Token usage can be sent with [`include_usage`](#token-usage), and is never restored. Keep framework and provider state in trusted server-side storage instead. The one exception is a response's [`canonical_system`][pydantic_ai.messages.ModelResponse.canonical_system]: `dump_messages` writes it beside `provider_name` on each part from the response's provider (in its `providerMetadata`, or in the `data` of a compaction data part), and `load_messages` restores it on the response along with that `provider_name`, so signed and encrypted data such as thinking signatures is still sent only to the system that can verify it. The event stream emits it in the same places, except on file parts, whose `file` chunks carry no provider metadata, so it also survives a frontend storing the streamed messages and sending them back. Broadening the round-trip behind an explicit user-controlled opt-in is tracked in [issue #5174](https://github.com/pydantic/pydantic-ai/issues/5174).

### Token usage

With [`include_usage=True`][pydantic_ai.ui.vercel_ai.VercelAIAdapter.include_usage], the `message-metadata` chunk a run ends with also reports the token usage of the run's own model calls, under `run_usage` in the reserved `pydantic_ai` key:

```json
{
  "pydantic_ai": {
    "timestamp": "2026-04-15T12:00:45Z",
    "run_usage": {
      "0b5c8f43-6d2e-5a0f-9a71-3e4f2b9d8c10": {
        "input_tokens": 25,
        "output_tokens": 5,
        "total_tokens": 30,
        "cache_read_tokens": 3,
        "requests": 2
      }
    }
  }
}
```

Each entry is one run's usage: `input_tokens`, `output_tokens` and `total_tokens`, `cache_read_tokens`, `cache_write_tokens` and `output_reasoning_tokens`, and `requests`, the number of model calls. These follow [`RunUsage`][pydantic_ai.usage.RunUsage], so the cache and reasoning counts are already included in `input_tokens` and `output_tokens`. Zero counts are left out, and a run whose model calls report no tokens has no entry, so a frontend can tell usage that wasn't reported from usage that was zero. The key is a UUID derived from the run's ID rather than the ID itself, so the usage report adds no run ID to what the client is sent.

A message can hold more than one entry. A run resumed after a [tool approval](#tool-approval) continues the assistant message the approval is on, and the AI SDK merges message metadata, so that run's entry joins the earlier one rather than replacing it. Add the entries up for the message's usage:

```ts
const runUsage = message.metadata?.pydantic_ai?.run_usage ?? {}
const totalTokens = Object.values(runUsage).reduce((sum, run) => sum + (run.total_tokens ?? 0), 0)
```

[`dump_messages(include_usage=True)`][pydantic_ai.ui.vercel_ai.VercelAIAdapter.dump_messages] writes the same for stored history: each response's usage, under the key of the run that made it, so a page reloaded from that history adds up to what was streamed. Two kinds of response have no entry: one without a [`run_id`][pydantic_ai.messages.ModelResponse.run_id], and one the client is sent nothing of, such as a response holding only a `'private'` tool call, which has no message to carry its usage. [`load_messages`][pydantic_ai.ui.vercel_ai.VercelAIAdapter.load_messages] never reads `run_usage` back, since the client controls it.

Only a run that finishes reports its usage: one that errors or is cancelled sends no message metadata at all. Usage is off by default because the counts tell the client how much each run sent the model, including instructions and tool definitions the client never sees.

## Trust model

Vercel AI's request `messages` array is fully client-controlled (one more reason to [keep the history on the server](#keeping-the-history-on-the-server)), and the protocol round-trips approval responses and tool results through the message history. The [`VercelAIAdapter`][pydantic_ai.ui.vercel_ai.VercelAIAdapter] applies defaults to strip untrusted parts before the agent runs — see [Trust model for client-submitted messages](./overview.md#trust-model-for-client-submitted-messages) in the UI adapter overview, which covers system prompts, file URL schemes, uploaded files ([`allow_uploaded_files`][pydantic_ai.ui.UIAdapter.allow_uploaded_files]), workspace references ([`strip_workspace_refs`][pydantic_ai.ui.UIAdapter.strip_workspace_refs]), and unresolved tool calls. Those defaults don't make client-submitted history authentic — see [Trust boundary for client-supplied history](../message-history.md#trust-boundary-for-client-supplied-history).

## Keeping the history on the server

With [`manage_message_history='server'`](./overview.md#keeping-the-history-on-the-server), the adapter uses only the new turn from the messages `useChat` sends, so `useChat` can keep sending its whole history. To send only the last message instead, customize the request in `prepareSendMessagesRequest`. Keep the `messages` array: unlike the request in the AI SDK's own persistence guide, the adapter's request body requires it.

```ts
import { useChat } from '@ai-sdk/react';
import { DefaultChatTransport } from 'ai';

const { messages, sendMessage } = useChat({
  transport: new DefaultChatTransport({
    api: '/api/chat',
    prepareSendMessagesRequest: ({ id, messages, trigger, messageId, body }) => ({
      body: { ...body, id, trigger, messageId, messages: messages.slice(-1) },
    }),
  }),
});
```

The last message is all a turn needs: the user's new or edited message, the user message a regenerate answers again, or the assistant message carrying a frontend tool's output or a [tool approval](#tool-approval). Assistant message ids don't matter here: `useChat` makes up its own unless you pass `server_message_id`, and the adapter only matches the user message ids, which the stored history keeps.

## Compaction

[`CompactionPart`][pydantic_ai.messages.CompactionPart]s round-trip through Vercel AI data parts (`data-compaction`), so [compacted](../capabilities/compaction.md) conversations keep working when a frontend such as `useChat` holds the message history. A compaction item submitted by the frontend is honored — the conversation stays compacted — with two caveats. First, it is never trusted to stand in for the system prompt: whichever prompt applies per [System prompts and instructions](#system-prompts-and-instructions) still reaches the model on every request. Second, if the run also receives server-side `message_history` (see [Keeping the history on the server](#keeping-the-history-on-the-server)), frontend compaction items are ignored — everything before a compaction item is hidden from the model, so honoring one from the frontend would let it hide the server's stored history. See [Client-held history](../capabilities/compaction.md#client-held-history) for the trade-offs and the recommended server-side pattern.

## Structured content

A [`StructuredContent`][pydantic_ai.StructuredContent] item in a user prompt is dumped as a text part of the user message, so `useChat` shows its rendered text like any other user text. Its `value`, and its `tag` and `description` when set, ride the part's `providerMetadata` under `pydantic_ai.structured_content` as a JSON-encoded string, and the item loads back whole from it. It's a string rather than an object so the AI SDK passes it through untouched, since as a JavaScript object a value like `949.0` would come back as `949`; a frontend that wants to read the value, say to show the state, has to `JSON.parse` it. Like the rest of [client-submitted history](#trust-model), an item the client sends back is not re-rendered: the client controls its text and its `value`, which can disagree, and a [decision model](../models/decision.md#structured-input) is sent the `value`. See [Structured input](../input.md#structured-input).

## Citations

[Citations](../citations.md) reach the frontend in two ways:

- Each cited web page is sent once per message as a [`source-url`](https://ai-sdk.dev/docs/ai-sdk-ui/stream-protocol#source-url-part) part, so `useChat` can list the sources. Document sources aren't listed.
- The full citations are stored in the text part's `providerMetadata`, including excerpts, which can hold text from your own documents. The AI SDK sends it back unchanged, so the citations are still there when the frontend sends the messages back.

A few things to know:

- Consecutive text parts, such as Anthropic's separately cited blocks, are shown as one text part. Read citations from `citations` in the metadata, which match the combined text. When the frontend sends combined text back, its citations stay in the metadata but go to Anthropic as plain text.
- Anchor positions count characters the way Python does. JavaScript counts some characters, such as emoji, as two, so slice `Array.from(text)` rather than the string itself.
- Google and OpenAI Chat send citations at the end of the response. When a tool call follows the text, those citations don't reach the frontend, so they're also missing from the history it sends back.

## Enqueued messages

Messages [injected mid-run](../message-history.md#injecting-messages-mid-run) with [`ctx.enqueue()`][pydantic_ai.tools.RunContext.enqueue], such as a background task's result, are streamed as a `data-enqueued-messages` [data chunk](#data-chunks) with `id` set to the enqueue ID. Its `data.messages` holds the delivered messages in the shape [`VercelAIAdapter.dump_messages`][pydantic_ai.ui.vercel_ai.VercelAIAdapter.dump_messages] gives them. The AI SDK keeps the data part on the assistant message, and the chat doesn't show it unless your frontend renders that type. A frontend that holds the history sends it back on the next request, and [`VercelAIAdapter.load_messages`][pydantic_ai.ui.vercel_ai.VercelAIAdapter.load_messages] restores the messages at the position they were delivered in.

An enqueued system prompt, such as a capability's announcement, is only sent when the frontend [owns the system prompt](#system-prompts-and-instructions). Otherwise it would be stripped on the way back in, like any other system prompt the client sends, so it stays on the server. The other messages get the same handling as the rest of the submitted history. They round-trip as `dump_messages` output does, so [`TextContent.metadata`][pydantic_ai.messages.TextContent.metadata] is dropped and the text comes back as plain user text, except a [`StructuredContent`](#structured-content), which keeps its value.

## Rejected responses

When a streamed response is [rejected](../agent.md#rejected-responses) and another takes its place, such as when an output validator asks the model again, the step that streamed it ends with a `data-model-response-rejected` [data chunk](#data-chunks), and the response replacing it streams in a step of its own. The chunk's `data` holds the `run_step` and `attempt` that produced the rejected response, and its `outcome`: `'retried'` when the model was asked again, with the retry's `cause`, or `'replaced'` when a capability or another attempt at the request answered instead. The feedback the model is asked again with isn't included, as it's addressed to the model. A part the rejected response left open, because a capability cut it short, is ended first. Use the chunk to set the rejected step's text apart from the answer that follows; the AI SDK keeps it on the assistant message, and loading the messages back ignores it.

## MCP Apps

After the result of an [MCP Apps](../mcp/client.md#mcp-apps) tool call, the stream carries a `data-mcp-apps` [data chunk](#data-chunks) with `id` set to the tool call ID. Its `data`: `resourceUri`, `toolInput`, `result` (the full MCP `CallToolResult`), and `serverId` and `serverHash` (both the toolset `id`, when set). Dumped history keeps it as a data part; loading ignores it. A [`'redacted'` or `'private'`](./overview.md#tool-visibility) tool's result gets neither the chunk nor the data part, since they hold the full result.

To show the page with AI SDK UI's `experimental_MCPAppRenderer`, give it the resource URI as `toolMetadata.app` and the full result as `output`, both from the chunk. The tool part's own `output` is what the model saw, without the `structuredContent` and `_meta` the page needs:

```tsx
import { experimental_MCPAppRenderer as MCPAppRenderer } from '@ai-sdk/react';

type Message = UIMessage<unknown, { 'mcp-apps': { resourceUri: string; result: Record<string, unknown> } }>;

const app = message.parts.find(p => p.type === 'data-mcp-apps' && p.id === part.toolCallId);
const handlers = { allowedTools: ['select_day'], callTool, readResource };

return app?.type === 'data-mcp-apps' && part.state === 'output-available' ? (
  <MCPAppRenderer
    part={{
      ...part,
      toolMetadata: { app: { resourceUri: app.data.resourceUri, mimeType: 'text/html;profile=mcp-app' } },
      output: app.data.result,
    }}
    loadResource={loadResource}
    handlers={handlers}
    sandbox={sandbox}
  />
) : null;
```

`loadResource` returns `{ uri, mimeType, html, meta }` built from the first item of [`read_resource_for_app`][pydantic_ai.mcp.MCPToolset.read_resource_for_app]: its `uri`, `mimeType`, `text` and `_meta.ui`, which holds the CSP and permissions the renderer applies to the iframe. `callTool` and `readResource` post to your endpoint for [`call_tool_for_app`][pydantic_ai.mcp.MCPToolset.call_tool_for_app] and [`read_resource_for_app`][pydantic_ai.mcp.MCPToolset.read_resource_for_app]. The renderer refuses tools not in `allowedTools`.

## Tool Approval

!!! note
    Tool approval requires AI SDK UI v6 or later on the frontend.

Pydantic AI supports human-in-the-loop tool approval workflows with AI SDK UI, allowing users to approve or deny tool executions before they run. See the [deferred tool calls documentation](../deferred-tools.md#human-in-the-loop-tool-approval) for details on setting up tools that require approval.

If an approved tool needs the same workspace on the next request, save `result.workspace.ref`
in `on_complete` on your server (keyed by an authorized conversation identity), then pass that
saved ref as `workspace=` on the approval turn. Vercel AI messages do not carry workspace refs;
client-submitted history alone cannot resume a sandbox. See
[Continuing in the same workspace](../workspace.md#continuing-in-the-same-workspace).

To enable tool approval streaming, pass `sdk_version=6` to `dispatch_request`:

```py {test="skip - fragment: app is your web app" lint="skip"}
@app.post('/chat')
async def chat(request: Request) -> Response:
    return await VercelAIAdapter.dispatch_request(request, agent=agent, sdk_version=6)
```

When `sdk_version=6`, the adapter will:

1. Emit `tool-approval-request` chunks when tools with `requires_approval=True` are called
2. Automatically extract approval responses from follow-up requests
3. Emit `tool-output-denied` chunks for rejected tools

On the frontend, AI SDK UI's [`useChat`](https://ai-sdk.dev/docs/reference/ai-sdk-ui/use-chat) hook handles the approval flow. You can use the [`Confirmation`](https://ai-sdk.dev/elements/components/confirmation) component from AI Elements for a pre-built approval UI, or build your own using the hook's `addToolApprovalResponse` function.

Tool approval responses are trusted from the request by design, matching the protocol's round-trip through `useChat`'s `addToolApprovalResponse` and the reference Next.js backend. The decision itself must be an actual JSON boolean: `approved` is strictly typed, so any stand-in — `1` or `"true"` as much as `0` or `"false"` — fails request validation rather than being coerced into a decision. A `toolCallId` answered more than once with different answers, such as `approved: false` and then `approved: true`, is rejected with an `error` chunk, and no tool runs, since no single answer can be taken from them. An `approval-responded` part whose message also holds an output part for the same `toolCallId` is ignored. A conversation restored from a snapshot taken while the approved tool ran can hold both, and the output is the call's current state. With [`manage_message_history='server'`](overview.md#keeping-the-history-on-the-server), which is recommended for approval-gated tools, an approval has to answer a tool call that the stored history is waiting on: a request with an approval for a call that isn't pending is rejected with an `error` chunk, and no tool runs. Repeating the same answer for a pending call is accepted. If your application needs the approval decision itself tied to server-side state rather than the request, intercept [`DeferredToolRequests`][pydantic_ai.DeferredToolRequests], persist the approval IDs server-side, and pass explicit `deferred_tool_results` when resuming.

## Tool input validation

`tool-input-available` is emitted **after** the agent has validated the call against the tool's schema and any custom [`args_validator`](../tools-advanced.md#args-validator), so the chunk only fires once the args are known to be acceptable. The chunk's `input` field carries the raw arguments the model emitted.

When validation fails, the adapter emits `tool-input-error` instead of `tool-input-available`. The chunk carries the same `tool_call_id`, `tool_name`, and `input` (the raw arguments) plus an `error_text` field rendered from the message that will be sent back to the model. A [`'redacted'`](./overview.md#what-a-placeholder-replaces) tool's `error_text` is the placeholder instead, and a `'private'` tool's call isn't sent at all. When the validation failure is retryable, the agent retries the call (subject to the tool's `retries` setting) and emits a new `tool-input-(available|error)` for each attempt; when a custom validator raises [`ToolFailed`][pydantic_ai.exceptions.ToolFailed], the failure is terminal and no retry follows.

A call that isn't executed because a final result was already processed (see [`end_strategy`](../output.md#parallel-output-tool-calls)) isn't validated either. With `sdk_version=6` or later, it gets `tool-input-error` with its raw arguments, and the "not executed" return recorded in message history as its `error_text`. That includes a second output tool call, whose return reads "Output tool not used - a final result was already processed." With `sdk_version=5`, which has no `tool-input-error` chunk, such a call gets `tool-input-available` with its raw arguments, followed by `tool-output-available` carrying the "not executed" return. The return's [`outcome='skipped'`][pydantic_ai.messages.BaseToolReturnPart.outcome] rides the `tool-input-error` chunk's `providerMetadata` with `sdk_version=6` or later (the `tool-output-available` chunk of `sdk_version=5` has no slot for it), and `dump_messages` writes it into the part's metadata on every version. When the frontend sends the conversation back, the call loads again with `outcome='skipped'`, so a frontend can hide or style skipped calls by that field instead of matching the text.

With `sdk_version=6` or later, a call that a run error cut off after its arguments were streamed but before it ran gets `tool-input-error` too, with "Tool execution was interrupted by an error." as its `error_text`. So does an output tool call that a cancellation cut off before it was validated, with "The tool call was interrupted before a result was produced." None of these calls reach the frontend's `onToolCall`: a `tool-input-available` without `providerExecuted` would have the frontend run a call the server discarded. A function tool call that a cancellation cut off before it ran isn't closed at all: the stream ends with an `abort` chunk, which doesn't run it either. When the frontend sends the conversation back, each call closed with `tool-input-error` loads with its arguments and the outcome recorded in message history.

## System prompts and instructions

Pydantic AI supports two ways to provide guidance to the model: [`system_prompt`](../agent.md#system-prompts) (stored in the message history as [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart]s) and [`instructions`](../agent.md#instructions) (injected fresh on every request, never persisted). When you control the server side, `instructions` is the recommended default.

The `manage_system_prompt` setting below only matters if you use `system_prompt`. If you only use `instructions`, it doesn't affect you, since they're always applied regardless of the frontend message history.

For `system_prompt`, you choose who owns it with the `manage_system_prompt` parameter on [`VercelAIAdapter`][pydantic_ai.ui.vercel_ai.VercelAIAdapter]:

- `'server'` (default): the agent's configured `system_prompt` is authoritative. Any system message sent by the frontend is stripped with a warning (a malicious client could otherwise inject arbitrary instructions via crafted API requests), and the agent's own system prompt is reinjected at the head of the first request via the [`ReinjectSystemPrompt`][pydantic_ai.capabilities.ReinjectSystemPrompt] capability. When the history comes from the server (a `message_history` you pass, or a stored conversation), the reinjector replaces the system prompt that history opens with, which can be a stale copy of the agent's own, plus any other copy or dynamic rendering of the agent's prompt. It keeps the history's other system prompts, such as one an earlier run enqueued. A system prompt the server put right after the agent's, in the opening request, is replaced along with it.
- `'client'`: the frontend owns the system prompt. Frontend system messages are preserved as-is, and the agent's configured `system_prompt` is not injected — the caller is fully responsible for sending it on every turn if desired. To opt into fallback-to-configured behavior, add the [`ReinjectSystemPrompt`][pydantic_ai.capabilities.ReinjectSystemPrompt] capability to your agent. [Retry feedback](#message-metadata) is preserved along with them, so a frontend that attaches the `retry_feedback` claim to a system message of its own writing also reaches the model in the system voice. Reach for `'client'` only when the frontend is as trusted as the server.

```python {title="vercel_ai_client_managed_system_prompt.py"}
from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import Response

from pydantic_ai import Agent
from pydantic_ai.ui.vercel_ai import VercelAIAdapter

agent = Agent('{{ openai:medium }}')

app = FastAPI()


@app.post('/chat')
async def chat(request: Request) -> Response:
    return await VercelAIAdapter.dispatch_request(
        request, agent=agent, manage_system_prompt='client'
    )
```

On a model without a mid-conversation system role, set [`framing_announcement='always'`](../message-history.md#when-the-announcement-is-sent) if your app sends mid-conversation system prompts or uses [append-on-change instructions](../agent.md#appending-instruction-changes): Vercel AI frontends don't send those back, so with the default `'when_needed'` the announcement can drop out of the system prompt and change the cached prefix on later turns.

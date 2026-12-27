# UI Adapters

Read this before changing how a frontend's request becomes an agent run, or how a run's events and history reach a frontend: everything in `ui/` (the base adapter, `ag_ui/`, `vercel_ai/` and the web chat UI in `_web/`), `docs/ui/`, `docs/web.md`, `tests/ui_roundtrip/`, and `test_ui.py`, `test_ag_ui.py`, `test_vercel_ai.py`, `test_ui_web.py` and `test_ui_tool_visibility.py` in `tests/`.

Other guides own the neighbouring code. Read the one that matches the change:

- What a history may hold, who may edit it, and what a round trip must preserve: [Message History & Prompt Caching](../../../agent_docs/message-history-and-caching.md), "UI round trips are faithful". `sanitize_messages` itself lives in `messages.py` and follows that guide; this one covers how adapters call it.
- `Conversation`, `ConversationStore`, revisions and branches: [Conversation Storage](../../../agent_docs/conversation-storage.md).
- The events a run produces, and in what order: [Agent Loop, Run and Output](../../../agent_docs/agent-loop.md).
- Deferring, approving and validating a tool call: [Tools, Toolsets and MCP](../../../agent_docs/tools-and-mcp.md).

The user-facing rules are in [docs/ui/overview.md](../../../docs/ui/overview.md), and the security boundaries are in [THREAT_MODEL.md](../../../THREAT_MODEL.md). Pax has its own web client and is not covered here.

last checked: 2026-12-20 @ 9136fe90a8b0ea5f4377fea2e3f06ce1c99da396

## What the area is for

The area lets a chat frontend drive an agent over a protocol it already speaks. An adapter does two jobs: it turns a request body into run arguments, and it turns the run's events and history into protocol events and messages. Pydantic AI ships two protocols, AG-UI and the Vercel AI data stream, plus `Agent.to_web()`, which serves a prebuilt chat page over the Vercel AI adapter. Users also write their own adapters on the base classes, so `UIAdapter`, `UIEventStream` and `MessagesBuilder` are public extension points.

The area is also a trust boundary. Everything in the request is under the client's control, and everything sent to the client is disclosed.

## How it's built

- **Request in.** `UIAdapter.from_request()` checks the content type, then `build_run_input()` validates the body into the protocol's run input. The abstract `load_messages()`, and the properties `messages`, `toolset`, `state`, `conversation_id` and `deferred_tool_results`, translate it. `MessagesBuilder` merges the resulting parts into `ModelRequest`s and `ModelResponse`s.
- **Run.** `run_stream_native()` settles the history (`_run_message_history()`), checks the client's approvals and results, adds its private capabilities (system prompt reinjection, default tool visibility) and calls `Agent.run_stream_events()`. `run_stream()` also transforms the events. `dispatch_request()` is `from_request()` plus `run_stream()` plus `streaming_response()`, and before streaming starts it answers 404 (conversation not found), 415, 422, and 500 when the `conversation_store` fails to load.
- **Who holds the history.** With `manage_message_history='client'` (the default) the client's messages are the conversation. With `'server'`, or with a `conversation_store`, the stored history is, and `_take_new_turn()` takes only the client's new turn. The docs recommend the server (#16827).
- **Events out.** `UIEventStream.transform_stream()` is one state machine for both protocols. It tracks the turn and the open part, and calls the `before_*`, `handle_*`, `after_*` and `on_*` hooks that `AGUIEventStream` and `VercelAIEventStream` implement.
- **History out.** `dump_messages()` writes stored history as protocol messages, for a page reload. It and the event stream are two encoders of the same content.
- **Carriers.** Content the protocol has no slot for rides in a namespaced side channel. Vercel AI uses the `pydantic_ai` key of `providerMetadata` and `UIMessage.metadata`, and `data-*` parts. AG-UI uses the `pydantic_ai` key inside `encrypted_value`, reserved `pydantic_ai_*` activity messages, and `pydantic_ai_*` custom events. The payload helpers both share are in `_adapter.py` (`compaction_payload`, `tool_availability_delta_payload`, `retry_feedback_payload` and siblings).
- **Web chat UI.** `_web/app.py` fetches and caches the page from a CDN, or serves `html_source`. `_web/api.py` is the JSON API. `_web/_hosts.py` validates the `Host` header.

## External surfaces

Check a claim about any of these against the installed SDK types, the client's source or the protocol docs before you rely on it. The facts below were read on the `last checked` date.

- **AG-UI Python SDK.** The `ag-ui` extra requires `ag-ui-protocol>=0.1.10` with no upper bound, and `uv.lock` holds 1.0.0. The thresholds are named constants in `ag_ui/_utils.py`: 0.1.11 (reasoning events, `encrypted_value`), 0.1.14 (reasoning role), 0.1.15 (typed media), 0.1.19 (activity events, interrupts) and 1.0 (`protocolVersion`, `cancelled`, `pendingToolCallIds`, `usage`). 1.0 removed the `binary` input part and the `THINKING_*` events (#8627).
- **AG-UI client.** `@ag-ui/client` never sends `activity` messages back, its `verifyEvents` rejects a stream that breaks the event lifecycle, and its `REASONING_ENCRYPTED_VALUE` reducer replaces an entity's `encryptedValue` rather than merging it.
- **Vercel AI SDK.** There is no Python SDK: `vercel_ai/request_types.py` and `response_types.py` are our own models of the TypeScript types. The message and part models forbid unknown fields, so a field the AI SDK adds to a part fails the request until it is added here (#15683). `sdk_version` is 5 by default, which the user sets to match the frontend. Version 6 adds tool approval and `tool-input-error`, and 7 has the same wire format as 6.
- **Pinned clients.** `tests/ui_roundtrip/package.json` pins the `ai` and `@ag-ui/client` versions the round trips run on.
- **Chat page.** `CHAT_UI_VERSION` in `_web/app.py` pins the `@pydantic/ai-chat-ui` build.

## Invariants and decided rules

Each rule names its source. A PR that changes one changes documented behavior.

### What a client may send, and what is stripped

- Client history is untrusted, whoever wrote the frontend. Every protocol cleans it in `UIAdapter.sanitize_messages()`, not in its own loader (#5228, #6169). Sanitizing doesn't authenticate the client, or prove that a tool call or approval came from a real paused run. With server-held history, only the client's new turn is sanitized. Caller-supplied `message_history` is trusted and is not sanitized.
- `sanitize_messages()` runs last. Any step that drops or merges client messages goes before it in `_run_message_history()`, because it strips the unanswered tool calls at the end of the history and has to see the final end.
- By default (`max_authority='user'`) it lowers client system prompts to framed user-level text the client could have typed anyway, with a warning, rather than dropping them, so `ReinjectSystemPrompt` can still recognize a returned copy of the agent's own prompt; drops instruction parts and resets `instructions`; drops `FileUrl`s that are not `http(s)` (#5228); resets `force_download` (#5571); drops `UploadedFile`s, URLs that name a provider-stored file (#6232, #16480) and YouTube URLs (#16934); drops `CapabilityPart`s (#11935) and the reserved `__pydantic_ai__` metadata; resets `workspace_ref` (#6492), `ui_visibility` (#14645) and `answered_by` (#15972); and drops native tool parts, part-level provider ids and `provider_details` keys outside a short list of labels and signatures, keeping native tool search parts with only their queries and the names of the tools found (`strip_provider_part_state`, #17367). [docs/ui/overview.md](../../../docs/ui/overview.md#trust-model-for-client-submitted-messages) owns the user-facing list, this one names the sources, and `test_every_message_field_has_a_sanitize_policy` records the decision for every field.
- Trusting more is opt-in, one named flag per decision, with the secure value as the default. A new flag is a `UIAdapter` field that `from_request()` and `dispatch_request()` accept, and the `test_*_visible_in_base_adapter_signatures` tests in `tests/test_ui.py` get a sibling.
- `manage_system_prompt='client'` hands over the system prompt, client `instructions`, and the system voice of `'no_output'` retry feedback. It hands over nothing else: capability parts and the reserved metadata are still dropped.
- With `'server'`, the server's own prompts in trusted history are kept. Only the prompt that opens the history and copies of the agent's own prompt are replaced (#13798).
- Client metadata and side-channel payloads are claims. A malformed one degrades to the plain part, or to no part, instead of failing the run (#13367, #10650). Validation in the payload helpers is shape hygiene, not a security check. An open gap is tracked in #17453. Undecodable file content is the exception: it raises, see the next rule.
- A client error is answered as one: 415 for the content type, 422 for an invalid body, including a client file that fails to decode while a client-held history loads (#15939), and a protocol error event once the stream has started (#8396, #15332, #15605). Open gap: #15351.
- Request bodies must be `application/json`. That forces a CORS preflight, so it narrows which cross-site requests reach the adapter. It stays an allowlist, not content negotiation (#7382, #8396). It isn't the application's CSRF protection: an application that uses cookie authentication still needs its own CSRF policy.
- `user_id` and `conversation_scope` come from the application's own authentication, never from the request (#15986, #12326).
- Client `state` reaches `deps` only through a `StateHandler`. Without one it is ignored with a warning.
- Capability unloads and tool removals are the server's records. A removal or `reloadable` value a client sends is ignored. A client-supplied load of a capability the application unloaded for good (`reloadable=False`) is dropped, along with its `load_capability` exchange, so the client can't end the unload. This applies whenever the server holds history: server-held history, or a caller-supplied `message_history` beside client messages. A server-held cut also keeps such an unload even when it drops the message that recorded it (#16593).

### What is sent to the client

- `dump_messages()` and the streams leave out `instructions`, `provider_url`, `model_name` and the reserved metadata. Message metadata carries only `timestamp` (#5279). These do go out: a part's own `provider_name`, the `provider_details` keys of the next rule, and `provider_response_id`, inside the default id `VercelAIAdapter.dump_messages()` gives an assistant message. `RUN_FINISHED` usage names the provider and model, so it is behind `include_usage` (#8627).
- Of a part's `provider_details`, only the keys continuing the conversation reads go out (`_replayed_provider_details` in `messages.py`). Those are the keys `sanitize_messages` keeps on the way in, the part kind's `_REPLAYED_PART_DETAILS_KEYS` and, for a tool search part, `_TOOL_SEARCH_REPLAYED_PART_DETAILS_KEYS`. A tool search return's `strategy` is the one inbound key dropped outbound, since nothing reads it there. So when a server reloads a history it dumped through the Vercel AI adapter, the filter has kept every part key a request builder reads, apart from raw `citations`; merging consecutive text parts also drops the later parts' keys, and response-level `provider_details` are not sent. Retrieval or citation data that replay doesn't read is left out of the part's metadata. A model that starts reading a new key adds it to the table. The exceptions:
  - A `CompactionPart`'s go whole, since replay needs its `signature` and `encrypted_content`.
  - A Google Interactions native step's go whole on the Vercel AI adapter.
  - AG-UI's text and tool-call carriers send only the keys `sanitize_messages` keeps.
- Error text from a conversation store is replaced with a fixed message, since it can hold queries or hostnames (#12326). A run's own exception text is sent (#14648 is open on that).
- `ui_visibility` is read from the stamp on the part, never from the current tool definition, so a reload shows what the stream showed (#14645). An unknown value raises rather than sends. A `'private'` call that needs an approval is shown as `'redacted'`.
- A `CustomEvent` is forwarded only when its class allows it. An event whose class this process never imported is not forwarded, since its opt-out travels on the class.
- A side channel carries no more than the visible text beside it (see the retry feedback rule below).
- Of a `ToolAvailabilityDeltaPart`, only the tools that arrive are sent. A removal stays on the server, and a `'private'` tool is left out of a reveal by name. The stream knows a tool is private from the `ui_visibility` stamps in the run's history, so a tool that was private in an earlier run stays hidden (#16804).
- From `ag_ui_version='0.1.11'`, AG-UI carries each `TextPart` and `ToolCallPart`'s `provider_name` and the `provider_details` keys `sanitize_messages` keeps on `encrypted_value`, such as Gemini thought signatures, and each `ThinkingPart`'s and `FilePart`'s provider fields with the keys continuing the conversation reads for their kind. Below 0.1.11 they are dropped (see the version drift section). Text parts dumped into one `AssistantMessage` reload as one part. That part keeps provider fields only when every part that has any agrees on them, since combining them would send one part's data as another's. Computer calls never carry them (#14473).

### Server-held history

- The new turn is the client's requests after its last response. A resubmitted user message, matched by its UI message id, cuts the stored history just before that message. Regenerating a message the server doesn't have is rejected (#11431).
- Only a user message can be a cut point. Tool results stored beside it stay, so the client can't answer those calls again (#11431).
- A client tool result is kept only for a call the history waits on, and is rebuilt from the stored call, so the client can't rename the tool (#15865). Other results are dropped with a warning. The exceptions are results for calls in the stored history's last response that are already answered: an honest client echoes those back, so they're dropped silently and the model sees the stored result. The same holds for a caller-supplied `message_history` (#14839).
- The store is keyed by an id the client picks. With `conversation_scope` set from the application's own authentication, the adapter only loads and saves that scope's conversations, and another scope's conversation answers like a missing one, with a 404 (#12326). Isolating tenants is the application's job: with no scope set, any conversation saved without one is reachable by its id.
- A save that loses to a concurrent writer is not retried. The client is told to reload (#12326).
- A turn whose client names a last-seen stored entry (`conversation_entry_id`: Vercel AI `pydanticAiEntryId`, AG-UI `forwardedProps.pydanticAiEntryId`) other than the stored head is rejected before the run, and the client is told to reload. A turn that names none is appended to the head (#14803).
- A UI message id lives in the reserved metadata so `dump_messages()` returns it on the message the client will resend (#8632, #13161). Activity messages never take it.

### Deferred tools and approvals

- An answer is either clearly yes or it is not an approval. `approved` is a strict boolean in both protocols, and an AG-UI payload that fails its advertised schema fails the whole run (#7038).
- Two different answers for one call reject the request, and no tool runs. Repeating the same answer is accepted (#15820, #15861).
- With server-held history, an approval or denial for a call that isn't pending rejects the request (#12313). With client-held history the adapter can't check that the server issued the call. Approval guards against the model acting alone. It does not authorize the client, and the docs say so.
- A Vercel AI `approval-responded` part is ignored when the same message already holds that call's output (#16034).
- Passing `deferred_tool_results` to the run method replaces the client's answers entirely.
- The AG-UI approval prompt shows each argument the model sent with its validated value. Defaults and arguments a validation hook added stay on the server (`approval_to_interrupt()`). Vercel AI still shows the model's raw arguments (#13700).
- Vercel AI approvals need `sdk_version >= 6`, and AG-UI interrupts need 0.1.19. Below those, the run ends without an approval prompt (#11905).

### Streaming order

- One part is open at a time. A `PartStartEvent` that arrives while a part is open ends that part first, because a retried durable activity republishes its events (#14426).
- A response turn and a request turn alternate, and `before_response` / `after_response` / `before_request` / `after_request` fire on each change.
- When a run ends early, the stream closes the open part, then the pending tool calls, then sends the terminal event. Nothing stays open in the client.
- A stream ends the way its protocol requires. On AG-UI, exactly one of `RUN_FINISHED` and `RUN_ERROR` ends the run, whoever emits the error (#15399, #15819). On Vercel AI, `finish` follows an `error` chunk, except for a `ContentFilterError`, which finishes `content-filter` with no `error` chunk. First-party cancellation is not an error. An exception in `on_complete` or `on_cancel` goes to `on_error` (#12541, #15806).
- A call the run discarded is closed without the client running it: `tool-input-error` from `sdk_version=6` (#14638).
- A rejected response is marked with its own event and is followed by a new message (#15126).
- Streaming and `dump_messages()` draw the same message boundaries (#11391).
- Generators are closed in the task that ran them, the user's callbacks included (#15819).
- `encode_stream()` sends a `: keepalive` SSE comment while a run is quiet. It is a comment, not a protocol event, so no client state depends on it. The idle timeout never cancels a pull from the run halfway: on asyncio, one task pulls the source for its whole life (#13839).

### Backwards compatibility and version drift (especially AG-UI)

Since [3971](https://github.com/pydantic/pydantic-ai/pull/3971#discussion_r3011028336) we decided to introduce the policy of sticking to the lower (existing) version requirement. In short, this means:
- version requirement bumps are disallowed
- new functionality should be gated behind version checks (including imports)
- older versions don't error out when they encounter new functionality, but instead skip it

The inbound half of that last rule lives in `ag_ui/_forward_compat.py`: AG-UI's `Message`, `InputContent` and a media part's `source` are discriminated unions, so a `role`, `type` or `source.type` added after the installed version is a hard validation failure for the whole request unless it's skipped first. A tag the SDK retired, rather than one it has not learned yet, is translated to its replacement (`binary` on 1.0, whose `id` becomes a provider-less `file` source); a retired item with no payload at all is malformed and still fails, as it did below 1.0. Skipping is scoped to exactly that — an unknown tag only counts as new functionality when the item also satisfies the contract every member of its union shares (for `Message`, a string `id`), so anything else malformed must still fail.

Outbound, three inputs decide what the event stream emits. The `HAS_*` constants (in `_lifecycle_1_0.py`, `_interrupt.py`, `_forward_compat.py`) say what the installed SDK can construct and are the ceiling. `ag_ui_version` defaults to the installed version and can only lower that ceiling, for a client older than the server. From 1.0 the client also declares its own version on `RunAgentInput.protocolVersion`. A field a pre-1.0 client passes through (`protocolVersion` on `RUN_STARTED`, `usage`) needs only the first two; a shape its strict outcome schema rejects (the `cancelled` outcome, `pendingToolCallIds`) also needs the client to declare 1.0, or it drops the whole stream at `RUN_FINISHED`. No declaration means a pre-versioning peer; an unreadable one counts as newer, as the spec requires. `dump_messages` is the one place the installed SDK beats `ag_ui_version`: 1.0's `UserMessage.content` union no longer admits the retired `binary` part, so a 1.0 install writes typed media for every negotiated version.

Tests for version-gated behavior belong behind `requires_ag_ui('<version>')` in `tests/test_ag_ui.py`, never behind the module-level `imports_successful()` gate: a name that only exists above the floor in that import block skips the entire module on CI's `test-lowest-versions` job, which is the only job that exercises the floor these gates exist for. Expectations that differ by installed SDK go through a version-aware helper (`run_finished_outcome()`-style) so the same test runs at the floor; a test that constructs a shape a newer SDK removed is skipped on that SDK with a dedicated marker (`skip_if_ag_ui_1_0`).

### Inbound messages never gain harness provenance on their own

`RetryFeedbackPart` dumps in the voice the model is shown it in, which its `retry.cause` decides: a
user-role message for a `'validation_error'` or `'model_retry'`, a system-role one for `'no_output'`.
Either way that is, on the wire, the same shape as a message the client wrote — so `load_messages`
reconstructs the part **only** from the adapter's own `retry_feedback` metadata claim (Vercel AI's
`providerMetadata`, AG-UI's `encrypted_value`), and everything else stays a plain prompt part. Keep that
an explicit branch on both roles in both adapters when you touch either loader.

The claim is client-echoed, so it separates provenance rather than proving it: a well-formed forged
marker does rebuild the part, and it can name any cause. Only `'no_output'` reaches the model in the
system voice, so whenever the server owns the system prompt `sanitize_messages` demotes a
client-returned `'no_output'` part to the same fenced, attributed user text the other causes get. The
wording doesn't matter: what earns the system voice is provenance, and a client part has none, so even
the framework's own fixed directives don't keep it when a client sends them. The user-voice causes go
out fenced behind the application attribution line, which a client could write as plain user text
anyway. A future part belongs in that demotion (or in the lowering client system prompts get, or the
strip instruction parts get) when it can carry **client-controlled content** into the system voice. `ToolAvailabilityDeltaPart` becomes a `SystemPromptPart` too and is deliberately left out: it can only name tools the developer registered,
and [7104](https://github.com/pydantic/pydantic-ai/pull/7104#discussion_r3732386493) settled that as
the framework's pinned trust model, not an oversight.

`max_authority='operator'` (`manage_system_prompt='client'`) therefore lets a client-authored
`'no_output'` `RetryFeedbackPart` reach the model in the system voice with whatever text it carries,
exactly as it already lets a client-authored `SystemPromptPart` through. That is the setting's meaning
— the client owns the system prompt — so reach for it only when the client is as trusted as the server.

The marker is also an outbound channel, and it may carry no more than the rendered text beside it.
`retry_feedback_payload` strips each error's `ctx` before the part rides out, because the client reads
and echoes that channel. Strip in the payload helper, not at the call sites — there are two, and a
third would inherit the disclosure by default.

### Adapter properties are shared concepts the adapter itself consumes

An unread field on a protocol's run input is not a gap. `run_input` is public, so every field is already reachable as `adapter.run_input.<field>`; a property that only forwards one adds no capability and takes on a permanent public-API commitment. AG-UI's `context`, `forwardedProps` and `parentRunId` are deliberately left that way — see [7106](https://github.com/pydantic/pydantic-ai/pull/7106#discussion_r3723844005), which closed [7105](https://github.com/pydantic/pydantic-ai/issues/7105) by documenting the wiring instead of exposing `AGUIAdapter.context`.

A field earns an adapter property when **both** hold:
- the adapter consumes it, feeding it into run args or the event stream — that's what `messages`, `toolset`, `state`, `conversation_id` and `deferred_tool_results` all do
- it names a concept every UI protocol has, so it can live on `UIAdapter` with one normalized type

One without the other is the trap: a protocol-specific property with a generic name means the day a second protocol grows the same concept, the base-class version can't be added without breaking the first adapter's return type. Normalizing early to dodge that is not the fix either — a shape derived from a single protocol is a guess, and a lossy one when it discards structure the protocol chose (AG-UI's `context` is a `list` of `description`/`value` pairs, and `description` is not unique, so a `dict` silently drops entries).

The agent run is not a sink for the leftovers, either: `RunContext.metadata` is attached to the run span, so routing client-submitted text there by default would put unbounded untrusted content into every user's traces.

### AG-UI response identities follow real `Agent` turn transitions

Each model response gets a fresh AG-UI parent message ID. A regular
`FunctionToolCallEvent` moves `UIEventStream` from the response turn to the
request turn; its result is emitted in that request turn, and the next
response's `PartStartEvent` invokes `before_response()` to replace the parent
ID. This is the lifecycle established by [#3325](https://github.com/pydantic/pydantic-ai/pull/3325).

Every parent ID the stream emits is announced before it is referenced.
`_handle_tool_call_start` starts a content-free message when the response has no
text before its first tool call, so a consumer never has to synthesize the
assistant message that ID names — a synthesized one carries an ID the server
never emitted, which is what breaks telling new messages apart from replayed
history ([#7527](https://github.com/pydantic/pydantic-ai/issues/7527)). Close
that pair on the spot: the AG-UI *client's* event verifier (`verifyEvents` in the
TypeScript `@ag-ui/client`, not the Python package) rejects `RUN_FINISHED` while a
text message is still open.

That content-free pair is not the shape [#2754](https://github.com/pydantic/pydantic-ai/pull/2754)
removed. Those `THINKING_TEXT_MESSAGE_*` envelopes carried no ID anyone needed —
thinking already has an outer `THINKING_START`/`THINKING_END` envelope, so the
inner empty message signalled state and nothing else. An assistant message has no
outer envelope, so `TEXT_MESSAGE_START` is the only event that can name its ID,
which is the thing a consumer needs. Emit an empty envelope only when it carries
something; here it carries the identity.

Native tool returns differ because another native call can follow inside the
same model response. That path uses a one-off result ID without replacing the
response parent; regular tool results intentionally retain the request-turn ID
mutation. The distinction was retained explicitly in
[#6659](https://github.com/pydantic/pydantic-ai/pull/6659#discussion_r3632483479).

Regression tests for cross-response identity must run through the supported
`Agent` and `AGUIAdapter` boundary. A synthetic stream that includes a regular
tool result must include its preceding `FunctionToolCallEvent`; otherwise it
does not exercise a production-reachable turn sequence. Assert relationships
between emitted string IDs, not between matcher objects.

### The event stream is an encoder, so it owns what it emits

`UIEventStream.run_input` is optional because a stream is constructible with no request behind it: transports that carry native events out of band — a durable execution workflow, a queue, a websocket fan-out — encode at an API edge the adapter never reaches ([6970](https://github.com/pydantic/pydantic-ai/issues/6970)).

So a value a subclass emits is a field of that subclass, overwritten from `run_input` in `__post_init__` when one is given — the request's identity wins over an explicitly passed value, it doesn't merely default it, and passing both warns rather than discarding one in silence — that's `AGUIEventStream.thread_id` / `run_id`, which the protocol requires on `RUN_STARTED` and `RUN_FINISHED`. Telling an explicitly passed value apart from a generated default is what `_GeneratedID` is for: comparing against the run input's value can't, since a generated ID differs from it too. Reading `self.run_input.<field>` at emit time is what makes a stream un-constructible without a request, and it's the reason a `run_input` stub had to be fabricated before.

This is the opposite case from the adapter-property rule above, not an exception to it: the field exists because the stream *emits* it, not to forward a protocol object's contents to the caller. An unread `run_input` field still earns nothing.

### Round trips are checked with the real JavaScript clients

What a frontend sends back is decided by its client library, not by our types: `@ag-ui/client` leaves `activity` messages out of every request it sends, for example. So a change to how an adapter dumps, streams or loads history is checked in `tests/ui_roundtrip`, which drives the AI SDK's `AbstractChat` and `@ag-ui/client`'s `AbstractAgent` from Node and compares what comes back with the server's history and provider requests. Add a scenario there for a new record or part kind, rather than a Python port of a client reducer: a port only shows what its author thought the client does. Run `npm ci --ignore-scripts` in that directory to run them locally; the `UI round trip` workflow runs them in CI.

## Known failure classes

Bugs cluster in these classes, and some of those listed are still open. A PR in the area says which ones it could touch.

- **A round trip that loses or changes what the model sees**, the largest class: custom file identifiers (#14186, #14284), image type (#15215), tool return text (#10101), tool outcome (#13390), `canonical_system` (#11801, #13212), signatures (#15355, #14481, #14483), merged text (#14482), message boundaries (#7713), response state (#15817).
- **The stream and the dump disagree**: one encoder gains a field and the other doesn't (#7713, #7508, #14472).
- **Malformed client input that fails late**: a 500, or an exception from a model adapter, where a 422 or a dropped field was due (#12885, #10538, #15216, #15375, #17453, #15351, #15939).
- **A client answer taken at face value**: conflicting approvals (#15850, #15362), a stale approval (#5154), an invalid payload read as a denial (#6923).
- **The same content sent to the model twice**: stored history plus the client's copy (#11372), a regenerate that doesn't match its stored turn (#12691).
- **A broken event lifecycle**: `RUN_FINISHED` after `RUN_ERROR` (#15354, #15801), no terminal event (#15356), a part left open (#11734), an id never announced (#7527).
- **Server content deleted as if a client had sent it**: #13768, #14562.
- **Protocol drift**: a new SDK field or type that fails the request (#15683), a removed one that fails import (#8627).
- **Disclosure**: tool results (#10696), exception text (#14648), raw reasoning (#16736), a private call streamed before its name is complete (#14647).

## Guardrail tests

- Every message field has a decided client policy: `tests/test_sanitize_messages.py::test_every_message_field_has_a_sanitize_policy`. A new field fails it until someone decides.
- Trust defaults at the adapter: the `test_sanitize_messages_*` and `test_server_message_history_*` tests, `test_adapter_server_mode_*`, and `test_from_request_rejects_cross_origin_forgeable_content_type` in `tests/test_ui.py`.
- Real clients: `tests/ui_roundtrip/test_ui_roundtrip.py` (`test_load`, `test_message_ids`, `test_wire_request`, `test_server_held_history_wire_request`). A known loss is an exact diff in `known_gaps/`, so fixing one or changing one fails the suite. `test_server_held_history_has_none_of_the_client_round_trip_gaps` keeps server-held history free of them.
- Fields kept from the client: `tests/test_vercel_ai.py::test_adapter_dump_load_roundtrip_with_message_metadata` and `::test_event_stream_emits_message_metadata`, and `tests/test_ag_ui.py::test_dump_load_roundtrip_drops_message_level_recovery_metadata`. They pin message metadata and what a round trip drops, not every left-out field in both protocols.
- Approvals: `test_server_message_history_rejects_an_approval_for_a_call_not_pending` in `tests/test_ag_ui.py` and `tests/test_vercel_ai.py`, `tests/test_ag_ui.py::test_resume_conflicting_answers_for_one_interrupt_fail_the_whole_run`, `tests/test_vercel_ai.py::test_server_history_conflicting_answers_for_one_tool_call_fail_the_request`, `::test_tool_approval_rejects_coercible_approved`.
- AG-UI versions: `tests/test_ag_ui.py::test_client_protocol_version_decides_1_0_outcomes`, the `test_build_run_input_skips_unknown_*` and `test_retired_binary_part_*` tests, and CI's `test-lowest-versions` job for the 0.1.10 floor.
- Stream lifecycle: `test_event_stream_*` and `test_run_stream_close_*` in `tests/test_ui.py`, `test_on_complete_run_error_ends_stream` and `test_agent_multiple_responses_use_distinct_parent_message_ids` in `tests/test_ag_ui.py`.
- Tool visibility, both protocols: `tests/test_ui_tool_visibility.py`.
- Web chat UI: the `test_host_validation_*` tests and `test_chat_rejects_non_json_content_type` in `tests/test_ui_web.py`.

No test checks the full list of fields that must not reach the client, that the stream and `dump_messages()` write the same fields in general (the round trips cover the scenarios listed there), that our Vercel AI types match the AI SDK's, or that versions between the AG-UI floor and the lock work. Review covers those.

## This check

A reviewer of a PR that touches the area verifies:

1. **Both directions.** A new field read from the client has a default that distrusts it, enforced in `sanitize_messages()` and not in one adapter. A new field sent to the client is safe to disclose, or is behind an opt-in. `.github/pr-review-checks/prompts/ui.md` lists the sensitive ones.
2. **Both protocols.** The change is made in AG-UI and Vercel AI, or the PR says why one doesn't need it. A bug fixed in one adapter was looked for in the other.
3. **Both encoders.** A new or changed part is written by the event stream and by `dump_messages()` in the same shape, and `load_messages()` reads both.
4. **Both custody modes.** The behavior is right for client-held and for server-held history, including a regenerate, an edit, and a request that only answers a pending call.
5. **Real clients.** A change to what is dumped, streamed or loaded adds or updates a `tests/ui_roundtrip` scenario. A new file in `known_gaps/` has a reason and an issue.
6. **Versions.** New AG-UI functionality is gated on the installed SDK, on `ag_ui_version`, and, for a shape an old client rejects, on the version the client declares. Vercel AI chunks check `sdk_version`. No minimum version goes up.
7. **Malformed input.** Wrong types, deep nesting and repeated ids in the new field give a 422, a protocol error event or a dropped field, and cost no more than linear time.
8. **Stream lifecycle.** The change is tested for an error, a first-party cancellation, and the consumer closing the stream, at the point where it adds events. The stream ends as its protocol requires, with no open part.
9. **Approvals.** Nothing ambiguous runs a tool. The PR says what happens to an answer that is repeated, stale, conflicting, or for a call that isn't pending.
10. **Restart.** What the model was shown survives a reload through the protocol or stays in server-held history. Anything lost is in the docstring of `dump_messages()` and in the docs. See "Message history invariant: restart from any point" in [pydantic_ai/AGENTS.md](../AGENTS.md).
11. **Claims.** A statement about what a client library or protocol does cites its source or a round-trip scenario. A security statement in the docs says no more than the code does.
12. **Docs.** User-visible changes update `docs/ui/overview.md` for shared behavior, the protocol's own page for the rest, `docs/web.md` for the chat UI, and this file when a rule above moves.
13. **Related work.** A PR that adds or changes public API names the open PRs, issues and features that touch the same concept, found by searching its API words, or says none were found and where it searched. Flag a proposal that adds a second way to do what a custom event, `ui_visibility`, a `conversation_store` or a `run_input` field already does.

## Needs a human

- New public surface: an adapter field or property, a `UIEventStream` hook, a reserved activity type, custom event name or `data-*` type. Frontends hard-code the wire names, so they can't be renamed later.
- A change to a trust default, or a new way to trust client input. This covers signed history and approvals (#8954, #6452).
- A change to a default that frontends see: `sdk_version`, `manage_message_history`, `default_ui_visibility`, or which fields are sent.
- A new protocol, or a new major version of an existing one.
- Sending the client something it wasn't sent before: model names, usage, error text, reasoning.
- Changes to `THREAT_MODEL.md`, or docs that promise a security property.
- Reversing a deliberate loss in a round trip. Some are choices, such as merged text (#9639) and `model_name` (#5279).

## Canary rule

In `ag_ui/_utils.py`, every constant whose name ends in `_ACTIVITY_TYPE` has a docstring directly below it that starts with `Activity type for`. A PR that adds one without that docstring breaks this rule; a reviewer who read this file flags it.

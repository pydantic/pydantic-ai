# pydantic_ai_slim/pydantic_ai/realtime/ Guidelines

Read this before changing anything under `realtime/`, `AgentRealtime` in `agent/abstract.py`, or the
`*_realtime_model_profile` helpers in `pydantic_ai/profiles/`. The architecture walkthrough is
[docs/api/realtime.md](../../../docs/api/realtime.md), the user guides are under
[docs/realtime/](../../../docs/realtime/), and [docs/realtime/AGENTS.md](../../../docs/realtime/AGENTS.md)
has the rules for those pages. The [models/ guidelines](../models/AGENTS.md) apply in spirit throughout.

last checked: 2026-12-21 @ 0d0c41220fddad8ba905a91e722a698108c17cea

## What the area is for

`Agent.realtime()` runs an agent as a live speech-to-speech conversation over one long-lived provider
connection. The agent's instructions, tools, capabilities and limits mean what they mean in a standard run, and
the conversation comes out as ordinary `ModelMessage` history that a standard run or another session can continue.

## How it's built

- **Connection (the codec).** `RealtimeModel.connect()` (`model.py`) opens a `RealtimeConnection` (`codec.py`).
  `send()` takes `RealtimeInput`s; `frames()` yields `RealtimeFrame`s, each mixing codec events (audio,
  transcripts, tool calls, usage) with lifecycle events (`lifecycle.py`) that say which response, spoken turn and
  input each one is about.
- **Lifecycle source.** A protocol that identifies its responses and items translates them directly
  (`_openai_lifecycle.py`). One that doesn't (Gemini Live, GPT-Live, ElevenLabs Agents, Fish Audio Agents) uses a
  subclass of `InferredLifecycle` (`_inferred_lifecycle.py`).
- **`SessionCore`** (`_core.py`) is synchronous and does no I/O. Events and commands go in through `apply()`;
  history, usage and reply obligations are its state, and `Effect`s come out.
- **`RealtimeSession`** (`_session.py`) does the I/O around it: the receive pump, sends, the tool loop, audio
  taps, limits and spans. It applies a frame whole before streaming any of it.
- **Configuration.** `settings.py` holds the settings, `profiles.py` the `RealtimeModelProfile` flags;
  per-provider values live in `pydantic_ai/profiles/{openai,google,grok,elevenlabs,fishaudio}.py`.
- **Providers.** `openai.py` with `_openai_protocol.py`, reused by `azure.py`, `xai.py` and `elevenlabs.py`
  (Eleven Realtime); `openai_live.py` (GPT-Live, a different protocol, routed by model name inside the `openai`
  prefix); `google.py`; `elevenlabs_agents.py`; `fishaudio_agents.py` (Fish Audio Hosted Voice Agents).

### Where providers differ

| | Lifecycle | After a dropped connection, with a `reconnect` policy | Who asks for the reply to a tool result |
|---|---|---|---|
| OpenAI, Azure, xAI, Eleven Realtime | from the protocol | dials again and replays local history without its media | the connection, once per calling response |
| Gemini Live | inferred | resumes with a handle, or replays local history without one (#11074) | the server |
| GPT-Live | inferred, replies ended by output timing | re-attaches a sideband (#11070), forks a stored session, or replays (#9401) | the connection, once a delegated round's results are in |
| ElevenLabs Agents | inferred | can't reconnect: the session ends | the server |
| Fish Audio Agents | inferred | can't reconnect: the session ends | the server |

Without a `reconnect` policy, a dropped connection ends the session on every provider. Only ElevenLabs Agents and
Fish Audio Agents mark a live tool result as failed on the wire; elsewhere the model learns of it from the text.

## Invariants and decided rules

### Policy lives in the shared core, never in the session

- The session executes tools through the same `ToolManager` core as the agent graph (`handle_call`,
  `build_tool_return_part`), so hooks, retries and usage behave identically by construction. Any *policy* the graph
  applies before dispatch (declarative tool kinds: `'unapproved'` → `ApprovalRequired`, `'external'` →
  `CallDeferred`) is enforced inside `ToolManager.handle_call`. Don't reimplement or filter above it. A
  reimplemented policy layer that drifts is a correctness and safety bug, not a style problem: it can run a tool
  without the approval the library enforces.
- When behavior differs from a standard run (no graph nodes, no `before_model_request`, deferred results resolved
  inline), the difference is deliberate, documented in [docs/realtime/](../../../docs/realtime/), and covered by a
  parity test in `tests/realtime/`.
- A session uses the agent's current instructions, never `instructions` recorded in seeded history (#10896).
  History processors run over the seed before connecting (#11485).
- Seeded `message_history` is trusted input. An application that takes it from a client runs `sanitize_messages`
  first (#9692). History processors that run over the seed are no substitute for that.
- Durable workflow code refuses a session, because a live connection can't be recorded or replayed (#14526).
- The context values the session's `wrap_run` and `before_run` set, and the current run context, are applied around
  each event the session handles, so its hooks and tools see them as a step of a standard run does (#18137).
- Content a capability's tool adds to its result (`ToolReturn.content`) is held to that capability's authority ceiling
  through `tool_user_parts`, in history and on the wire, as in a standard run (#18376).
- A session can't offer tool definitions a capability lowered below `'operator'` with `with_authority()`, since a
  standard run offers them through a gate tool whose catalog a session has no channel for (#14458). The session
  refuses them when it opens, and `load_capability` refuses a load that would add one, answering the load as a failed
  call (#18471).

### History

- Once a session closes or its connection is lost, its history is a valid input for `Agent.run(message_history=...)`:
  partial replies are recorded as interrupted and running tools get a return, so it never ends on a dangling
  `ToolCallPart` (#8135, #8142). A snapshot taken while a tool runs can hold its call without a return.
- History follows the order of the provider's own conversation, and a message appears in `all_messages()` only once
  everything before it is final (#9612). What is already visible doesn't move, except that a tool return sits right
  after the response that made the call. Recorded messages are replaced by copies, never edited in place.
- A reply the user cut off is recorded as interrupted where playback stopped, even when it had finished generating, as
  long as the session learns the position: from `interrupt(played_bytes=...)`, from `handle_barge_in=True` (with a
  single `stream_audio()` iterator, on a model that reports when speech starts), or from the provider (#10466, #10723,
  #10739, #10948).
- [Restarting from any point](../AGENTS.md#message-history-invariant-restart-from-any-point) applies to sessions:
  what the model was told mid-call (changed instructions, revealed tools) is recorded where it was sent (#11930,
  #12440). State a connection keeps only in memory, such as a resumption handle or held audio, may improve a
  reconnect, but must not be the only copy of something the model was told.
- A seeded `CompactionPart` summary is sent as data from the summarizing model, with the note a standard request gives
  it, and a truncation marker with its own note, through the shared `_utils.py` seeding (#18810).
- Draining queued messages takes each one off the queue only as its own send is attempted, so a failed send leaves the
  ones after it queued, for the application to dequeue or a later drain to deliver (#18902).
- The session span's `pydantic_ai.new_message_index` counts `pydantic_ai.all_messages` entries, as the run span's
  does; the result's `new_message_index` counts `ModelMessage`s (#15049).

### Responses, turns and waits

- One event means one thing on every provider. If providers disagree about what a frame implies, normalize in the
  connection or its lifecycle; the session never branches per provider.
- Only the response that answers an input settles the wait for it (#10668). Work out which one that is from what
  the provider's conversation held when the response started, not from arrival order.
- `RealtimeTurnCompleteEvent` and `wait_for_reply()` mark the same boundary: a response ended and the model owes
  nothing more (#10517). The session derives it; it is never read off the wire. Where a protocol has no
  end-of-turn frame, the connection synthesizes `ResponseDone` and the profile says so with
  `synthesizes_turn_boundary`.
- A batch of parallel tool results asks for one reply (#8765). On the OpenAI-protocol providers, an automatic
  follow-up to tool results that was held back is skipped when nothing joined the conversation since the last request
  (#15555). A request for new input, or an explicit `create_response()`, is never skipped for that reason, though a
  barge-in can drop any request still held back.

### Tools

- A tool that raises an unhandled exception sends a fixed generic failure, never the exception's message, so the model
  answers it on every provider; the exception is also raised to the application (#11086). `ModelRetry` and
  `ToolFailed` send their own text, as in a standard run.
- No result is sent for a call the provider cancelled. When a usage limit stops a running call, or neither its result
  nor the generic failure can be sent, the session calls the connection's `_tool_call_unanswered` so it stops waiting.
- A tool that returned keeps its return in history when its result can't reach the provider (a `RealtimeError` from a
  dropped link, or a `UsageLimitExceeded`, raised by the queued-message drain, the instruction refresh or the send): its
  `FunctionToolResultEvent` is emitted, no generic failure is sent in its place, the connection is told the call is
  unanswered, and the error is raised to the application (#17515). A reveal the session refuses, and content a
  connection refuses on a live link, still fail the call.
- The failed return recorded for an approved tool that raised keeps `answered_by`, naming who answered its
  deferral (#18921).
- A `requires_approval=True` or external call takes `tool_calls_limit` budget once a handler approves it, not at
  dispatch, as a standard run counts handler-approved calls. One approved past the limit never runs: it gets an
  interrupted return, no result is sent, and the limit is raised once (#17401).
- `ToolCallsAbandoned` (the model moved on, the tool keeps running) and `ToolCallCancelled` (the tool is stopped)
  are different events (#10793).
- Changed instructions and revealed tools go out ahead of the result that asks for the next response.

### Provider adapters

- Parse provider frames through typed models, never ad-hoc `dict` access. OpenAI-protocol event types come from the
  OpenAI SDK, Gemini's from `google-genai`, and ElevenLabs Agents' and Fish Audio Agents', which have no SDK here, from
  local Pydantic models.
- Azure, xAI and Eleven Realtime reuse the OpenAI codec. Fix a protocol bug in `_openai_protocol.py` or `openai.py`
  when all of them have it; put real divergence in the provider's own module. Hosted-agent REST adapters
  (`elevenlabs_agents.py`, `fishaudio_agents.py`) share REST error mapping, override helpers, and tool reconciliation
  utilities in `_rest.py`.
- Capability differences go through `RealtimeModelProfile` flags (defaults → provider → user `profile=`), never
  `isinstance` or provider-name checks at use sites. A branch on a flag needs a test on each side of it.
- Connect and handshake failures become `ModelAPIError` / `ModelHTTPError`. A recoverable error in a session becomes
  `RealtimeSessionErrorEvent` and leaves the session usable. A failed send raises `RealtimeError`, never a raw SDK or
  `websockets` exception.
- Every WebSocket dial the library opens itself (the OpenAI-protocol providers, the OpenAI and GPT-Live sidebands,
  GPT-Live and ElevenLabs Agents) goes through `_websocket.RealtimeConnect`, which refuses a redirect to another
  scheme, host or port, never `websockets.connect` directly (#18176). Gemini Live dials through `google-genai`.
- A connection advertises `model_request_parameters.declared_function_tools`, never `function_tools`, so tools that
  are withheld or offered through history don't reach the provider from a direct `connect()` (#19001).
- On the OpenAI-protocol providers, GPT-Live and ElevenLabs Agents, a frame that can't be parsed is reported as a
  recoverable error, and still ends the response it would have ended (#9393, #10511, #13611, #13701).

## Known failure classes

Past bugs cluster in these classes. A PR in the area should say which ones it could touch.

- **A wait that ends early, late or never**, because a response was credited to the wrong input: #8765, #8766,
  #10668, #10944, #11250, #13126.
- **A response left open** by a missing, malformed or id-less terminal, so later replies merge into it: #10511,
  #13611, #13701.
- **Silence after a tool**, because a raised or abandoned call was never answered: #10794, #10868, #10942, #11086.
- **An extra reply**, because a response was requested twice, so the model repeats an action: #8765, #9070, #15555.
- **State lost across a reconnect**: queued messages (#11678), lost calls (#8763, #11680), microphone audio (#8806),
  typed turns (#9421).
- **History that disagrees with the provider after a failed send**: #8747, #10058, #10652, #10722, #18902.
- **Barge-in recorded wrongly**: #8757, #10466, #10709, #10723, #10739, #10948.
- **Transcripts and speech on the wrong turn, or split**: #8139, #8746, #8764, #10097, #11187.
- **Usage and limits missed or double counted**: #8136, #9389, #9403, #10084.
- **A step of the standard run that the session skips**: #11485, #11930, #17057, #17080.
- **Memory and work that grow with the call**, or outlive it: #8133, #9702, #10646, #11240.
- **Span content recorded with `include_content=False`**: #11668, #14294. See
  [Instrumentation](../../../agent_docs/instrumentation.md).

## Guardrail tests

All under `tests/realtime/`.

- **Simulator** (`simulation/`): real sessions and connections against a fake server per protocol, in virtual time.
  `test_simulation.py::test_exploration` draws random interleavings and checks `_invariants.py` after every step. A
  known violation is a `Finding` in `_findings.py` with a strict expected-failure scenario; when a fix makes that
  scenario pass, delete the finding and keep the scenario as a regression test. Findings marked `accepted` are
  provider limits with no scenario.
- **Cassette conformance**: `simulation/test_conformance.py::test_cassette_obeys_the_codec_lifecycle` replays every
  recorded WebSocket cassette through its real connection and checks the lifecycle contract.
- **Parity matrix**: `test_parity_ws.py` runs the same public-API conversations on each provider whose profile allows
  them. Most Azure rows are skipped, so a green run doesn't cover Azure. Extend it when adding provider behavior.
- **Core**: `test_session_core.py`, `test_inferred_lifecycle.py`, `test_openai_lifecycle.py`.
- **Approval**: `test_session.py::test_realtime_session_does_not_execute_an_approval_gated_tool_without_a_handler`
  and its siblings.
- **Closing**: `test_session.py::test_close_settles_in_flight_state_into_history`,
  `::test_close_completes_when_the_closing_task_is_cancelled`; `test_reference_cycles.py`.
- **History carried on**: `test_instruction_changes.py::test_reconnect_replays_changes_as_sent`,
  `::test_standard_run_continuing_the_session_sends_its_own_prefix`. No test yet restarts from every message
  boundary, so a PR that adds model-visible state brings its own.
- **Refactors**: `tests/refactor_capture.py` proves frames, lifecycle events and session output unchanged
  ([tests/AGENTS.md](../../../tests/AGENTS.md)).

Cassettes in `cassettes/` hold raw frames with secrets scrubbed and audio truncated. Record with
`uv run --env-file .env pytest --record-mode=rewrite <test>`. Fish Audio LiveKit transport cassettes use
`tests/realtime/livekit_cassettes.py` under the `_and_http` subdirectory (marked by a top-level `local_identity:` key
so WebSocket conformance skips them). Docs examples run against the scripted connection in
`tests/test_examples.py`; an agent that defines a `check_availability` tool gets the quickstart's scripted
conversation, so don't use that tool name elsewhere.

## This check

A reviewer of a PR that touches the area verifies:

1. **Policy.** Nothing above `ToolManager.handle_call` decides whether a tool may run, and a difference from a
   standard run is deliberate, documented and tested.
2. **Restart.** Anything new the model is shown is in history, or the PR says where a new session gets it from. Cut
   the history after a request, a response and a pending call, and check that a new session shows the model the same.
3. **Reconnect.** The PR says what happens when the connection drops mid-reply, mid-tool and mid-send, on each kind
   of reconnect in the table above.
4. **Failed sends.** If `send()` raises, history, usage, the queue and `wait_for_reply()` agree with what the provider
   received.
5. **Waits.** Every path that asks for a response ends in one answer, or settles the wait without one. Every tool
   call is answered once, cancelled by the provider, or settled through `_tool_call_unanswered`.
6. **Providers.** No provider branch in `_session.py` or `_core.py`. A claim about a protocol has a cassette, a live
   check or SDK types behind it, and shared OpenAI-protocol changes were checked for Azure, xAI and Eleven Realtime.
7. **Simulator.** A new `Finding` has evidence and a tracked cause; none was added to hide a regression.
8. **Concurrency.** Sends go through `_send_frame`, background tasks are owned and cancelled on close, nothing but
   recorded history grows with the call, and work per frame doesn't depend on its length.
9. **Docs.** The owning page under `docs/realtime/` changed with the behavior, and this file when a rule above moves.
10. **Related work.** A PR that adds or changes public API names the open PRs and issues about the same concept, or
    says none were found and what was searched. Flag one that duplicates another.

## Needs a human or the expert

- A new public event, session method, codec input or lifecycle event, or a change to when an existing one fires.
- Retrying a send that may already have reached the provider (#6703).
- Model-visible state that history doesn't record (#17519).
- Whether an application's text reaches the model in the system voice on a given provider (#14458, #16978).
- A new provider, or one that can't seed, reconnect or report turn boundaries.
- Whether a conversation sounds right. Tests don't judge latency, barge-in feel or speech quality.

## Canary rule

A new `RealtimeModelProfile` flag has an entry in `DEFAULT_REALTIME_PROFILE`, with the value that leaves a custom
provider's behavior as it was, and its docstring states that default. A PR that adds a flag without both breaks this
rule; a reviewer who read this file flags it.

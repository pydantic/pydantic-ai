<!-- braindump: rules extracted from PR review patterns -->

# pydantic_ai_slim/pydantic_ai/models/ Guidelines

Rendering history into a request must be deterministic and must keep every message in its trust channel: see [Message History & Prompt Caching](../../../agent_docs/message-history-and-caching.md), "Canonicalize on send" and "Trust tiers map to channels".

When you review a pull request that changes this directory, `providers/`, `profiles/`, `embeddings/` or `images/`, apply "This check" in [Provider Adapters](../../../agent_docs/provider-adapters.md).

## API Design

<!-- rule:912 -->
- Silently ignore unsupported generic tuning settings (`temperature`, sampling params, penalties, …) at runtime and document them in docstrings — a model that simply no-ops an unsupported knob keeps client code portable across models; failing noisily would break that portability (provider-namespaced settings like `google_*`/`openai_*` are governed by a separate rule below, not this one). Declare every generic setting a model class ignores in its `unsupported_settings` (all but `request_timeout`, `first_event_timeout`, `framing_announcement`, `thinking`, `cache` and `tool_choice`, which are resolved outside the adapter, and `thinking_summary`, an opt-in request for readable thinking that each adapter translates only where its API has a switch and otherwise ignores silently), never with an ad hoc warning: `Model.prepare_request` warns with `UnsupportedSettingWarning` for the ones that change what a request guarantees (`timeout`, `max_retries`, `stop_sequences`, `parallel_tool_calls=False`, `extra_headers`, `extra_body`), and stays silent for the tuning knobs. Declare `citations` on every class that never produces `TextPart.citations`, decision models included. A class that maps the citations its API returns without being asked doesn't declare it, as `settings.py` says providers that always cite ignore the setting.
<!-- rule:81 -->
- Apply identical response processing to both `request()` and `request_stream()` — if `request()` calls `_process_response()`, `request_stream()` must apply it to each chunk — Ensures streaming and non-streaming code paths support the same message types (`ToolCallPart`, `NativeToolCallPart`, `TextPart`, etc.) with consistent behavior, preventing bugs where features work in one mode but fail in the other
<!-- rule:598 -->
- Expose provider-specific data via `ModelResponse.provider_details` or `TextPart.provider_details` — prevents API bloat and maintains consistent provider integration patterns — Keeps the core response interface clean while allowing providers to expose logprobs, safety filters, content filtering, and usage metrics without breaking consistency across integrations
<!-- rule:26 -->
- Don't add preemptive client-side guards that reject provider-namespaced settings (`google_*`, `openai_*`, …) based on assumed capability limits; forward the setting the user opted into and let the provider API surface the actual incompatibility — the API is the authority on what it currently supports, so a client-side guard degrades functionality on outdated assumptions
- Never send a `*_UNSPECIFIED` enum value that the adapter picked itself or translated from another API's enum: leave the field out. The sentinel means no value is set, and the receiving API's enum may not list it. Precedent: `models/google_decisions.py::_input` checks for `MEDIA_RESOLUTION_UNSPECIFIED` before it translates a media resolution. Forward a user's value that the adapter sends in its original form unchanged, under the preemptive-guards rule above. Do not count on the request type to reject the sentinel. A type that unions a `Literal` with an open string type, such as google-genai's `UnrecognizedStr`, accepts any string
- Build a request only from `messages`, `model_settings` and `model_request_parameters`, plus the model's own profile, provider and `settings` (which `prepare_request` merges into `model_settings`). Don't read `RunContext`, capability or toolset objects, or context variables to decide what to send: `request_stream`'s `run_context` is there to be passed through, and context variables are for infrastructure that isn't request content (concurrency, warning suppression, download budgets, telemetry). If a model needs something new, add a provider-prefixed setting or a `ModelRequestParameters` field — durable execution ships these three inputs serialized to the process that makes the request, so it must be reproducible from them, which also keeps the model layer usable outside an agent run
<!-- rule:478 -->
- Token counting must mirror actual request parameters (`tools`, `system_prompt`, configs) and use identical message formatting — Ensures token count estimates match actual API usage, preventing billing surprises and quota errors
- Per-request injections or mutations of request content (message blocks, tool defs, instructions, cache breakpoints) must land on a set of positions chosen by message identity, not by history length (e.g. every user message). Never anchor to a position *defined as* the tail — "the last message", or any length-based index — because that position moves every turn, which shifts the cacheable prefix, so the provider silently re-processes the tail instead of reading from cache, a cost/latency regression that surfaces no error. Covering the last message is correct when it falls out of an identity rule that covers the others too; what is forbidden is making the tail itself the anchor. Stability is necessary but not sufficient: pinning to the first user message alone is stable and still wrong when the wire needs the injection later in the conversation, which is how `container_upload` blocks stopped reaching a fresh container (https://github.com/pydantic/pydantic-ai/issues/7775). Cover every position the API acts on *and will accept the injection at*, then check each one is identity-anchored. Those are different sets: Anthropic acts on a `container_upload` in a user message holding only `tool_result` blocks, and rejects the request for it, so that position is excluded on purpose

## Error Handling

<!-- rule:562 -->
- Raise explicit errors for unsupported model features (e.g. function tools, JSON/native output modes) that can't be formed for a given model — never silently skip or degrade — makes capability limits discoverable at runtime; unsupported settings are governed by the settings rules above, and unrepresentable content/message-part types by the rule below. `tests/models/test_request_feature_support.py` checks this rule against the wire: it sends each request feature (tools, output modes, instructions, `allow_image_output`, `CachePoint`, file input, replayed thinking) to each model class and expects a feature with a `ModelProfile` flag to be sent when the flag is on and to raise when it's off (a file in a user prompt may also be sent, as documented). Say what a class can form by setting that flag, not by listing the class in the test. Fix a drop this rule forbids rather than listing it; list an exception only with its reason: a documented filter, a deliberate skip, or a tracked gap
<!-- rule:65 -->
- Use exhaustive pattern matching for message part/content types in model adapters; raise explicit errors for unsupported types instead of filtering or assertions — Prevents silent data loss during message mapping and provides clear feedback when model APIs don't support certain content types (e.g., `FileContent`), making integration failures debuggable rather than mysterious
<!-- rule:433 -->
- Return `ModelResponse` with empty `parts=[]` but populated metadata (`finish_reason`, `timestamp`, `provider_response_id`) for recoverable API failures (content filters, empty content) — enables graceful degradation instead of cascading errors — Allows the system to handle provider-level failures gracefully by preserving response metadata for observability while signaling no usable content, preventing unnecessary exception propagation in model adapters

## Type System

<!-- rule:73 -->
- Use typed settings classes (e.g., `OpenAISettings`, `AnthropicSettings`) with provider-prefixed fields instead of `extra_body` or dict literals — Enables type checking and autocomplete for provider-specific config, preventing runtime errors from typos or invalid values
<!-- rule:972 -->
- Define Pydantic models to validate API responses — avoids `.get()` fragility and catches schema changes early — Prevents runtime errors from missing/malformed fields and provides type safety when parsing external API data

## General

<!-- rule:9 -->
- Place provider-specific code in the provider's own module (`models/{provider}.py`, or the `models/{provider}/` package), not shared modules — add functions consistently across all providers even if some are simple — Maintains clear architectural boundaries and prevents shared compatibility layers from accumulating provider-specific logic that becomes hard to maintain
- Turn a provider module into a `models/{provider}/` package once its module-level helpers form concerns that a reader of the `Model` class can skip. `models/anthropic/` is the reference layout for a provider with one `Model` subclass, and `models/openai/` for a provider with several:
  - With one `Model` subclass, define it in `__init__.py`. With several, give each `Model` subclass and each `StreamedResponse` subclass its own `_*.py` submodule, and define no class in `__init__.py`.
  - `__init__.py` exposes the public API. Import each public API name a submodule defines (`AnthropicStreamedResponse`, `AnthropicStaleThinkingBlockWarning`) into `__init__.py` and list it in `__all__`, along with every name the module exported before it became a package (the `*_content_ta` type adapters): the API docs render an imported name only when `__all__` lists it. Never list any other submodule helper there.
  - Each other concern gets its own `_*.py` submodule. A function in a `_*.py` submodule has no leading underscore, and neither has a class or constant that another module imports: the module name already marks it private.
  - The package's own `AGENTS.md` holds the rules for that provider alone. List it in the root `AGENTS.md`.

A model should read reveal modes through `self.tool_deferral_mode` and
`self.tool_addition_mode`, never directly from the corresponding profile keys. An adapter that
implements a reveal renderer must declare its supported values in
`supported_tool_deferral_modes` and `supported_tool_addition_modes`; the inherited empty sets are
the safe default for adapters with no renderer.

An adapter that honors `CompactionPart`s on the wire declares
`compaction_retains_standing_prompt`, sets
`_honors_compaction_boundaries = True`, and calls `self._trim_before_compaction()` from its own message-prep
step — never `_trim_messages_before_compaction` directly, and never restating what that declaration implies.
The declaration states only what the API does (does the item keep serving the window's system items);
turning that into trim behavior belongs to the one helper. Its renderer sends a part exactly when
`_compaction_part_is_wire_boundary` says it's a boundary, reading the payload from `CompactionPart.encrypted_content`
and `content`, never `provider_details`, and raises when it can't send the payload such a part carries
(OpenAI Responses takes only `encrypted_content`): skipping it would drop the history the trim cut away.
The flag and the call go together: the flag is what lets tool dispatch judge a compaction boundary with
the same `accepts_stateless_artifacts` the trim used. Without it, tool dispatch falls back to matching the
response's provider name, which can disagree with what the request kept. The declaration belongs on the
adapter, not the profile: eight providers route a profile of their own through `OpenAIResponsesModel`, so a profile key would be absent exactly where the wire format is
most certain. Where in a request build the trim belongs stays adapter mechanics (OpenAI Responses
resolves server-side state from the *untrimmed* history, so it keeps a separate trimmed view).

Such an adapter may also override `_durable_unit_messages` to return `self._trim_plain_history_before_compaction()`,
which drops the history before a compaction boundary from a durable model unit's input. Only do so once the request
it builds from the trimmed history is the one it builds from the whole history: return `messages` unchanged for every
setting under which it reads the history before the boundary (server-side state, history digests), and add the case
to `tests/models/test_durable_unit_messages.py`, which compares the two requests. Anything else it reads from the
whole history belongs in `_is_plain_history_before`, which keeps the history whenever that is present.

An adapter whose message mapping refuses a kind of file (image, document, audio, video) declares it
in `_unsupported_file_inputs`, and one that sends only some media types of a kind declares those in
`_supported_media_types` (OpenAI Chat Completions' WAV and MP3 audio, say). `Model.profile` narrows the file-input flags to them after every
other layer, which is what lets `Model.prepare_messages` replace a tool's file the adapter would refuse
with a note instead of failing the run. A refusal that depends on the model rather than the API belongs
in the profile instead (`supports_video_input` and `supported_image_media_types` in `google_model_profile`).

### Third-party model fallback

Custom `Model` subclasses that continue reading `tool_defs` degrade gracefully: all tools are fully
declared and availability deltas fall back to a system-text announcement. Deferral is not withheld
on that model. Reading `declared_tool_defs` and `visibility_of()` opts the adapter into withholding.

<!-- /braindump -->
- When a model forwards a generic `ModelSettings` field, add it to that field's `Supported by:` list in `pydantic_ai/settings.py` and leave it out of the class's `unsupported_settings`, and give a new `Model` class a case in `tests/models/test_model_settings_support.py` — that test probes each class's outgoing request and fails when a list, the declaration and the wire disagree.
- Narrow a capability by client class, never by the client's `base_url`. Where the gateway serves a model it must behave exactly as the provider's canonical API does, and the Pydantic AI Gateway — like an ordinary corporate proxy — reaches that API through the provider's normal SDK client carrying a proxy base URL. A host test therefore splits those callers off from the transport they actually reach and silently degrades them, which is why only the capabilities under the exception below are decided that way. Genuinely separate transports (`AsyncAnthropicBedrock`, `AsyncAnthropicVertex`, `AsyncAnthropicFoundry`, …) are distinct client classes and earn their own gates. Gate on the transport (the client class, or the client's own mode such as `genai.Client.vertexai`) only in the model's `_instance_profile_defaults()` or `profile`: turn the result into a profile flag there. Where the capability is used, read only a profile flag or the adapter's own declaration. A branch that sends one feature in each transport's own wire form is mapping, not a gate. Probe the gateway leg (`Model('<id>', provider='gateway')`) rather than reasoning about it; a model the gateway genuinely does not serve belongs in `UNSUPPORTED_GATEWAY_MODEL_NAMES`, not in a carve-out that leaves the id advertised and degraded.
- Default a capability by host only when all three hold: enabling it wrongly breaks correctness, disabling it wrongly only costs performance, and a proxy or gateway that reaches the canonical API can opt back in through the profile. Read the profile flag first, and fall back to the host only when no profile sets the flag. The current cases are `openai_responses_supports_websocket_stream_id`: named `stream_id` lanes on an endpoint without them hand one conversation another's answers, while lanes off only send concurrent requests over HTTP; `mistral_supports_user_message_after_tool_message`: an endpoint that rejects a `user` message after a `tool` message fails the request, while the `'OK'` separator only adds an assistant message; and `openai_responses_compact_supports_conversation_fields`, whose default also requires the model `gpt-6.1-sol`: an endpoint that rejects those fields on `/responses/compact` fails the compaction, while leaving them out only misses the prompt cache.
- A base URL is read as identity in two places only. Server-side state is scoped by endpoint through `Provider.shares_server_state_with`, which `Model.accepts_server_state` asks with the response's stored `provider_url`: a stored ID can only be looked up where it was created, a proxy alias overrides the hook, and nothing is read from credentials. The other is `_canonical_system.py::stateless_artifact_system`, for history recorded before responses carried `canonical_system`: a `google` or `google-cloud` response whose `provider_url` is the *other* first-party Google transport's host gets that transport's canonical system, so its thought signatures aren't replayed where they're rejected. It only tells the two Google transports apart, it reads only their first-party hosts, and any other URL, a gateway's or a proxy's included, keeps the name-based behavior. Don't add another: new history carries `canonical_system`.

## Errors and finish reasons

- Raise a provider error as its provider-neutral category (`ModelRateLimitError`, `ModelUnavailableError`, `ModelContextWindowExceededError` and the others in `pydantic_ai.exceptions`) through the helpers in `pydantic_ai/_model_errors.py`. Classify by the provider's status and error code or type, and by message text only where the provider gives no code. Name the source of each code in a comment. `FallbackModel` and `ModelFallback` fall back on any `ModelAPIError` by default, and `RetryOnModelErrors` retries by category, so an error that leaves as a bare SDK exception is neither fallen back from nor retried by default (https://github.com/pydantic/pydantic-ai/pull/9354).
- Wrap the SDK call that decodes a 200 body with `_decode_errors.py::map_decode_errors`, and a stream with `MapStreamDecodeErrors`. Pass a result the SDK may return as text through `check_json_response`, so the failure is a `ModelAPIError` (https://github.com/pydantic/pydantic-ai/pull/9350).
- Map every finish or stop reason the SDK type declares in the adapter's `*FINISH_REASON*MAP`, or exempt it in `tests/models/test_finish_reason_maps.py` with the reason. That test fails on an unmapped value and on a stale entry.

## Model classes that pass requests on

- `Model.__init_subclass__` wraps the methods a class defines under certain names. `request` and `request_stream` get special-token restoration, the per-request download budget and timing; `batch_decode` gets token restoration; `count_tokens`, `batch_encode` and `compact_messages` get the download budget. Reach a request that renders messages only through one of these methods.
- A model that hands requests to another model sets `_answers_requests_itself = False`, as `WrapperModel` and `FallbackModel` do, so the model that answers stamps the timing and restores the tokens.
- `WrapperModel.__getattr__` forwards only names the base `Model` does not define. When you add a method or property to `Model` that code outside the model reads, add a forwarding override to `WrapperModel` in the same pull request, and decide what `FallbackModel` answers for it. Precedents: `WrapperModel.resolve_cache_retention` and `WrapperModel.base_url`, each with a comment that says why.
- `FallbackModel` answers identity questions with its first candidate (`canonical_system`, `accepts_stateless_artifacts`, `base_url`) and lets each candidate prepare its own request. It does not implement `count_tokens`, `compact_messages` or the batch methods.
- `FallbackModel.profile` raises a `UserError` that is also a `NotImplementedError`, because each candidate has its own profile. Resolve per candidate through `fallback_model.models`, use the `ModelFallback` capability, or catch `NotImplementedError` where the model may be a `FallbackModel`, as `direct.py` does (https://github.com/pydantic/pydantic-ai/pull/14813).

## Model ids

- The model-name `Literal` aliases are curated lists for autocomplete, not catalogs. Add, replace and remove ids by the curation rule in `.agents/skills/add-new-model/SKILL.md` (https://github.com/pydantic/pydantic-ai/pull/12817). `tests/models/test_model_names.py` fails when `KnownModelName`, the per-provider aliases and the `gateway/` mirror disagree.
- A `gateway/` id is assumed served. Exclude an id in `UNSUPPORTED_GATEWAY_MODEL_NAMES` in `tests/models/test_model_names.py` only in a separate change, after a live run confirms the gateway refuses it, never when you add the id.

## Stream state at request boundaries

One stream can carry several provider requests, each opened by its own event. In a `StreamedResponse` that parses such a stream:

- List every piece of state the parser keeps between events: buffers, partial arguments, deferred events, index offsets.
- At each event that starts another request, emit or reset every piece on that list.
- Test each such event with a stream that leaves one part open of every kind the parser buffers.

A piece the boundary skips leaks into the next request. A test whose open part the parser emits at once, without buffering it, passes with the leak in place.

## Adapter structure

Each rule's precedent, and the rules for tool-call IDs, replay data, thinking, empty content, tool-return media and cache markers, are in [Provider Adapters](../../../agent_docs/provider-adapters.md). Read it before you add a part type, a native tool kind or a capability gate to an adapter.

- Map each part type in its own method, called from one exhaustive dispatch per message kind. An arm of one statement stays inline. A new part type adds one arm, never a branch nested in the mapping loop.
- Keep request-wide mapping state in a private dataclass that holds data only, unless a subclass overrides its methods.
- Map each response wire item in one function, called from both `_process_response` and the stream.
- Lower a part type most APIs can't render in `Model.prepare_messages`. An adapter that doesn't render it raises `_unprepared_part_error(part)` in one arm.
- Map native tool parts through one table per adapter, from `kind` to wire name.

## `TestModel`

Changes to the tool-call arguments and text `TestModel` generates are test scaffolding, not application behavior, so the "be scoped to the problem you are solving" and "leave behavior unchanged" requirements in the root `AGENTS.md` don't apply to them. A PR may change these values beyond the schema it was opened for, and may fold in fixes for other schemas `TestModel` crashes on or generates invalid data for, each fix with a test that fails on `main`. Arguments that are valid for their schema on `main` must stay valid, and a run must not newly crash: either is a regression. A changed value in a run that succeeds on `main` is a compatibility impact under [agent_docs/api-design.md](../../../agent_docs/api-design.md): add the `compatibility impact` label and a `[!WARNING]` section whose migration is updating snapshots, or pinning values with `custom_output_text`, `custom_output_args` or `FunctionModel`. Every other requirement still applies, and the exemption does not extend to `TestModel`'s parameters, its tool-call ids, how it estimates usage (usage that moves because the arguments or text changed is covered), its tool-calling flow (which tools it calls, on which request, and how it answers retry prompts), or `FunctionModel`.

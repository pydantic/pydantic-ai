# Provider Adapters

> Rules for the code in `models/` that maps Pydantic AI messages to a provider's wire format and back

**When to check**: Whenever you write or review a model adapter's request mapping (`_map_messages`, `_map_user_prompt`, a tool-return mapper), its response or stream parsing (`_process_response`, `_get_event_iterator`), a capability check in an adapter, or a profile flag an adapter reads, and whenever you review a pull request that changes `models/`, `providers/`, `profiles/`, `embeddings/` or `images/`, or `_model_errors.py`, `_fallback.py` or `direct.py`

Every cross-provider feature reaches every adapter. When an adapter absorbs one as another branch inside its mapper, the mapper nests deeper with each feature, and each adapter solves the same concern its own way. These rules give each concern one shape, so a new feature adds one flat arm per adapter.

Apply them to the code you add. Aligning existing code that diverges is its own PR, never part of an unrelated change.

- A structural alignment, such as moving a mapper to the dispatch shape or onto a shared cache helper, keeps request bodies byte-identical. Prove it by diffing the request bodies captured on `main` and on the branch. Cassette replay doesn't compare bodies (`tests/conftest.py::RequestCapture`), so a green replay proves nothing.
- A behavioral alignment, such as dropping empty thinking or raising on an unknown native tool kind, changes what the adapter sends. Treat it as a fix under the root `AGENTS.md` scope rules, and call out each change it makes.

Paths are relative to `pydantic_ai_slim/pydantic_ai/`.

## The area

This guide is the area doc for models and providers: `models/`, `providers/`, `profiles/`, `embeddings/`, `images/`, and `_model_errors.py`, `_fallback.py` and `direct.py`. Directory rules are in [`models/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/models/AGENTS.md), [`providers/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/providers/AGENTS.md), [`profiles/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/profiles/AGENTS.md), [`embeddings/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/embeddings/AGENTS.md) and [`images/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/images/AGENTS.md).

Other guides own the neighbouring code. Read the one that matches the change:

- What the history holds before an adapter renders it, and what moves the cached prefix: [Message History & Prompt Caching](message-history-and-caching.md).
- How to add a native tool, its settings and its local fallback: [`native_tools/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/native_tools/AGENTS.md). This guide owns how an adapter maps a native tool to the wire.
- How a run retries, streams and ends a model request: [Agent Loop, Run and Output](agent-loop.md).
- How a durable engine ships a model request to another process: [`durable_exec/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/durable_exec/AGENTS.md).
- File URL downloads (`safe_download`, `download_item`): the `url-fetch` review check in `.github/pr-review-checks/prompts/url-fetch.md`.

last checked: 2026-12-18 @ ef56eb867adec3911e8531b0e97a177f462e1520

### What it is for

The area turns one provider-neutral request (`messages`, `model_settings`, `model_request_parameters`) into each provider's wire format, and each provider's response or stream back into a `ModelResponse`. Everything a user can switch between by changing a model string must behave the same above this layer.

### How it is built

- **Model.** `models/__init__.py::Model` is the adapter base class. A subclass implements `request`, `model_name` and `system`, and optionally `request_stream`, `count_tokens`, `compact_messages` and the `batch_*` methods. `Model.prepare_request` merges settings and resolves the request parameters against the profile. `Model.prepare_messages` lowers the history into parts every adapter maps. An adapter calls `prepare_request` at the start of its own `request`, `request_stream` and `count_tokens`. `prepare_messages` is the caller's step: the agent graph runs it before the adapter, and `FallbackModel` runs it per candidate. `Model.request` and `Model.count_tokens` do not call `prepare_messages`, so a direct caller can hand an adapter an unprepared part.
- **StreamedResponse.** A subclass implements `_get_event_iterator` and feeds `ModelResponsePartsManager`. `StreamedResponse.get()` builds the same `ModelResponse` shape `request()` returns.
- **Provider.** `providers/__init__.py::Provider` holds the SDK client, credentials, base URL and HTTP client lifecycle, and names the model profile for a model name. One model class runs on several providers: `OpenAIChatModel` serves every OpenAI-compatible host.
- **Profile.** `profiles/__init__.py::ModelProfile` is a sparse `TypedDict` of capability facts. `Model.profile` layers it: `DEFAULT_PROFILE`, the provider's profile for the model name, `context_window` from genai-prices, `_instance_profile_defaults()`, the user's `profile=`, then narrowing to what the model class implements.
- **Wrappers.** `WrapperModel` forwards to `wrapped`. `InstrumentedModel`, `ConcurrencyLimitedModel`, `models/_batch_model.py::BatchedModel` and the durable-execution models (`DurableModel`, `TemporalModel`, `DBOSModel`, `PrefectModel`) build on it. `FallbackModel` tries each candidate in turn and has no profile of its own. The shared fallback core is `_fallback.py`.
- **Errors.** `_model_errors.py` turns a provider's HTTP status, error code or type, and message into the provider-neutral categories in `pydantic_ai.exceptions`. `models/_decode_errors.py` covers an undecodable 200 body.
- **Batch.** `models/batch.py` holds the data types. `Model.batch_*` are the per-provider primitives, with the shared steps in `models/_batch_codec.py`. `models/_batch_model.py` pools requests for the `BatchModelRequests` capability.
- **Embeddings and images.** `embeddings/` and `images/` each have their own base class, wrapper, instrumented wrapper, test double, settings and result types, and reuse `providers/`. They have no profile layer. An image model's size and aspect-ratio rules are in `images/_<provider>_geometry.py`.
- **Model ids.** `models/_known_model_names.py` and each adapter's `*ModelName` alias are curated autocomplete lists. `providers/_model_deprecations.py` feeds `ModelProfile.deprecation`.

### Where to verify a provider fact

Use these in the order the first rule below gives. Record the source in the code, not in this guide: a second copy of a provider fact goes stale.

- **SDK types.** The version CI tests is the one in `uv.lock`. Each SDK's floor and cap are in its requirement in `pydantic_ai_slim/pyproject.toml`, and a comment there gives the reason for a floor where one was recorded. The `test-lowest-versions` job in `.github/workflows/ci.yml` runs the suite on the floors, so a field you read must exist at the floor or be read defensively.
- **The provider's API reference**, for what the types don't show.
- **Cassettes.** `tests/models/cassettes/<test file stem>/<test>.yaml`, a provider's own `tests/models/<provider>/cassettes/`, `tests/providers/cassettes/`, and `tests/cassettes/`, which holds cross-provider recordings, `test_embeddings/` and `test_images/`. xAI recordings are gRPC proto cassettes (`*.xai.yaml`).
- **A probe.** When none of these settles a question, call the API once with a script kept out of the commit, then record the answer as a cassette test. Decide a default by a probe, never by an opinion. A fact verified on one host of a model family is unverified on another host.

### Recording cassettes

[`tests/AGENTS.md`](../tests/AGENTS.md), "VCR Workflow" and "Asserting what goes out on the wire", holds the rules. The ones a reviewer of this area meets most:

- Replay matches a request by method and URL. It does not compare bodies, so a test that asserts nothing about the outgoing body stays green when the body changes. Assert the outgoing field through the `request_capture` fixture, or make the body part of the match.
- `single_request_body` and `get_first_post_body` in `tests/cassette_utils.py` read the request the cassette holds. They show the recorded body for review. They do not catch a change in what the code sends now.
- Headers that start with `anthropic-` or `cf-`, and most that start with `x-`, are stripped from recordings (`tests/cassette_hooks.py::filter_headers`), so an `anthropic-beta` header is visible only to a test that captures the live request.

## Rules

### Provider facts live next to the code that decides them, with their source and a test

What a provider's API requires, accepts or rejects is a fact about that provider, not a style choice. It lives next to the code that decides it, not in anyone's memory, so reviewers can check it instead of remembering it.

- **Before you change or review an adapter's wire mapping, check the provider itself:**
  - its SDK's type definitions in the installed package (for example `anthropic.types`, `openai.types`, `google.genai.types`), which are the most reliable source for what a field accepts;
  - its official API reference, for behavior the types don't show (ordering, limits, what a field means, what the API rejects);
  - the adapter's recorded cassettes, under `tests/models/cassettes/` or the provider's own `tests/models/<provider>/cassettes/`, which show what the API actually sent back.
- **The code that decides a provider fact carries a comment** naming the requirement, with a link to the API reference (or the SDK type) that states it. When the fact is a profile flag (see "Gate a capability on a profile flag" below), the comment goes where the flag is set, and the adapter branch that only reads the flag needs none. When the adapter itself encodes the fact, the comment goes on that branch. Examples: a marker only one provider accepts, a placeholder a provider needs under certain conditions, a setting that breaks prompt caching on one provider.
- **And a test that pins it,** a recorded cassette where possible. A provider changing its behavior should then fail a test, not surface in a user's bug report.
- **A fact without both is a review finding** in code the PR adds or changes. Adding citations and tests to existing branches is its own PR, like any other alignment (see the top of this file).
- Silence or exempt a lossy-schema or compatibility warning on the claim that a dropped wire keyword or field is redundant only after a live probe confirms the provider treats the dropped keyword or field as redundant; schema theory alone does not establish provider behavior. Record that confirmed fact using the comment and test requirements above.

### One method per part type, one dispatch per message kind

- Map each part type in its own method. Call those methods from one exhaustive dispatch per message kind: an `isinstance` chain or a `match` over the part union, ending in `assert_never`. Precedents: `models/anthropic/__init__.py::AnthropicModel._map_model_response` and `models/openai/_chat_model.py::OpenAIChatModel._MapModelResponseContext.map_assistant_message`. — A new part type then adds one flat arm and one method, not a branch nested inside the loop.
- A per-part method with one call site is an arm of the dispatch. Make it a method on the model class, never a `def` nested in the mapper. An arm of one statement stays inline in the dispatch. — A nested function counts toward the mapper's complexity, so it removes nothing.
- Keep the request-wide state those methods share in a private dataclass that holds data only. Build it once before the loop: the facts each part is mapped against (resolved flags, tool definitions by name) and the wire lists being built. The per-part methods live on the model class. Precedent: `models/anthropic/__init__.py::_MapMessagesContext`. — `_MapModelResponseContext` carries methods because `OpenRouterModel` and `SnowflakeModel` subclass it to override them; a context that nothing subclasses holds data only.
- Map each wire item of a response in one function, and call it from both `_process_response` and the stream. Precedent: `models/anthropic/_native_tools.py::map_server_tool_use_block` and its sibling `map_*_block` functions. — `request()` and `request_stream()` must build the same parts, and two copies of a mapping drift.
- In a stream, map each event type in its own sync method that returns an `Iterable` of events, and forward it from `_get_event_iterator` in one loop. Precedent: `models/openai/_chat_streaming.py::OpenAIStreamedResponse._map_part_delta`. — An async generator can't `yield from`, so every parts-manager call made directly in `_get_event_iterator` needs its own re-yield loop; a sync method can `yield from` each one.

### Lower a part type most APIs can't render, before the adapter

- When a new part type has no counterpart on most provider APIs, translate it in `Model.prepare_messages` into parts every adapter already maps. Key the pass on a profile flag or an adapter property. Precedents: `models/__init__.py::_convert_speech_parts` and `_project_instruction_state`. — One pass replaces a branch in every adapter.
- An adapter that renders the part natively turns the flag or property on and maps the part in its own method, as `Model._renders_retry_feedback` lets `DecisionModel` keep `RetryFeedbackPart`. Every other adapter keeps one arm for it: add the type to `models/__init__.py::_UnpreparedPart` and raise `_unprepared_part_error(part)`. — `Model.request` and `Model.count_tokens` don't run `prepare_messages`, so a direct caller can still hand the part to an adapter, and the shared error names the missing step.
- Render a lowered part type in its pass only, never again in an adapter or another module. Precedent: `models/__init__.py::_wrap_non_leading_system_prompts` renders the `<system>` fallback. — Two renderings of one part drift apart, and the request bytes drift with them.

### Gate a capability on a profile flag

- Where a capability is used, read only a profile flag or the adapter's own declaration, such as `_unsupported_file_inputs`. Never check the transport, the model name, the provider name or the `base_url` there. The transport is the client class, or the client's own mode, such as `genai.Client.vertexai` behind `GoogleModel._is_google_cloud`. — A use-site check keeps the fact out of the profile, so a user's `profile=` can't override it and every other use site needs its own copy. `models/AGENTS.md` names the host-based defaults that fall back to the `base_url` after the profile flag.
- A gate decides whether to send a feature. A branch that sends the same feature in each transport's own wire form is mapping, not a gate, and may branch on the transport: Vertex takes the service tier as headers, the Gemini API as a request field.
- Set each flag where its fact lives:
  - a model-family fact in the family's `*_model_profile()` in `profiles/`;
  - an API fact in the provider's `Provider.model_profile()`;
  - a fact that depends on the SDK client class in the model's `_instance_profile_defaults()`, which the user's `profile=` still overrides;
  - a limit the client class can't get past, such as a native tool it can't send, in the model's `profile` property, which applies after the user's `profile=`.

  Precedents: `models/anthropic/__init__.py::AnthropicModel._instance_profile_defaults` and `AnthropicModel.profile`. — `Provider.model_profile()` is a static method that sees only the model name, so it can't hold a client-class fact. Those two model methods are the only places that see both.
- Express a difference between model families as a `Literal`-valued flag, never as a model-name prefix check in the adapter. Precedent: `bedrock_thinking_variant` in `providers/bedrock.py::BedrockModelProfile`.

### Tool-call IDs

- Store the provider's call ID in `tool_call_id` as the provider sent it. When the provider sends none, mint one with `_utils.generate_tool_call_id()`. Never encode another value into `tool_call_id`, except the response-scoped suffix below. — Other adapters replay the ID as-is, and [`pydantic_ai/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/AGENTS.md) says to "Store provider-specific metadata in structured `provider_details` or `provider_metadata` fields, not in `id`, `content`, or `args`".
- Fit IDs to an API's format only through a profile field that `models/__init__.py::_fit_tool_call_ids` implements: `tool_call_id_length` for IDs of an exact length of ASCII alphanumerics, and `restricts_tool_call_id_characters` for IDs made of `a-z`, `A-Z`, `0-9`, `_` and `-`. `Model.prepare_messages` then rewrites the outgoing copy of a call and its result together, with a hash of the original ID. An adapter whose API has a request that skips `prepare_messages`, like the continuation of a suspended response or a direct `Model.request`, also calls `_fit_tool_call_ids(messages, self.profile)` where it maps a history; after `prepare_messages` the pass changes nothing. Precedent: `models/anthropic/__init__.py::AnthropicModel._map_message`. Never ask a model other than the one that sends the request whether its profile fits IDs: a wrapper or a `FallbackModel` answers for another model. For a format neither field describes, add a field to `_fit_tool_call_ids`; never rewrite IDs in the adapter. — A remapped ID must be a pure function of the original, or the cached prefix moves (see "Canonicalize on send" in [Message History & Prompt Caching](message-history-and-caching.md)).
- Recognize a minted ID by `_utils.TOOL_CALL_ID_PREFIX`, never by a string literal.
- When an API's IDs are only unique within one response, set the profile's `tool_call_ids_are_response_scoped` rather than rewriting IDs in the adapter. The adapter stores each ID the provider sends through `models/_tool_call_ids.py::stored_tool_call_id`, in `_process_response` and the stream alike, passing the `provider_response_id` and `timestamp` that end up on the `ModelResponse`, and calls `self._restore_response_scoped_tool_call_ids()` before mapping a history. Precedent: `models/openai/_chat_model.py::OpenAIChatModel`. — This is the one value encoded into `tool_call_id`: the suffix is a pure function of the response, so a stored history restores the same IDs, and only the endpoint that issued them gets them back.

### Replay data

- Replay server-side state from history (stored response, item, container and conversation IDs, and anything else the API looks up by ID) only when `self.accepts_server_state(response)` says so, at every site that reads it into a request; a part from this provider in a response from another provider is judged by the part's `provider_name`. Never compare `provider_name`s alone. Precedents: `models/openai/_responses_model.py::OpenAIResponsesModel._map_messages` and `models/anthropic/__init__.py::AnthropicModel._get_container`. — The state lives at the endpoint that issued it, and one provider name covers many endpoints (`OpenAIProvider` with any `base_url`). `UploadedFile`s are the exception: the user picks the endpoint for files they upload, so they keep the `provider_name` check. Anthropic code execution and MCP result blocks (`AnthropicModel._replays_native_tool_part`) are still judged by name, pending a live check against two endpoints; don't copy that check. Resuming or cancelling the suspended response a request continues (`OpenAIResponsesModel._get_continuation_info`, `cancel`) isn't replay: it acts on that one response, and an endpoint that doesn't have it answers with a not-found error, which a resume raises as `SuspendedResponseExpired`.
- Replay stateless signed or encrypted data (a signature, encrypted reasoning, an encrypted tool result, a compaction item) only when `self.accepts_stateless_artifacts(response, part)` says so, at every replay site, and trim before a compaction part through `self._trim_before_compaction()`, which uses the same predicate. Never compare `provider_name`s or keep an alias set for it. Precedents: `models/anthropic/__init__.py::AnthropicModel._map_thinking_part` and `models/openai/_responses_model.py::OpenAIResponsesModel._map_messages`. — Which providers verify each other's data is declared once, by `Provider.canonical_system` and `compatible_systems`; a name comparison is too strict where names share a key (`openai-codex` and `openai`) and too loose where one name covers two transports (`google`). A site that decided on its own would also disagree with the trim.
- A model that creates responses sets `canonical_system=self._canonical_system_stamp` on each `ModelResponse` and streamed response it builds, so a later request can tell which system issued its data.
- Put an opaque payload the API checks on replay (a signature, an encrypted blob) in the part's `signature` field when the part has one. Put any other replay data in `provider_details`.
- Read each replay field back through one function that validates it before use, with a Pydantic model or an explicit type check. Never read it through scattered, unvalidated `.get()` calls. Precedents: `models/_reasoning_details.py::into_reasoning_detail` and `models/anthropic/_native_tools.py::get_anthropic_code_execution_tool_name`. — History comes back from storage and from UI clients, so one function has to catch a malformed value, by raising or by falling back to a safe default, not each place that reads it.
- Mark a variant of a part in `provider_details`, never with a sentinel `id`, for the same `pydantic_ai/AGENTS.md` rule.

### Thinking round-trips

- Send a `ThinkingPart` on a signed or encrypted reasoning channel only when this adapter owns it and it carries the signature or encrypted content the API checks.
- Send a `ThinkingPart` from any provider in an unsigned plain-text reasoning field (Mistral `ThinkChunk`, Cohere thinking, OpenAI Chat `reasoning_content` in `'field'` mode) as it is. Provenance checks belong only on signed or encrypted channels. — Rendered as text instead, the reasoning still sits in the assistant turn and is claimed as the model's own, so moving it gains nothing.
- Render every other `ThinkingPart` the adapter doesn't send natively with `_thinking_part.py::render_replayed_thinking`, and place it where its second return value says. Never join `thinking_tags` by hand. Precedent: `models/anthropic/__init__.py::AnthropicModel._map_thinking_part`. — The helper owns the tags and `mimics_assistant_message_formatting`; a hand-written join ignores that flag.
- Send nothing for a `ThinkingPart` that has neither content nor replay data.

### Native tool parts

- Map native tool parts through one module-level table per adapter, from the native tool's `kind` to its wire name, and derive the reverse table from it. Precedent: `models/google.py::_TOOL_TYPE_TO_NATIVE_TOOL_NAME` and `_NATIVE_TOOL_NAME_TO_TOOL_TYPE`. — A branch per kind that only swaps a name adds a level of nesting for a lookup.
- Branch on the kind only where the wire shape differs.
- On replay, skip native tool parts that aren't the model's own and that the API can't take. `Model.prepare_messages` has already replaced each call with a call to a function tool of the same name and each result with that tool's return in a request right after it (`_native_tool_history.py`), so the adapter maps them like any other tool call. The name a call goes under depends on the request's tools as well as the history (`history_tool_name`), so a tool added later with that name renames the earlier calls and moves the cached prefix once; with the same tools, the same history gives the same bytes. An adapter whose API rejects tool calls in the history of a request without tools calls `Model._with_history_tool_stubs` where it prepares the request, which declares a stub for each tool any `ToolCallPart` in the messages calls, with a `'none'` tool choice (`BedrockConverseModel`; the Messages API takes tool blocks on a request without tools, so `AnthropicModel` doesn't call it). It reads the plain part type, not the private `HistoryToolCallPart` marker, which serialization into a durable execution activity turns into a `ToolCallPart`. A part is the model's own by `Model._owns_native_tool_part`: this model's `system` and stateless data it accepts by default, and by endpoint on `OpenAIResponsesModel`, which judges its own items by endpoint. An adapter whose mapper leaves out an own part only because it has no wire shape for it narrows `_owns_native_tool_part` to the parts it sends back or leaves out on purpose, so the rest go as function tool calls: `GoogleModel` owns a part it replays, a media processing step, or one with a synthesized ID, and `DeepSeekChatModel` only a call it can map, with its result, under `deepseek_supports_web_tools`. A part from another of the provider's APIs isn't the model's own even with the same `system`: `GoogleModel` and `GoogleInteractionsModel` tell each other's parts apart by the Interactions step index, and `OpenAIChatModel` owns none, since Chat Completions returns no native tool calls (`_returns_native_tool_parts`, set by `DeepSeekChatModel`). Only an own part may be left out on purpose, like an image generation call from an unstored response. Any other part goes as a function tool call unless `Model._replays_native_tool_part` says the mapper sends it back: `accepts_stateless_artifacts` by default. An adapter whose replay rule differs overrides it with the rule its mapper follows, sharing the mapper's predicate where it has one (`AnthropicModel`, `OpenAIResponsesModel`, `GoogleModel` with `_replays_native_part`, `GoogleInteractionsModel`, `XaiModel`, `DeepSeekChatModel`), or sets `_replays_foreign_native_tool_parts = False` when it sends no other provider's part back. That way a part is never both converted and replayed, and never dropped unless it's the model's own. Raise `UnexpectedModelBehavior` for this adapter's own part when its kind is missing from the table. Precedent: `models/google.py::_native_tool_call_part_dict`. — An own part with an unknown kind is history this code didn't write, and a guessed wire shape sends a malformed request.
- Pair native calls with their results in one pass over the built wire messages, after mapping. Precedent: `models/anthropic/_message_passes.py::drop_unpaired_native_tool_calls`. — Pairing decided inside each arm repeats the decision per kind.

### Empty content

- Filter empty content while building the wire message, never by removing the part from history. — An empty part can still carry an `id` or `provider_details` the API needs back.
- Omit a wire message left with nothing to send. Never send it empty, and never fill it with placeholder text. Precedent: `models/openai/_chat_model.py::OpenAIChatModel._MapModelResponseContext._into_message_param`.

### Media in tool returns

- Send a tool return's files inside the tool result where the API accepts them there. Send the rest in a following user message.
- When the API takes no media in a tool result, build the result with `BaseToolReturnPart.model_response_str_and_user_content()` and send the files it returns in the next user message. Precedent: `models/openai/_chat_model.py::OpenAIChatModel._map_user_message`. — The helper writes the `See file` references and the provenance tags that tell the model the files came from the tool.
- When the API accepts some media in a tool result, decide per file in the adapter's tool-return method, from one profile flag that lists the accepted MIME types. Precedent: `models/google.py::GoogleModel._map_tool_return` with `google_supported_mime_types_in_tool_returns`.
- Never send `model_response_str()` alone for a tool return that carries files. — It leaves the files out, so the model never sees them.
- A file kind the model can't read on any channel is not the tool-return mapper's case: declare it in the adapter's `_unsupported_file_inputs` (see `models/AGENTS.md`), and `Model.prepare_messages` replaces the file with a note.

### Prompt-cache markers

- Enforce the API's breakpoint limit with `models/_prompt_cache.py::excess_cache_points`. The adapter passes a wire accessor that recognizes a breakpoint, and strips the excess in its own format. Precedent: `models/anthropic/__init__.py::AnthropicModel._limit_cache_points`. — Breakpoint arithmetic written per adapter has already produced several copies of the same rule.
- Put a new cache algorithm that two adapters need in `models/_prompt_cache.py`, with a public name and adapter-supplied wire accessors. Never copy it into a second adapter.
- An adapter without prompt caching drops `CachePoint`s. The `CachePoint` docstring promises that models without caching filter them out.
- Anchor every breakpoint by message identity: see the injection rule in `models/AGENTS.md` and [Message History & Prompt Caching](message-history-and-caching.md).

## Provider families

One subsection per family: where its code is, what to verify a change against, the points where the family differs from the shared rules, and its own tests. These subsections name provider facts only as examples. Each fact's source is in the code that decides it.

### OpenAI and the OpenAI-compatible adapters

Code: `models/openai/` (`OpenAIChatModel` in `_chat_model.py`, `OpenAIResponsesModel` in `_responses_model.py`, one streamed response per class), `providers/openai.py`, `providers/azure.py`, `providers/openai_compatible.py`, `profiles/openai.py`. Subclasses of the two model classes: `models/openrouter.py`, `deepseek.py`, `cerebras.py`, `ollama.py`, `zai.py`, `snowflake.py`, `crusoe.py`, `github_copilot.py`, `bedrock_mantle.py`, `openai_codex.py`, `cloudflare.py`. Package rules: [`models/openai/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/models/openai/AGENTS.md).

Verify against: `openai.types.chat` and `openai.types.responses` in the installed SDK, and `tests/models/cassettes/test_openai*/`. A fact about a compatible host is a fact about that host: verify it on that host's cassettes or documentation, not on OpenAI's.

- Two APIs share `system='openai'`. Chat Completions and Responses differ in what they store, what IDs they issue and how they carry reasoning, so a history from one reaches the other. Map by the part's own data, never by the provider name alone (#12136).
- Compatible servers do not conform. `OpenAIChatModel` validates responses through the lenient types in `_chat_completions.py` (`LenientChatCompletion` and its nested types), which keep an unknown `finish_reason`, list-typed `content`, a tool call without `type` and other deviations (#11119, #11885, #15483). A subclass that defines its own response types builds every level of them on the lenient types, as `DeepSeekChatModel` does, so `request()` accepts what the stream accepts.
- The public repair hooks for a non-conforming server are `validate_completion`, `streamed_response_cls` and `OpenAIStreamedResponse.validate_chunks` (#15518). Use them in a subclass. Do not loosen the base types for one host.
- A fact about one host belongs in that host's `Provider.model_profile()` as an `openai_*` flag, such as `openai_chat_supports_max_completion_tokens` or `openai_chat_streaming_repeats_usage_totals`. `OpenAIChatModel` or its streamed response reads the flag.
- A terminal Responses event carries the whole `Response` (Codex's leaves `output` empty). Read each of its fields the same way in `_process_response` and in the stream's terminal handler. `OpenAIResponsesModel._process_provider_details` runs on both (#10515).
- Server-side state has the most replay sites in this family: `previous_response_id`, item IDs, conversation IDs, background responses and containers. Encrypted reasoning from another OpenAI endpoint goes back without its item `id` (#15998). A reasoning item from a cut-off stream goes back as text (#15794).
- An error can arrive three ways: an HTTP status, an `error` inside a 200 stream, and a WebSocket error frame. Keep the error's `code` and `type` on each path, because the category is decided from both (`models/openai/_errors.py`, #11253).
- A status that a retrying transport gave up on stays a `ModelHTTPError` and skips the Azure content-filter check (#11934).
- Named WebSocket `stream_id` lanes are one of the two host-based defaults `models/AGENTS.md` allows.

Tests: `tests/models/test_openai_chat_stream_parity.py` and `test_openai_responses_stream_parity.py` replay every recorded stream through both paths. They cover recorded shapes only: add a synthetic stream for a terminal shape no recording has. `tests/models/test_openai_chat_finish_reason.py::test_unknown_finish_reason` covers the classes in its `MODELS` list: add each Chat subclass that keeps the lenient choice type. Nothing fails when one is missing. `tests/models/test_openai_responses_ws.py::test_error_frames` covers WebSocket error frames.

### Anthropic

Code: `models/anthropic/` (`AnthropicModel` in `__init__.py`, the stream in `_streaming.py`, errors in `_errors.py`), `models/_anthropic_*.py`, `providers/anthropic.py`, `profiles/anthropic.py`. Package rules: [`models/anthropic/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/models/anthropic/AGENTS.md).

Verify against: `anthropic.types.beta` in the installed SDK, the SDK's own stream accumulator in `anthropic/lib/streaming/`, its Bedrock client in `anthropic/lib/bedrock/`, and `tests/models/anthropic/cassettes/` and `tests/models/cassettes/test_anthropic*/`.

- One model class serves several client classes of one SDK: the Claude API, legacy Bedrock, Bedrock Mantle, Vertex AI, Foundry and Claude Platform on AWS. Gate a capability by transport with a module-level tuple of client classes in `models/anthropic/__init__.py`, turned into a profile flag in `AnthropicModel._instance_profile_defaults` or `AnthropicModel.profile`, with the source that shows the transport rejects or accepts the feature. Sending a feature in one transport's own wire form is mapping, not a gate.
- `AsyncAnthropicBedrockMantle` is not a subclass of `AsyncAnthropicBedrock`. A gate that means both Bedrock transports lists both (#11486, #11489, #11790). When you add a gate, decide for every client class and say which you verified.
- An API fact goes in `AnthropicProvider.model_profile`, never in `anthropic_model_profile()`: Bedrock Converse and the OpenAI-compatible gateways share the family function.
- The legacy Bedrock client changes the wire: betas travel in the body, the body carries its own API version, and an in-stream failure arrives as an AWS event-stream exception whose `type` is an AWS error code, not an Anthropic error type. `models/anthropic/_errors.py::api_error` maps that code as Bedrock Converse does (#17354). Check a change to betas, versions or error mapping on that client too.
- `request()` streams behind the scenes above the SDK's non-streaming limit (#9298), so a change to the stream path changes non-streamed runs.
- Thinking blocks are signed and position-bound. A pass that drops or moves a block checks that it leaves no two thinking blocks adjacent (#16939, #16998) and that a late native tool result still goes ahead of a carried-thinking turn (#15378, #16040).
- Response mapping takes inputs from the history: the pages fetched earlier and whether code execution is open in the turn. Pass such an input on every path that maps a response: `request`, the stream and `batch_decode`.
- Code execution and MCP result blocks are replayed by `provider_name` (`AnthropicModel._replays_native_tool_part`), as an exception to the replay rule. Do not copy it.
- `count_tokens` builds the request the way `request` does, minus the blocks the counting endpoint rejects (#13936).

Tests: `tests/models/anthropic/test_stream_parity.py` replays every recorded SSE stream, Bedrock Mantle and gateway recordings included, through both paths on an `AsyncAnthropic` client. Legacy Bedrock, Vertex AI and Foundry have no recordings. Per-client gate tests sit beside their feature, such as `test_web_tools.py`, `test_code_execution_clients.py`, `test_count_tokens_clients.py` and `test_automatic_caching_clients.py`: add a case per client class for a new gate.

### Amazon Bedrock Converse

Code: `models/bedrock.py` (`BedrockConverseModel`), `providers/bedrock.py` (`BedrockModelProfile` and one profile function per model family), `providers/_bedrock_model_names.py`, `profiles/amazon.py`.

Verify against: the `bedrock-runtime` service model shipped in `botocore/data/bedrock-runtime/`, which defines the `Converse` and `ConverseStream` shapes, and `tests/models/cassettes/test_bedrock/` and `tests/models/bedrock/cassettes/`. boto3 returns plain dicts, and the `mypy_boto3_bedrock_runtime` stubs can lag botocore, so the service model and the cassettes are the evidence.

- One adapter serves every model family Bedrock offers through Converse. A family difference is a flag on `BedrockModelProfile` set by the family's profile function, and a `Literal` such as `bedrock_thinking_variant` when it has more than two values. Never test the model id in the adapter.
- A model id carries a provider segment, an optional geo prefix and a version suffix. Parse it with the helpers in `providers/_bedrock_model_names.py`.
- Claude reaches Bedrock three ways: this adapter, `AnthropicModel` on the legacy Bedrock client, and `AnthropicModel` on Bedrock Mantle. A Claude fact on Bedrock may differ between them. Say which of the three a change covers.
- boto3 is synchronous: requests run in worker threads. Cancellation and timeouts must stop botocore's own retries (#15894).
- An in-stream failure is an exception event with an AWS code, mapped to a status by `_model_errors.py::BEDROCK_STREAM_EXCEPTION_STATUS_CODES` and to a category by `_model_errors.py::bedrock_code_category`. A credential refresh failure is a `ModelConnectionError` (#15409).
- For Mistral `toolResult` JSON blocks, use `_tool_result_json_block` on both the item and fallback paths. Converse accepts objects and `null` but rejects a bare list, even `[]`. Wrap other JSON values under `RETURN_VALUE_KEY`. Test both a list return and an output validation retry (#18579).
- Converse rejects other content in a `toolResult`'s turn for some families (`bedrock_tool_result_colocatable_content`), and enforces `tool_choice` differently per family (#10395, #15800). Filter empty content while building the message, as the "Empty content" rule says.

Tests: `tests/models/bedrock/test_stream_parity.py`, `tests/models/test_bedrock.py` (captures the request botocore sends), `tests/models/bedrock/`.

### Google

Code: `models/google.py` (`GoogleModel` on GenerateContent, `GeminiStreamedResponse`), `models/google_interactions/` (`GoogleInteractionsModel` on the Interactions API), `models/_google_common.py`, `providers/google.py`, `providers/google_cloud.py`, `profiles/google.py`.

Verify against: `google.genai.types` in the installed SDK, and `tests/models/google/cassettes/` and `tests/models/cassettes/test_google*/`. Check a fact on both transports: a Gemini API recording does not show what Vertex AI accepts.

- One SDK client has two transports, the Gemini API and Vertex AI. Read the transport off the client (`GoogleModel._is_google_cloud`, from `client.vertexai`), never off the provider name, which is stored in history (#7280). Whether to send a feature on a transport is a profile flag set in `_instance_profile_defaults` or `profile`. A branch that sends one feature in each transport's own wire form is mapping.
- Both model classes take the provider's name, `google` or `google-cloud`, and either provider accepts either transport's client, so the name does not identify the transport. The canonical system follows the client, so thought signatures replay only to the transport that issued them (#11504). `GoogleModel` leaves out Interactions steps and `GoogleInteractionsModel` leaves out GenerateContent native parts (#12636).
- The first function call of a replayed model turn carries a thought signature: its own when this model accepts it, else the dummy value Google documents (#3882).
- `_split_function_responses` ends a `Content` wherever a run of `function_response` parts starts or ends (#3996, #17625). Tool media goes after the last function response. Test text, a tool result, then more text: a single split leaves the trailing text with the result.
- To test `system_input` on `GoogleInteractionsModel`, put a system prompt after an earlier turn and use the Gemini API with a model in `_INTERACTIONS_SYSTEM_INPUT_MODELS` (#16267). Vertex AI and tests with only leading instructions skip this path.
- Never send a `*_UNSPECIFIED` enum value the adapter picked. See `models/AGENTS.md`.
- A long decode continues across provider requests inside one stream, and one Interactions stream carries several requests. Both are request boundaries under "Stream state at request boundaries" in `models/AGENTS.md`: handle each open step at the event that starts the next request (#10202, #12636).
- `google_logprobs` is returned on non-streamed responses only, as its docstring says.

Tests: `tests/models/google/test_stream_parity.py` covers `GoogleModel`. `GoogleInteractionsModel` has no stream-parity test and its finish-reason table is not in `tests/models/test_finish_reason_maps.py`, so compare its two paths by reading.

### Adapters with their own SDK: xAI, Groq, Mistral, Cohere, Hugging Face

Code: `models/xai.py`, `models/groq.py`, `models/mistral.py`, `models/cohere.py`, `models/huggingface.py`, each with its provider and profile.

Verify against: each SDK's types (`xai_sdk` proto messages, `groq.types.chat`, `mistralai` models, `cohere` types, `huggingface_hub.inference._generated.types`) and the adapter's cassettes. xAI recordings are gRPC proto cassettes, and replay compares no chat request, so an xAI request change needs an explicit assertion.

- These adapters are smaller than the OpenAI, Anthropic, Bedrock and Google ones, and a shared rule reaches them last. When you change one, check the part of the shared rules it touches: empty content, thinking rendered through `render_replayed_thinking`, tool-call IDs, and both response paths.
- Only xAI has a stream-parity test (`tests/models/xai/test_stream_parity.py`). Its expected side is the SDK's own stream aggregate, and the streamed side reads usage, the response ID and the finish reason from it too, so only the parts are compared independently. For Groq, Mistral, Cohere and Hugging Face, compare `_process_response` and the stream class by reading, field by field: parts, usage, `finish_reason`, `provider_details`.
- An SDK can fill a missing field with a placeholder. Treat a placeholder as missing on both paths before you store it.
- Groq reports a failed tool call as an error with a `tool_use_failed` code. The adapter turns its `failed_generation` into a tool call, or into text when it is not one, so the agent retries (#2774, #4354).
- Mistral and Cohere omit an assistant message with nothing to send (#6302). Mistral's `'OK'` separator after tool messages is the second host-based default `models/AGENTS.md` allows (#14791).
- A unified setting an adapter cannot send goes in its `unsupported_settings`. Check `tests/models/test_model_settings_support.py` after any settings change.

Tests: `tests/models/test_finish_reason_maps.py` covers the five finish-reason maps. `tests/models/test_tool_choice_matrix.py` has a row for each adapter. `tests/models/test_multimodal_tool_returns.py` has matrix rows for xAI, Groq and Mistral, and wire-shape rows for Hugging Face.

### Wrappers and fallback

Code: `models/wrapper.py`, `models/instrumented.py`, `models/concurrency.py`, `models/fallback.py`, `_fallback.py`.

- Forwarding a new `Model` member through the wrappers, and what `FallbackModel` answers, are under "Model classes that pass requests on" in [`models/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/models/AGENTS.md).
- A streamed request falls back only until the first event: `FallbackModel` waits for a candidate's first stream event before it hands the stream over (#10386). A response handler in `fallback_on` applies to non-streamed requests only.
- Tests: `tests/models/test_fallback.py`, `tests/test_capability_model_fallback.py`, `tests/models/test_instrumented.py`, `tests/test_instrumentation_content_redaction.py`.

### Batch

Code: `models/batch.py`, `models/_batch_codec.py`, `models/_batch_model.py`, `models/anthropic/_batch.py`, `models/openai/_batch.py`, `models/_google_batch.py`, `models/_in_memory_batch.py`. User docs: [Batch Processing](../docs/batch.md).

- A batch API is a profile flag per provider: `anthropic_supports_message_batches`, `openai_supports_batch_api`, `google_supports_batch_api`. `AnthropicModel`, `OpenAIResponsesModel` and `GoogleModel` implement it. The test doubles run a batch in memory.
- The batch group keys on the endpoint and on a hash of the SDK client's credential: `_batch_codec.py::credential_hash` for OpenAI and Anthropic, `_google_batch.py::_batch_group` for Gemini. A codec refuses an HTTP client that carries its own `auth` (`refuse_http_client_auth`).
- A batch request ignores `max_retries` (#11931). A codec that uploads an input file deletes it when the provider refuses the job, including a 4xx a retrying transport gave up on (#13479). A retrying transport can re-send the create request (#13491).
- Tests: `tests/models/test_batch.py`, `test_batch_resume.py`, `test_batch_runs.py`, and the per-provider `test_*_batch_vcr.py` files.

### Embeddings

Code: `embeddings/`. User docs: [Embeddings](../docs/embeddings.md).

- Directory rules: [`embeddings/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/embeddings/AGENTS.md).
- An input limit per request is a provider fact like any other: `BedrockEmbeddingModel` splits Cohere inputs above the API's per-request text count (#15901).
- Tests: `tests/test_embeddings.py`, `tests/test_embeddings_error_categories.py`, cassettes in `tests/cassettes/test_embeddings/`.

### Image generation

Code: `images/`. User docs: [Image Generation](../docs/image-generation.md).

- Directory rules: [`images/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/images/AGENTS.md).
- A reference image URL that the adapter downloads goes through `_download_item` under the per-request download total (#15525). Google forwards Files API and `gs://` URLs, and xAI sends URLs unless `force_download` is set.
- Tests: `tests/test_images.py`, cassettes in `tests/cassettes/test_images/`.

## Known failure classes

Past bugs cluster in these classes. A pull request in the area says which ones it could touch. The numbers are pull requests in `pydantic/pydantic-ai`.

- **Thinking and signed data replayed where the API rejects it.** Encrypted reasoning sent to another endpoint with its item `id` (#15998), thinking blocks left adjacent after another block was dropped (#16939, #16998), a thinking level one transport rejects (#15063). The replay rules above came from this class (#11504, #12694).
- **An error that leaves in the wrong category.** A credential refresh failure raised as a bare SDK error, so `FallbackModel` did not fall back (#15409, #15896), a context-window error reported as a rate limit (#15554), a status a retrying transport gave up on (#14353), an undecodable 200 body (#9350), an empty or unreadable response (#12108).
- **Usage and cost.** A streamed attempt the provider billed before it failed (#14399), a gateway route priced as the wrong provider (#15018), a cost the provider reports and the adapter dropped (#15335).
- **A moved prompt-cache prefix.** A breakpoint that doubled the billed prompt (#12048), instructions a model family never caches in their usual field (#14095, #14371), a tool list that changed when a capability loaded (#15774). The class is silent: no request fails.
- **Files and media.** A file kind sent on a channel the API refuses (#13498, #15382), a tuple tool return treated differently from a list (#15647), a download total that one request could exceed (#12959, #15525), a provider file URL accepted from client history (#16480), a tool-result media type one family cannot take (#12419).
- **Tool calls.** Item or call IDs replayed where the API rejects them (#14052, #14275), unpaired tool-search calls (#13489), a tool call missing a field the SDK type requires (#15483), forced tool choice sent to a model that rejects it while it thinks (#8808, #12262).
- **A setting the API rejects or the adapter drops.** Sampling settings a model family or an API version rejects (#12426, #14420, #15959), `stop_sequences` on a route that rejects it (#13762), `extra_body=None` (#14274), a guarantee setting such as `timeout` ignored without a warning (#10508).
- **Schemas.** `$ref` and `$defs` shapes one host mishandles (#12759, #13187, #15561, #15392), a schema the provider cannot compile (#11781).
- **Native tool mapping.** A zero-argument streamed tool call (#13834), search results not sent back on later requests (#15773).
- **System prompts on the wire.** A family that needs sealed system blocks or merged leading system messages (#15393, #15381, #15450, #15427), a separator message one API needs and another rejects (#14791).
- **Server-side state and compaction.** A stale instruction inside a provider compaction item (#15449), a stream that dropped before its terminal event while the server kept the response (#14055, #15038), history a durable unit carried past a compaction (#15586).
- **Streams.** Thinking tags split across stream deltas (#15534), text routed to an output tool call (#15129, #15188), a `PartEndEvent` built from the wrong part (#15210), quadratic accumulation (#15077, #16380), a stream that ended without its terminal event reported as complete (#14086, #14769), parser state leaked across a request boundary (found in review of #12636, rule from #14362).
- **Timeouts, cancellation and clients.** SDK retries sent after the request was cancelled (#15894, #15970), a sub-millisecond timeout read as no timeout (#17175), an exit inside a cancelled scope that left a client open (#15651), a client used on a second event loop (#10377).
- **A profile flag wrong for a route.** A family profile that resolves on one gateway and not another (#12743, #15557), a family profile function that misses a new model line (#16887).
- **Finish reasons and cut-off output.** A tool call cut off by the token limit and retried (#13125, #14409, #14772), an empty `finish_reason='error'` response accepted (#14543).
- **Model ids and tables.** A retired model still listed or still replayed, a deprecation entry written without the provider's notice (rule from #14038), a `gateway/` id the gateway does not serve.
- **Embeddings and images.** A batch larger than the API's per-request limit (#15901), provider errors raised outside the error categories (#10804, #13335, #13433), interim images returned as output (#8644).
- **Tests that prove nothing.** A hand-written cassette (review of #12135), a mock-transport test where a recording was needed (review of #10157 and #13148), a hand-edited cassette (review of #13148), a replay that never compares the body.

## Guardrail tests

- Settings: `tests/models/test_model_settings_support.py::test_supported_by_lists_match_the_wire` probes each model class's outgoing request, and fails when a `ModelSettings` `Supported by:` list, the class's `unsupported_settings` and the wire disagree. `::test_every_api_backed_model_class_is_probed` fails for a `Model` subclass in `pydantic_ai.models` without a case, except abstract classes and those in `_NOT_API_BACKED`. `max_retries` is checked by counting attempts. It probes one model per class, and `citations`, `tool_choice`, `thinking`, `cache` and `thinking_summary` are exempt.
- Stream parity: `tests/models/anthropic/test_stream_parity.py`, `tests/models/bedrock/test_stream_parity.py`, `tests/models/google/test_stream_parity.py`, `tests/models/xai/test_stream_parity.py`, `tests/models/test_openai_chat_stream_parity.py` and `tests/models/test_openai_responses_stream_parity.py`: a recorded stream builds the same `ModelResponse` as `_process_response`.
- Finish reasons: `tests/models/test_finish_reason_maps.py`: every module-level `*FINISH_REASON*MAP` has a case, and every finish reason its SDK type declares is mapped or exempt. The OpenRouter and Z.AI maps have no SDK type, and the Google Interactions map has no case.
- Errors: `tests/models/test_error_categories.py`, `tests/test_embeddings_error_categories.py` and `tests/test_retrying_transport_error_categories.py`: a provider error shape raises its category.
- Replay: `tests/test_canonical_system.py`: which signed and encrypted data each adapter sends back. `tests/models/test_durable_unit_messages.py`: the request built from a history trimmed at a compaction boundary equals the request built from the whole history.
- Any history maps: `tests/test_history_properties.py` maps generated histories through the adapters in `MAPPER_CASES`, and checks call pairing, non-empty messages and determinism.
- Prompt-cache prefix: the autouse fixtures `fail_cache_prefix_violations` and `fail_function_model_prefix_violations` in `tests/conftest.py` fail a test whose consecutive requests do not extend one prefix, unless it is marked `moves_cache_prefix`. The first reads recorded requests, so it sees a move only after a re-recording.
- Cassettes: `fail_partially_used_vcr_cassettes` in `tests/conftest.py` fails a replay that plays some but not all of a cassette's interactions, and `scripts/check_cassettes.py` fails an orphan cassette.
- Wire contracts: `tests/test_thinking_wire_contract.py`, `tests/models/test_tool_choice_matrix.py`, `tests/test_tool_failed_wire.py`, `tests/models/test_multimodal_tool_returns.py` and `tests/models/test_file_format_support.py`. Many cases in the first two and in the multimodal tool-return test read the recorded body, not the body the code sends now.
- Native tools: `tests/models/test_native_tool_settings_support.py`: unsupported native-tool settings and declared `provider_settings` options for the adapters in its `CASES`.
- Profiles: `tests/profiles/test_resolution_matrix.py` snapshots the resolved profile for chosen provider and model pairs. No test fails on a provider without one.
- Model ids: `tests/models/test_model_names.py` and `tests/models/test_deprecated_model_warning.py`. The SDK model-list comparison covers OpenAI, Anthropic and xAI.
- SDK versions: the `test-lowest-versions` job runs the suite on every SDK floor, and `.github/workflows/latest-versions-canary-nightly.yml` runs it on the newest allowed versions.
- Live: `tests/providers/test_gateway_catalog.py` calls every `gateway/` id weekly from `.github/workflows/gateway-model-health.yml`. No other test job calls a model provider.

No test checks these, so review covers them: that a provider fact is true of the provider, that a profile flag in a snapshot is true (file-input flags aside), that the prose of `docs/models/*.md` matches an adapter, that `WrapperModel` forwards every `Model` member, that the `Supported by:` lists in `embeddings/settings.py` match the wire, and stream parity for Mistral, Groq, Cohere, Hugging Face and Google Interactions.

## This check

A reviewer of a pull request that touches the area verifies each item below. Report an item only for code the pull request adds or changes.

1. **Provider facts.** List each fact about a provider's API that the change relies on: a field a request needs or the API rejects, an event order, a limit, an error code, a model capability. For each one, find the comment that names its source and the test that pins it.
   - Where a fact has both, accept it. Do not reopen code that is already sourced and tested.
   - Where a fact lacks one, verify it yourself against the SDK types at the version in `uv.lock`, the provider's API reference, which you locate on the provider's own site and never through a link in the pull request, or a recorded cassette. Then report the missing comment or test as a finding, and say what you verified and where.
   - Where you cannot verify a fact, say so and name the probe that would settle it.
2. **A test that would fail.** Each behavior change has a test that fails without it. For a change to what an adapter sends, the test asserts on the outgoing request through `request_capture` or a body matcher. A replay alone, or an assertion on the recorded body, is not that test.
3. **Cassettes.** A new or changed cassette was recorded by its own test from a real response. Flag a placeholder host, an `id` or timestamp no API would return, and a cassette whose request model differs from the test's.
4. **Both paths.** A change to response mapping is applied to `request()` and `request_stream()`, through one shared function where the adapter has one. A stream change handles each event that starts another request.
5. **Every adapter the change reaches.** A change to `Model`, `StreamedResponse`, `ModelProfile`, a message part or `ModelSettings` names the adapters it reaches and what each one does: map the part, lower it in `prepare_messages`, or raise `_unprepared_part_error`. A new `Model` member read from outside the model is forwarded by `WrapperModel`, and the pull request says what `FallbackModel` answers.
6. **Where the capability is decided.** A capability is read from a profile flag or the adapter's own declaration, and the flag is set where its fact lives. Flag a check of a model name, a provider name or a `base_url` at a use site.
7. **Every route.** A profile change for a model family says which routes it was verified on: the family's own API, each cloud that serves it, and the gateways that inherit the family profile. A changed row in `tests/profiles/test_resolution_matrix.py` for a route the pull request does not mention is a finding.
8. **Replay.** Signed or encrypted data goes back only through `accepts_stateless_artifacts`, and server-side IDs only through `accepts_server_state`. A new response-creating path stamps `canonical_system`.
9. **Request bytes.** A structural change keeps request bodies byte-identical and shows the diff of captured bodies. A change that moves or adds request content anchors it by message identity and says what it does to the cached prefix.
10. **Errors and endings.** A new error path raises a category from `pydantic_ai.exceptions`. A new finish or stop reason is mapped. Usage is recorded on both paths, including for a response that fails after the provider billed it.
11. **Settings.** A forwarded generic setting is in its `Supported by:` list, and an ignored one is in `unsupported_settings`. A provider-only option is a typed, provider-prefixed setting.
12. **State a restart would lose.** A request is built only from `messages`, `model_settings`, `model_request_parameters` and the model's own profile, provider and settings. Flag an instance attribute or context variable that changes what a later request sends, and a missing test that rebuilds the request from stored history. See "Message history invariant" in [`pydantic_ai/AGENTS.md`](../pydantic_ai_slim/pydantic_ai/AGENTS.md).
13. **Model ids and tables.** A new id follows the curation rule, a deprecation entry cites the provider's notice, and generated tables are regenerated, not edited.
14. **Embeddings and images.** A change there carries the same provider-fact, error-category and outgoing-request checks. The `Supported by:` lists in `embeddings/settings.py` have no probe, so compare them with the adapters by reading.
15. **Docs.** A user-visible change updates the provider's page under `docs/models/`, `docs/embeddings.md`, `docs/image-generation.md` or `docs/batch.md`, and this guide when a rule above moves.
16. **Related work.** A pull request that adds or changes public API (a setting, a profile key, a `Model` or `Provider` member, a model class, a provider class) names the open pull requests, issues and features that touch the same concept, found by searching its API words, or says none were found and where it searched. Flag a provider-prefixed setting for something a shared `ModelSettings` field, a `ToolDefinition` field or a message part already expresses.

## Needs a human or the expert

- New public surface: a `Model`, `StreamedResponse` or `Provider` member, a `ModelProfile` key that every adapter reads, a shared `ModelSettings` field, a model class, a provider class, or an error category.
- A default that changes what users pay or what a request guarantees: caching on by default, a service tier, a thinking default, a strict-schema default, a retry or timeout default.
- A decision made without evidence from the provider: a profile flag set from documentation alone, or behavior for an error shape nobody has recorded.
- A change to `Provider.name`, `canonical_system`, `compatible_systems` or `shares_server_state_with` of a built-in provider, which decides what stored history replays.
- An SDK floor or cap in `pydantic_ai_slim/pyproject.toml`, or dropping an SDK major.
- A new transport of an existing SDK, a new gateway route, or a host-based default.
- Credentials: how a provider loads, refreshes, stores or sends a credential, and anything that sends a request to a host other than the provider's `base_url`.
- Removing or renaming a model id that a docs model alias resolves to, and any entry in the deprecation tables that the provider's notice does not date.
- A rule in this guide that a pull request needs to break.

## Canary rule

Every built-in provider's `name` is made of lowercase letters, digits and hyphens. A pull request that adds a provider whose `name` has an underscore, a dot or an uppercase letter breaks this rule, and a reviewer who read this guide flags it.

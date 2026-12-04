---
description: "Pydantic AI upgrade guide and changelog: the breaking changes in each release, how to install V2, and the recommended path to migrate your code from V1."
---

# Upgrade Guide

In September 2025, Pydantic AI reached V1 and committed to API stability: no changes that break your code until V2. V2 is now available, collecting the breaking and behavior changes that stability guarantee didn't allow. This guide is the canonical place to learn what's in V2, how to install it, and how to upgrade; for the guarantees behind these version numbers, see the [Version Policy](version-policy.md).

## Deprecations

Functionality deprecated in a V2 release keeps working until V3, and using it raises a `PydanticAIDeprecationWarning` naming its replacement. Resolving these as they appear is the smooth path to the next major, the same way [resolving V1's warnings](#changes-covered-by-deprecation-warnings) was the smooth path to this one.

### Deprecated in V2, to be removed in V3

- Calling a [`RunUsage`][pydantic_ai.usage.RunUsage], as in V1's `result.usage()`, returns that same usage and warns. `usage` became a property in V2, and the call used to raise `TypeError: 'RunUsage' object is not callable`, which code that wraps usage accounting in `except Exception` turned into silently zero usage. Drop the parentheses: `result.usage`.
- [`RetryPromptPart`][pydantic_ai.messages.RetryPromptPart] is deprecated in favor of the two parts it conflated: a retry that answers a tool call is that call's own [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] with `outcome='retried'`, and one that answers no tool call is a [`RetryFeedbackPart`][pydantic_ai.messages.RetryFeedbackPart]. The old part reached the model as bare user text in the second case, which the model couldn't tell from something a person wrote ([#6404](https://github.com/pydantic/pydantic-ai/issues/6404), [#7799](https://github.com/pydantic/pydantic-ai/issues/7799)). Pydantic AI no longer emits it, and constructing one warns.
    - **What keeps working:** a `'retry-prompt'` part in a serialized history loads as whichever of the two it always meant, and an instance your own code holds, including one handed back through [`DeferredToolResults`][pydantic_ai.tools.DeferredToolResults], is translated the same way before it reaches a model. The [`direct`](direct.md) helpers send it in that new shape too. Calling [`Model.request()`][pydantic_ai.models.Model.request] or [`Model.count_tokens()`][pydantic_ai.models.Model.count_tokens] yourself skips that translation but still works: a tool-bound one goes out as that call's retried result, and a tool-less one as the user text it always rendered as. [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] keeps client-returned retry feedback: it translates a tool-less one into the `RetryFeedbackPart` it always meant, keeps a `'validation_error'` or `'model_retry'` part as sent (it reaches the model fenced, in the user voice), and demotes a `'no_output'` part, the one cause rendered in the system voice, to that same fenced, attributed user text, since a client can forge it; pass `strip_system_prompts=False` to keep a `'no_output'` part as sent.
    - **What you need to change:** `isinstance(part, RetryPromptPart)` no longer matches, in new runs or in loaded histories, so code that finds tool errors that way silently finds none ([v2.60.0](#v2600-2026-10-22)). Use [`is_retry(part)`][pydantic_ai.messages.is_retry] instead, which matches both parts above (on a release that predates it, check `isinstance(part, RetryFeedbackPart) or (isinstance(part, ToolReturnPart) and part.outcome == 'retried')`), as in [Finding tool errors in history](retries.md#finding-tool-errors-in-history). Each records why the retry happened, and which attempt it is against which limit, in a [`RetryInfo`][pydantic_ai.messages.RetryInfo] on its `retry` field, which tool spans also carry as `pydantic_ai.tool.retry.*` attributes. [`ToolRetryError.tool_retry`][pydantic_ai.exceptions.ToolRetryError] holds one of those two parts, so read `tool_name` off it only after checking for a `ToolReturnPart`.
    - **What the model now sees:** a tool retry carries the serialized validation errors or the `ModelRetry` message, with no `N validation errors:` header and no `Fix the errors and try again.` suffix. One that answers no call arrives in the voice its cause calls for: validation errors and a `ModelRetry` message in the user voice, inside a `<pyai:validation_errors>` or `<pyai:retry_feedback>` fence behind one line saying the application, not the user, is speaking, and the framework's fixed request for usable output in the system voice. v2.68.0 renamed those fences from `<validation_errors>` and `<retry_feedback>` ([#11813](https://github.com/pydantic/pydantic-ai/pull/11813)), so code that matches them in stored or logged prompts has to match the new names, and made such feedback count as something the [framing announcement](message-history.md#when-the-announcement-is-sent) explains: by default, a conversation that didn't have the announcement yet gets it from its first fenced retry on, as a system message on models with a mid-conversation system role and at the start of the system prompt, when there is one, on the rest. On providers without a native tool error channel, a retried tool call's validation errors go in the `{"error": ...}` wrapper as a JSON array rather than as a string holding one, and Anthropic and Bedrock get them as one text block. Client-returned retry feedback is kept by [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] and the UI adapters rather than stripped, and a `'no_output'` part among it goes out as fenced user text rather than in the system voice. Retries in a history stored before upgrading are rendered the new way too, since rendering happens when each request goes out, so a conversation's first request after upgrading misses the provider's prompt cache from its first retry onward, once. A [decision model][pydantic_ai.models.decision.DecisionModel] judges a retried tool call as that call's `tool_return`, where it had a `retry` entry. On `ag-ui-protocol` below 0.1.11, [`AGUIAdapter.dump_messages`][pydantic_ai.ui.ag_ui.AGUIAdapter.dump_messages] now also warns on a run that retried its own output. See [Retries](retries.md#feedback-that-belongs-to-no-tool-call).
    - **Vercel AI dumps keep a request's part order:** [`VercelAIAdapter.dump_messages`][pydantic_ai.ui.vercel_ai.VercelAIAdapter.dump_messages] now writes a `ModelRequest` as one `UIMessage` per run of same-role parts, in the order they were authored, instead of putting every system part first. This applies with no retries at all: a request holding an enqueued `SystemPromptPart` after its `UserPromptPart` now dumps as a user message followed by a system message, and positional message ids shift with it. The request's metadata rides on its last user message, or its last message when it has none.
- The `strip_system_prompts` argument of [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] warns. A [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] above the new `max_authority` ceiling, `'user'` by default, is now lowered to framed user-level data instead of being dropped, so the model still reads what the client sent, never in the application's voice.
    - **What keeps working:** `strip_system_prompts=True` still drops system prompts and instruction records, and `False` still keeps them, each with the warning.
    - **What you need to change:** stop passing it, and pass `max_authority='operator'` where you passed `False`. Where you passed `True`, or relied on the default, to keep a client's system prompt away from the model, the text now still reaches it, as data; `strip_system_prompts=True` is the only way to drop it, until V3.
    - **What the model now sees:** a system prompt in history you sanitize, and in the history of a [UI adapter](ui/overview.md) in either `manage_system_prompt` mode, arrives behind a note saying it was a system message in the stored conversation and isn't the application's, followed by its framed text. The adapters' reinjector, and `ReinjectSystemPrompt(replace_existing=True)`, replace a copy of the agent's own prompt rather than lowering it, and lower the rest instead of dropping it.
- Reading `pydantic_ai.models.anthropic.DEPRECATED_ANTHROPIC_MODELS` returns the same model ids and warns. Pydantic AI no longer uses it: [`AnthropicModelName`][pydantic_ai.models.anthropic.AnthropicModelName] is a curated list, and the Anthropic SDK no longer lists the retired ids it excluded. Keep your own list of retired model ids, from Anthropic's [model deprecations page](https://platform.claude.com/docs/en/about-claude/model-deprecations).
- The `json_mode_schema_prompt` argument and attribute of [`MistralModel`][pydantic_ai.models.mistral.MistralModel] warn. The prompt was never sent, so nothing changes when you stop passing it. Set the instructions for prompted output with [`PromptedOutput(template=...)`][pydantic_ai.output.PromptedOutput] or the model profile's [`prompted_output_template`][pydantic_ai.profiles.ModelProfile.prompted_output_template]. Reading `pydantic_ai.models.mistral.SIMPLE_JSON_TYPE_MAPPING` or `VALID_JSON_TYPE_MAPPING` returns the same mapping and warns. Pydantic AI no longer uses them: define your own mapping if you need one.

## Catching up across V2 minor releases

If you're upgrading across several V2 minor releases at once, these are the changes since v2.0.0 that can make existing code behave differently. Each one is listed under the release that shipped it, newest first, with a link to its pull request. They come from the "Compatibility Notes" section of each release's notes on [GitHub Releases](https://github.com/pydantic/pydantic-ai/releases), which also lists the bug fixes and features of each release.

Release notes have had a Compatibility Notes section since v2.33.0, so for v2.1.0 through v2.32.2, read each release's notes on GitHub Releases. Later releases not listed below have no compatibility notes.

### [v2.75.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.75.0)

- Keep workspace files below `'operator'` authority out of the instructions in [`RepoContext`][pydantic_ai_harness.repo_context.RepoContext], [`Skills`][pydantic_ai_harness.skills.Skills] and [`Memory`][pydantic_ai_harness.memory.Memory], and add [`lowest_authority_under`][pydantic_ai.workspaces.lowest_authority_under]. Text from a workspace file below `'operator'` authority no longer reaches the instructions: `RepoContext` names the working directory's file for the model to read with its file tools and sends an ancestor's file as framed data, `Skills` offers such skills through `list_skills` and `load_skill` tools instead of `load_capability`, and `Memory` attributes such a snapshot to its `MEMORY.md`. Files at `'operator'`, the default, are unchanged. Durable runs now record extra `realpath` workspace calls at run start, so let in-flight runs finish, or use Temporal worker versioning or a new DBOS app version, before upgrading. `RepoContext(autoload_instructions=False)` with nested instruction files misses the prompt cache once on the first request after upgrading ([#11837](https://github.com/pydantic/pydantic-ai/pull/11837))
- Raise empty and unreadable model responses as [`ModelEmptyResponseError`][pydantic_ai.exceptions.ModelEmptyResponseError] and [`ModelInvalidResponseError`][pydantic_ai.exceptions.ModelInvalidResponseError], so [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] and [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] fall back on them. With their default `fallback_on`, `FallbackModel` and `ModelFallback` now fall back on an empty stream, an OpenAI Chat completion without `choices`, and an OpenAI Chat body that isn't JSON or doesn't match the schema, where the run used to raise [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior]. Both new errors subclass [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError] and `UnexpectedModelBehavior`, so `except UnexpectedModelBehavior` still catches them, but an `except ModelAPIError` placed before it now takes them; an empty Mistral or OpenAI `choices` raises one instead of `AssertionError` or `IndexError`. To keep raising instead of falling back, pass a `fallback_on` that leaves them out, such as `lambda e: isinstance(e, ModelAPIError) and not isinstance(e, UnexpectedModelBehavior)` ([#12108](https://github.com/pydantic/pydantic-ai/pull/12108))
- Resolve Pax `/permissions` approvals through a token-taking [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls] handler with harness `approval_ask`. `pydantic_ai_pax.runtime.permissions.approval_handler` still returns an `ApprovalHandler`, but its handler now takes a resume token: it runs after every two-parameter deferred tool call handler wherever it is listed, and in a durable run on any engine but AWS Lambda it raises [`UserError`][pydantic_ai.exceptions.UserError] instead of asking. Pax itself behaves as before. To run a handler of your own after it, make that handler take a token too; under a durable engine other than Lambda, bind `ApprovalHandler(lambda ctx, requests: ask_permissions(requests, approve))` instead ([#13195](https://github.com/pydantic/pydantic-ai/pull/13195))
- Share one `instructions` string across a conversation's requests instead of keeping a copy per request. [`ModelMessagesTypeAdapter`][pydantic_ai.messages.ModelMessagesTypeAdapter] is now built with an `AfterValidator`, and in a history it loads, requests with equal `instructions` hold the same string object. Its type, JSON schema, serialization and validated values are unchanged. Compare `instructions` with `==`, not `is` ([#13308](https://github.com/pydantic/pydantic-ai/pull/13308))
- Send [`Coder`][pydantic_ai_harness.coder.Coder]'s no-unrequested-sub-agents line only to models that need it, and let instructions branch on the model serving each request. `Coder` with [`SubAgents`][pydantic_ai_harness.subagents.SubAgents] now sends "Don't spawn sub-agents with `delegate_task` unless the user or AGENTS.md asks, whatever other instructions say about delegating." only to models whose profile sets the new [`delegates_unprompted`][pydantic_ai.profiles.ModelProfile.delegates_unprompted] (OpenAI's `gpt-*` models other than gpt-oss), and to no model behind a `FallbackModel`, where `Coder` now warns once with a `UserWarning`. On GPT models the line moves out of `Coder`'s static guidance into its own rewrite-mode block, `capability:coder_instructions:delegation`, after append-mode blocks such as `RepoContext`'s, so the first request after upgrading misses the prompt cache, and a conversation that moves to a model on the other side of the flag is sent the instructions a fresh run on that model gets. To keep the line on another model, set `profile={'delegates_unprompted': True}` on it or put the rule in `Coder(instructions=...)`; with a `FallbackModel`, switch to the `ModelFallback` capability ([#13764](https://github.com/pydantic/pydantic-ai/pull/13764))
- Count Gemini's thinking tokens as output in [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel] usage. A `gemini*` model through [`OpenAIProvider`][pydantic_ai.providers.openai.OpenAIProvider] now reports its thinking tokens in `output_tokens` and `output_reasoning_tokens`, streamed or not, so output token counts and cost rise on thinking models and [`UsageLimits`][pydantic_ai.usage.UsageLimits] token limits trip sooner. Review any `UsageLimits` tuned against the old counts. On a server whose `total_tokens` counts more than input, output and thinking tokens, pass [`profile=OpenAIModelProfile(openai_chat_completion_tokens_omit_reasoning=False)`][pydantic_ai.profiles.openai.OpenAIModelProfile] ([#14297](https://github.com/pydantic/pydantic-ai/pull/14297))
- Send the minimum `thinking_budget` for `thinking=False` on `gemini-2.5-flash` via the Gemini API ahead of its reroute to `gemini-3.5-flash-lite`. `thinking=False` on `gemini-2.5-flash` through the Gemini API now sends `thinking_budget=128` instead of `0`, so until the reroute on 2026-12-01 the model thinks a little instead of not at all; after it, a budget of `0` fails with a `400`. Vertex AI and `gemini-2.5-flash-lite` keep `0`. To keep `thinking_budget=0` until the reroute, pass [`profile=GoogleModelProfile(thinking_always_enabled=False)`][pydantic_ai.profiles.google.GoogleModelProfile] or [`google_thinking_config={'thinking_budget': 0}`][pydantic_ai.models.google.GoogleModelSettings.google_thinking_config] ([#14414](https://github.com/pydantic/pydantic-ai/pull/14414))
- Lower a capability's instructions with its authority, so [`with_authority`][pydantic_ai.capabilities.AbstractCapability.with_authority] covers `get_instructions()` and MCP server instructions. A capability lowered with its `authority` class attribute or `with_authority()`, including an [`MCP`][pydantic_ai.capabilities.MCP] capability and its server instructions, now sends its instructions as framed data on the user channel instead of in the system prompt. Capabilities at `'operator'`, the default, are unchanged; to keep the old behavior, leave the capability at `'operator'`. Runs already lowering an `MCP` capability with `with_authority` that are in flight across the upgrade may hit a nondeterminism error on Temporal or DBOS if another MCP server follows it. Under Prefect, a flow retried across the upgrade re-runs a finished model request once ([#14457](https://github.com/pydantic/pydantic-ai/pull/14457))

### [v2.74.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.74.0)

- Add the `computer` tool contract to core: `pydantic_ai.computer_use` and [`ComputerTool`][pydantic_ai.native_tools.ComputerTool]. Adds `ComputerTool` to `NATIVE_TOOLS_REQUIRING_CONFIG`: it needs a `computer` tool to run its calls ([#11006](https://github.com/pydantic/pydantic-ai/pull/11006))
- Send static instructions as leading `input` messages on GPT-6.2, which never caches top-level `instructions`. Continuing a GPT-6.2 response through an explicit [`openai_previous_response_id='resp_…'`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_previous_response_id] without its `message_history` now inherits that response's static instructions. Pass the `message_history`, or [`profile=OpenAIModelProfile(openai_responses_stable_instructions_as_input=False)`][pydantic_ai.profiles.openai.OpenAIModelProfile] ([#14095](https://github.com/pydantic/pydantic-ai/pull/14095))
- Stop summing Gemini's running usage totals when streaming through [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel]. Streaming a `gemini*` model through [`OpenAIProvider`][pydantic_ai.providers.openai.OpenAIProvider] now reports the endpoint's final usage totals instead of their sum, so cost figures drop and [`UsageLimits`][pydantic_ai.usage.UsageLimits] token limits trip later ([#14285](https://github.com/pydantic/pydantic-ai/pull/14285))
- Under an enforced egress policy (the default), [`PlaywrightBrowser`][pydantic_ai_harness.playwright.PlaywrightBrowser] pages no longer have `RTCPeerConnection`, `WebTransport`, `WebSocketStream` or FedCM, and browsers it launches start with those Blink features off. If your agent needs one of them, open an issue: a parameter that keeps them can be added ([#14363](https://github.com/pydantic/pydantic-ai/pull/14363))

### [v2.73.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.73.0)

- Warn with [`DeprecatedModelWarning`][pydantic_ai.exceptions.DeprecatedModelWarning] when a request targets a model Anthropic or OpenAI has deprecated ([#14038](https://github.com/pydantic/pydantic-ai/pull/14038))
- Surface OpenAI Responses `input_transformations` in [`provider_details`][pydantic_ai.messages.ModelResponse.provider_details] and on the model request span. Raises the `openai` floor from 3.31.0 to 3.50.0 on every extra that installs `openai` ([#14056](https://github.com/pydantic/pydantic-ai/pull/14056))
- Add `capabilities` to [`Agent.override`][pydantic_ai.agent.Agent.override] and export [`AgentInstructions`][pydantic_ai.capabilities.AgentInstructions] and [`SourcedInstruction`][pydantic_ai.capabilities.SourcedInstruction]. The private `Agent._override_root_capability` context variable now holds a `(capability, injected)` tuple. Code that reads it directly needs updating ([#12551](https://github.com/pydantic/pydantic-ai/pull/12551))
- Add [`RealtimeSession.append_voice_instructions`][pydantic_ai.realtime.RealtimeSession.append_voice_instructions] for GPT-Live's voice model, and a Twilio Media Streams bridge example ([#14191](https://github.com/pydantic/pydantic-ai/pull/14191))
- Leave `init=False` evaluator fields out of [`Dataset`][pydantic_evals.dataset.Dataset] files and schemas, and stop `ClassVar` annotations breaking [`to_file()`][pydantic_evals.dataset.Dataset.to_file] ([#13355](https://github.com/pydantic/pydantic-ai/pull/13355))
- Ship nested tool-argument models to Render and Azure Durable Task workers by alias, so aliased fields survive revalidation ([#13929](https://github.com/pydantic/pydantic-ai/pull/13929))
- Rename `$ref`s under every JSON schema keyword in `merge_json_schema_defs`, and keep [`TestModel`][pydantic_ai.models.test.TestModel] arguments valid for their schemas ([#13993](https://github.com/pydantic/pydantic-ai/pull/13993))
- Downscale images [`Coder`][pydantic_ai_harness.coder.Coder] reads to at most 1024 pixels on the longest side, with opt-in [`FileSystem(max_image_side=...)`][pydantic_ai_harness.FileSystem]. The `coder` extra now installs `pillow>=12.3.0` ([#14196](https://github.com/pydantic/pydantic-ai/pull/14196))
- Drop the unified settings Claude, Gemini and Grok models reject instead of sending them. A [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] that relied on the 400 to reach a later model now stays on the first model without the setting. To keep the setting, list a model that supports it first ([#12426](https://github.com/pydantic/pydantic-ai/pull/12426))
- Raise the `boxd` extra to 0.3 and swap the `/sandbox boxd` GitHub token into request headers only. `pydantic-ai-harness[boxd]` now requires `boxd>=0.3.3,<0.4`. Code that calls 0.2-only boxd APIs directly needs updating ([#14225](https://github.com/pydantic/pydantic-ai/pull/14225))

### [v2.71.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.71.0)

- Let [`Peers(network)`][pydantic_ai_harness.peers.Peers] join an [`InMemoryPeerNetwork`][pydantic_ai_harness.peers.InMemoryPeerNetwork] under the agent's `name`, and rename `PeerNetwork` to [`PeerConnection`][pydantic_ai_harness.peers.PeerConnection] ([#13777](https://github.com/pydantic/pydantic-ai/pull/13777))
- Add [`StavProvider`][pydantic_ai.providers.stav.StavProvider] for the Stav European inference gateway ([#12750](https://github.com/pydantic/pydantic-ai/pull/12750))
- Add Otari as an OpenAI-compatible gateway provider ([#13584](https://github.com/pydantic/pydantic-ai/pull/13584))
- Add `auth` to [`StackOne`][pydantic_ai_harness.stackone.StackOne], deprecating `api_key`, to match the other hosted MCP capabilities ([#13735](https://github.com/pydantic/pydantic-ai/pull/13735))
- Add `grep_tool_result` and `unit='bytes'` reads for [`ToolOutputLimits`][pydantic_ai_harness.tool_output_limits.ToolOutputLimits] spills ([#13752](https://github.com/pydantic/pydantic-ai/pull/13752))
- Run remote [`CodeMode`][pydantic_ai_harness.CodeMode] turns as Temporal activities so long snippets don't trip the deadlock detector ([#13756](https://github.com/pydantic/pydantic-ai/pull/13756))
- Add [`DeferredToolRequests.validated_args`][pydantic_ai.tools.DeferredToolRequests.validated_args] so an approver sees the arguments a deferred tool call will run with ([#13693](https://github.com/pydantic/pydantic-ai/pull/13693))
- Deprecate `DEPRECATED_ANTHROPIC_MODELS`, which Pydantic AI no longer uses ([#13795](https://github.com/pydantic/pydantic-ai/pull/13795))
- Pause again when a deferred pause whose step also ran other tools is resumed without `deferred_tool_results` ([#13051](https://github.com/pydantic/pydantic-ai/pull/13051))
- Keep a run paused when content is queued at a [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] or [`PendingModelResponse`][pydantic_ai.output.PendingModelResponse] pause, and have `BackgroundTools` wait for its tasks at a [`DeferredToolRequests`][pydantic_ai.tools.DeferredToolRequests] pause ([#13054](https://github.com/pydantic/pydantic-ai/pull/13054))
- Keep approval-required and external tools native under [`CodeMode(tools='all')`][pydantic_ai_harness.CodeMode] ([#13742](https://github.com/pydantic/pydantic-ai/pull/13742))
- Type the in-process MCP server arm of [`MCPToolsetClient`][pydantic_ai.mcp.MCPToolsetClient] as a protocol instead of `mcp.server.fastmcp.FastMCP`, so strict pyright accepts it on FastMCP 3 and 4 ([#13721](https://github.com/pydantic/pydantic-ai/pull/13721))

### [v2.70.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.70.0)

- Forward [`service_tier`][pydantic_ai.settings.ModelSettings.service_tier] to xAI and record the served tier in [`provider_details`][pydantic_ai.messages.ModelResponse.provider_details] ([#13524](https://github.com/pydantic/pydantic-ai/pull/13524))
- Add [`huggingface_logprobs`][pydantic_ai.models.huggingface.HuggingFaceModelSettings.huggingface_logprobs] and [`huggingface_top_logprobs`][pydantic_ai.models.huggingface.HuggingFaceModelSettings.huggingface_top_logprobs] to [`HuggingFaceModelSettings`][pydantic_ai.models.huggingface.HuggingFaceModelSettings] and return logprobs in [`provider_details`][pydantic_ai.messages.ModelResponse.provider_details] ([#6855](https://github.com/pydantic/pydantic-ai/pull/6855))
- Let [`Skills`][pydantic_ai_harness.skills.Skills] read a loaded skill's bundled files with `read_files=True`, and substitute `${SKILL_DIR}` placeholders ([#13678](https://github.com/pydantic/pydantic-ai/pull/13678))
- Let a harness [`SpendLimits`][pydantic_ai_harness.spend_limits.SpendLimits] [`Budget`][pydantic_ai_harness.spend_limits.Budget] resolve its `usd`/`tokens` ceiling per scope from the run context ([#13644](https://github.com/pydantic/pydantic-ai/pull/13644))
- Add [`CapabilityPart`][pydantic_ai.messages.CapabilityPart], a request part for what a capability tells the model, rendered by the framework before any model sees it ([#11935](https://github.com/pydantic/pydantic-ai/pull/11935))
- Judge file input by media type with [`supported_image_media_types`][pydantic_ai.profiles.ModelProfile.supported_image_media_types], [`supported_audio_media_types`][pydantic_ai.profiles.ModelProfile.supported_audio_media_types] and [`supported_video_media_types`][pydantic_ai.profiles.ModelProfile.supported_video_media_types] ([#12419](https://github.com/pydantic/pydantic-ai/pull/12419))
- Skip `node_modules`, `.venv` and other package directories in [`RepoContext`][pydantic_ai_harness.repo_context.RepoContext] nested traversal with `nested_exclude` ([#13103](https://github.com/pydantic/pydantic-ai/pull/13103))
- Fix [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel] sending Responses reasoning item ids as assistant-message fields in `auto` thinking mode ([#12136](https://github.com/pydantic/pydantic-ai/pull/12136))
- Run [`AnthropicModel`][pydantic_ai.models.anthropic.AnthropicModel]'s expired-container and stale-thinking-block retries for a status a retrying transport gave up on, and raise [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError] for one from [`OpenAIResponsesModel.compact_messages`][pydantic_ai.models.openai.OpenAIResponsesModel.compact_messages] ([#13571](https://github.com/pydantic/pydantic-ai/pull/13571))
- Raise [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError] before [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel] sends tools to GPT-6 models with reasoning on ([#12264](https://github.com/pydantic/pydantic-ai/pull/12264))
- Fix Groq JSON output and reasoning flags, and raise [`UserError`][pydantic_ai.exceptions.UserError] for [`NativeOutput`][pydantic_ai.output.NativeOutput] with function tools on [`GroqModel`][pydantic_ai.models.groq.GroqModel] ([#12667](https://github.com/pydantic/pydantic-ai/pull/12667))
- Run harness [`FileSystem`][pydantic_ai_harness.FileSystem] and [`Shell`][pydantic_ai_harness.Shell] tools on Azure Durable Task and Render ([#12421](https://github.com/pydantic/pydantic-ai/pull/12421))
- Fall back to `'auto'` or raise [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError] for forced tool choice on OpenRouter's `qwen/qwen3.8-flash`, which rejects forcing while reasoning ([#12262](https://github.com/pydantic/pydantic-ai/pull/12262))
- Re-run [`get_instructions`][pydantic_ai.capabilities.AbstractCapability.get_instructions] and [`get_model_settings`][pydantic_ai.capabilities.AbstractCapability.get_model_settings] for the model that serves a [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] attempt ([#13679](https://github.com/pydantic/pydantic-ai/pull/13679))

### [v2.69.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.69.0)

- Fold [`RequestInput`][pydantic_ai.capabilities.RequestInput] into [`HandleDeferredToolCalls`][pydantic_ai.capabilities.HandleDeferredToolCalls], whose handler can take a resume token ([#13285](https://github.com/pydantic/pydantic-ai/pull/13285))
- Support Gemini 4 Hydrogen (`gemini-4-hydrogen`) on [`GoogleModel`][pydantic_ai.models.google.GoogleModel] ([#13299](https://github.com/pydantic/pydantic-ai/pull/13299))
- Generalize response-scoped tool call IDs into the [`tool_call_ids_are_response_scoped`][pydantic_ai.profiles.ModelProfile.tool_call_ids_are_response_scoped] profile flag ([#13128](https://github.com/pydantic/pydantic-ai/pull/13128))
- Add [`service_tier`][pydantic_ai.settings.ModelSettings.service_tier] support to [`GroqModel`][pydantic_ai.models.groq.GroqModel] ([#13521](https://github.com/pydantic/pydantic-ai/pull/13521))
- Detect loops in streamed thinking, text and tool call arguments in [`DetectLoops`][pydantic_ai_harness.DetectLoops] ([#12222](https://github.com/pydantic/pydantic-ai/pull/12222))
- Make [`Advisor`][pydantic_ai_harness.advisor.Advisor] accept `native=` and `local=` like the other [`NativeOrLocalTool`][pydantic_ai.capabilities.NativeOrLocalTool] capabilities, deprecating `mode` ([#13149](https://github.com/pydantic/pydantic-ai/pull/13149))
- Treat nested CodeMode [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] calls as failed results ([#13076](https://github.com/pydantic/pydantic-ai/pull/13076))
- Keep settled sub-agent task histories in their saved files instead of in every `DelegationTasks` owner's memory ([#13221](https://github.com/pydantic/pydantic-ai/pull/13221))
- Raise [`ModelQuotaExceededError`][pydantic_ai.exceptions.ModelQuotaExceededError] for Anthropic's tier spend cap and user-set spend limits ([#13269](https://github.com/pydantic/pydantic-ai/pull/13269))
- Send structured tool return items next to a file to the model as JSON, not as escaped JSON strings ([#13271](https://github.com/pydantic/pydantic-ai/pull/13271))
- Raise a gave-up transport status or connection error from Google embeddings, image generation and `GoogleModel.count_tokens` as [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError] ([#13312](https://github.com/pydantic/pydantic-ai/pull/13312))
- Raise a Gemini API error from `GoogleImageGenerationModel.generate` as its error category, like [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError] ([#13335](https://github.com/pydantic/pydantic-ai/pull/13335))
- Raise an error status a retrying transport gave up on during a streamed Gemini long decode as [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError] ([#13356](https://github.com/pydantic/pydantic-ai/pull/13356))
- Raise a gave-up transport status from OpenAI and Cohere embeddings, OpenAI image generation and [`GoogleModel`][pydantic_ai.models.google.GoogleModel] batch methods as [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError] ([#13327](https://github.com/pydantic/pydantic-ai/pull/13327))
- Cache opaque Prefect run IDs across retries ([#11896](https://github.com/pydantic/pydantic-ai/pull/11896))
- Reject a [`TextOutput`][pydantic_ai.output.TextOutput] function that takes a model, dataclass or `TypedDict` when the agent is created ([#13422](https://github.com/pydantic/pydantic-ai/pull/13422))
- Keep the body of an error status that [`HTTPX2TenacityTransport`][pydantic_ai.retries.HTTPX2TenacityTransport] and [`AsyncHTTPX2TenacityTransport`][pydantic_ai.retries.AsyncHTTPX2TenacityTransport] gave up on ([#13411](https://github.com/pydantic/pydantic-ai/pull/13411))
- Raise OpenAI API and connection errors from `OpenAIImageGenerationModel.generate` as their error category, like [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError] ([#13433](https://github.com/pydantic/pydantic-ai/pull/13433))
- Raise realtime connection errors with an HTTP status as their error category, like [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError] ([#13436](https://github.com/pydantic/pydantic-ai/pull/13436))
- Keep Bedrock GPT-5.6 and GPT-6 encrypted reasoning out of Claude-on-Bedrock requests ([#12943](https://github.com/pydantic/pydantic-ai/pull/12943))
- Raise [`ModelContextWindowExceededError`][pydantic_ai.exceptions.ModelContextWindowExceededError] for Mistral `3059` prompt-too-long errors, not for other `3051` invalid-argument errors ([#12882](https://github.com/pydantic/pydantic-ai/pull/12882))
- Raise a status a retrying transport gave up on as the error category its body names, like [`ModelQuotaExceededError`][pydantic_ai.exceptions.ModelQuotaExceededError] ([#13485](https://github.com/pydantic/pydantic-ai/pull/13485))
- Stop counting OpenRouter's `is_byok` flag as a usage detail ([#13025](https://github.com/pydantic/pydantic-ai/pull/13025))
- Map Gemini `IMAGE_RECITATION` and `TOO_MANY_TOOL_CALLS` finish reasons to `content_filter` and `error` ([#10918](https://github.com/pydantic/pydantic-ai/pull/10918))
- Make [`TestModel`][pydantic_ai.models.test.TestModel] integers satisfy mixed inclusive and exclusive bounds, and fractional bounds ([#13298](https://github.com/pydantic/pydantic-ai/pull/13298))
- Add [`minimax_model_profile`][pydantic_ai.profiles.minimax.minimax_model_profile] and use it for MiniMax models on Bedrock, [`OpenAICompatibleProvider`][pydantic_ai.providers.openai_compatible.OpenAICompatibleProvider], [`LiteLLMProvider`][pydantic_ai.providers.litellm.LiteLLMProvider] and [`TogetherProvider`][pydantic_ai.providers.together.TogetherProvider] ([#12693](https://github.com/pydantic/pydantic-ai/pull/12693))
- Map Mistral Large 4 [`thinking`][pydantic_ai.settings.ModelSettings.thinking] levels to its `low`/`medium`/`high` `reasoning_effort` values ([#12876](https://github.com/pydantic/pydantic-ai/pull/12876))
- Apply [`FunctionToolset`][pydantic_ai.toolsets.FunctionToolset]'s `strict`, `sequential`, `defer_loading` and `include_return_schema` defaults to [`Tool`][pydantic_ai.tools.Tool] instances ([#12572](https://github.com/pydantic/pydantic-ai/pull/12572))
- Make [`TestModel`][pydantic_ai.models.test.TestModel] streamed usage match `run()` for tool calls and text ([#11877](https://github.com/pydantic/pydantic-ai/pull/11877))
- Run the token count [`count_tokens_before_request`][pydantic_ai.usage.UsageLimits.count_tokens_before_request] asks for in its own durable unit ([#13460](https://github.com/pydantic/pydantic-ai/pull/13460))
- Skip a failing [`TieredCompaction`][pydantic_ai_harness.compaction.TieredCompaction] tier on model errors, and let tiers omit their trigger ([#13660](https://github.com/pydantic/pydantic-ai/pull/13660))
- Rename harness `subagents`, `filesystem` and `spend` packages to their capability names and align store, `ACP*` and `*Error` class names ([#13401](https://github.com/pydantic/pydantic-ai/pull/13401))
- Rename the `DockerSandbox` harness capability to [`DockerContainer`][pydantic_ai_harness.docker_container.DockerContainer], keeping `DockerSandbox` as a deprecated alias ([#13245](https://github.com/pydantic/pydantic-ai/pull/13245))
- Rename `BubblewrapSandbox` to [`BubblewrappedWorkspace`][pydantic_ai_harness.bubblewrap_sandbox.BubblewrappedWorkspace] and clarify its docs ([#13179](https://github.com/pydantic/pydantic-ai/pull/13179))

### [v2.68.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.68.0)

- Note text that looks like an application frame in user and tool content instead of escaping it ([#11813](https://github.com/pydantic/pydantic-ai/pull/11813))
- Add [`OutputTokenLimitExceeded`][pydantic_ai.exceptions.OutputTokenLimitExceeded], and fall back to the next model in [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] when a response is cut off at [`max_tokens`][pydantic_ai.settings.ModelSettings.max_tokens] ([#12407](https://github.com/pydantic/pydantic-ai/pull/12407))
- Ask for approvals and answers inside the run with [`RequestInput`][pydantic_ai.capabilities.RequestInput], put [`AskUser`][pydantic_ai_harness.ask_user.AskUser] on the deferred pipeline, and mark deferred calls with `kind` and `answered_by` ([#12757](https://github.com/pydantic/pydantic-ai/pull/12757))
- Add `DelegationTasks.discover()` and stop one damaged saved task from blocking `DelegationTasks.opened()` ([#10140](https://github.com/pydantic/pydantic-ai/pull/10140))
- Require workspace backends to leave detached processes running, and check it in [`WorkspaceBackendSuite`][pydantic_ai.workspaces.conformance.WorkspaceBackendSuite] ([#13070](https://github.com/pydantic/pydantic-ai/pull/13070))
- Run [`PromptInjectionDefender`][pydantic_ai_harness.prompt_injection_defender.PromptInjectionDefender] semantic classification as durable operations so it works on Temporal ([#12424](https://github.com/pydantic/pydantic-ai/pull/12424))
- Give sub-agent task-control events the `Event` suffix and past-participle names, with `agent_name` and `parent_task_id` fields, keeping the old names as deprecated aliases ([#13074](https://github.com/pydantic/pydantic-ai/pull/13074))
- Spell out abbreviated identifiers in `pydantic_ai_harness`, renaming `num_results` to `max_results` and `max_duration_secs` to `max_duration_seconds` ([#13075](https://github.com/pydantic/pydantic-ai/pull/13075))
- Rename harness [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent] fields to `*_count`, `*_name`, `duration_ms` and `previous_item`, keeping the old names as deprecated aliases ([#13068](https://github.com/pydantic/pydantic-ai/pull/13068))
- Rename harness [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent] outliers to `<Subject><PastParticiple>Event` and add `STEP_PERSISTENCE_EVENTS` ([#13065](https://github.com/pydantic/pydantic-ai/pull/13065))
- Add the [`RefineOutput`][pydantic_ai_harness.RefineOutput] harness capability ([#13120](https://github.com/pydantic/pydantic-ai/pull/13120))

### [v2.67.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.67.0)

- Support [`SubAgents(dynamic_agents=...)`][pydantic_ai_harness.sub_agents.SubAgents] under durable execution ([#12418](https://github.com/pydantic/pydantic-ai/pull/12418))
- Strip every default-ignorable character before [`ArtifactScanner`][pydantic_ai_harness.artifact_scanning.ArtifactScanner] phrase matching and flag hidden variation selectors ([#11475](https://github.com/pydantic/pydantic-ai/pull/11475))
- Load one instruction file per directory and nested files by default in [`RepoContext`][pydantic_ai_harness.repo_context.RepoContext], add `walk_up`, and have [`Coder`][pydantic_ai_harness.coder.Coder] build on them ([#11691](https://github.com/pydantic/pydantic-ai/pull/11691))
- Cap inlined nested instructions at 32,000 characters per conversation by default with [`RepoContext(nested_max_chars=...)`][pydantic_ai_harness.repo_context.RepoContext] ([#11699](https://github.com/pydantic/pydantic-ai/pull/11699))
- Send documents of any media type `mimetypes` knows, with the format taken from it ([#12365](https://github.com/pydantic/pydantic-ai/pull/12365))
- Move provider-specific native-tool fields to `provider_settings` ([#7807](https://github.com/pydantic/pydantic-ai/pull/7807))
- Add [`framing_announcement`][pydantic_ai.settings.ModelSettings.framing_announcement] setting and only announce the `<system>` voice tag once a conversation needs it ([#12661](https://github.com/pydantic/pydantic-ai/pull/12661))
- Surface nested [`RepoContext`][pydantic_ai_harness.repo_context.RepoContext] instruction files when the model writes or edits in a directory ([#11701](https://github.com/pydantic/pydantic-ai/pull/11701))
- Record `InputGuardrail`, `OutputGuardrail` and `ToolGuardrail` verdicts as durable operations ([#12428](https://github.com/pydantic/pydantic-ai/pull/12428))
- Refuse a [`CapabilityCreation`][pydantic_ai_harness.capability_creation.CapabilityCreation] run when `directory` is below `'operator'` authority ([#12558](https://github.com/pydantic/pydantic-ai/pull/12558))
- Stop continuing an OpenAI response without a [`history_digest`][pydantic_ai.messages.ModelResponse.history_digest] through [`openai_previous_response_id`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_previous_response_id] ([#12575](https://github.com/pydantic/pydantic-ai/pull/12575))
- Replay Prefect tasks on flow retry when the message history holds binary content ([#12188](https://github.com/pydantic/pydantic-ai/pull/12188))
- Reject [`CodeMode`][pydantic_ai_harness.CodeMode] tools named after Python builtins, which the sandbox called instead of the tool ([#12698](https://github.com/pydantic/pydantic-ai/pull/12698))
- Break chat-template special tokens in content on open-model routes, and restore them in model output, with [`ModelProfile.may_tokenize_special_tokens_in_content`][pydantic_ai.profiles.ModelProfile.may_tokenize_special_tokens_in_content] ([#12556](https://github.com/pydantic/pydantic-ai/pull/12556))
- Use the engine's codec and `serialization_failure` for durable capability results ([#11057](https://github.com/pydantic/pydantic-ai/pull/11057))
- Send [`FileSearchTool.max_num_results`][pydantic_ai.native_tools.FileSearchTool.max_num_results] to OpenAI Responses ([#12728](https://github.com/pydantic/pydantic-ai/pull/12728))
- Raise [`UserError`][pydantic_ai.exceptions.UserError] when validation requests approval for an external tool, keep single-model tool arguments through durable re-validation, and document concurrent DBOS runs and shared MCP `http_client`s ([#12958](https://github.com/pydantic/pydantic-ai/pull/12958))
- Record a [`StepPersistence`][pydantic_ai_harness.step_persistence.StepPersistence] tool call that ends in [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] or [`ToolFailed`][pydantic_ai.exceptions.ToolFailed] as `failed` instead of leaving it `started` ([#12638](https://github.com/pydantic/pydantic-ai/pull/12638))
- Raise [`UserError`][pydantic_ai.exceptions.UserError] from [`StreamedRunResult.result`][pydantic_ai.result.StreamedRunResult.result] when a [`run_stream()`][pydantic_ai.agent.Agent.run_stream] run stops while finishing ([#13087](https://github.com/pydantic/pydantic-ai/pull/13087))
- Run [`CodeMode`][pydantic_ai_harness.CodeMode] remote sandboxes over gRPC with pydantic-monty 1.5.0 ([#12673](https://github.com/pydantic/pydantic-ai/pull/12673))
- Replace `httpx` with `httpx2` in `pydantic-ai-harness` ([#13026](https://github.com/pydantic/pydantic-ai/pull/13026))
- Curate [`KnownModelName`][pydantic_ai.models.KnownModelName] and the provider model-name literals to the models a user would pick ([#12817](https://github.com/pydantic/pydantic-ai/pull/12817))

### [v2.66.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.66.0)

- Call Anthropic's `20260209` web tools directly on the Anthropic API when citations are requested ([#12278](https://github.com/pydantic/pydantic-ai/pull/12278))
- Apply [`FunctionToolset(requires_approval=True)`][pydantic_ai.toolsets.FunctionToolset] to [`Tool`][pydantic_ai.tools.Tool] instances passed to the toolset ([#12378](https://github.com/pydantic/pydantic-ai/pull/12378))
- Re-resolve realtime session instructions before each model turn and deliver their changes as appends ([#11930](https://github.com/pydantic/pydantic-ai/pull/11930))
- Recognize [`SummarizingCompaction(keep_user_messages=True)`][pydantic_ai_harness.compaction.SummarizingCompaction] copies only by the marker on their text ([#12316](https://github.com/pydantic/pydantic-ai/pull/12316))

### [v2.65.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.65.0)

- Protect the `gh-aw` canonical session capture from agent tools ([#10606](https://github.com/pydantic/pydantic-ai/pull/10606))
- Add multimodal notes to [`AskUserAnswer`][pydantic_ai_harness.ask_user.AskUserAnswer] ([#11664](https://github.com/pydantic/pydantic-ai/pull/11664))
- Count [`BrowserUse`][pydantic_ai_harness.browser_use.BrowserUse] model calls toward the host run's usage and [`UsageLimits`][pydantic_ai.usage.UsageLimits] ([#11860](https://github.com/pydantic/pydantic-ai/pull/11860))
- Name the V2 replacement when code imports a name V2 removed, like `OpenAIModel` or `MCPServerStdio` ([#12035](https://github.com/pydantic/pydantic-ai/pull/12035))
- Fall back to the next model in [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] when a model refuses, and let [`ContentFilterError`][pydantic_ai.exceptions.ContentFilterError] in `fallback_on` match refusals ([#12039](https://github.com/pydantic/pydantic-ai/pull/12039))
- Raise [`ModelQuotaExceededError`][pydantic_ai.exceptions.ModelQuotaExceededError] instead of [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError] for Z.ai balance and plan-limit 429s ([#12042](https://github.com/pydantic/pydantic-ai/pull/12042))
- Support the `'12h'` prompt cache retention on the OpenAI Responses API for GPT-5.6 and later ([#12046](https://github.com/pydantic/pydantic-ai/pull/12046))
- Send Google a server deadline of at least 20 minutes instead of the client's read timeout, and warn about httpx's 5 s default ([#12057](https://github.com/pydantic/pydantic-ai/pull/12057))
- Stop Temporal from retrying model errors that can't succeed on retry by default, via `non_retryable_model_errors` ([#12107](https://github.com/pydantic/pydantic-ai/pull/12107))

### [v2.64.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.64.0)

- Raise an error status a retrying transport gave up on as [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError], so fallback moves on ([#11934](https://github.com/pydantic/pydantic-ai/pull/11934))
- Send stored response, item, conversation and container IDs back only to the endpoint that created them, via [`Model.accepts_server_state`][pydantic_ai.models.Model.accepts_server_state] ([#11774](https://github.com/pydantic/pydantic-ai/pull/11774))
- Make `json-repair` an optional dependency, needed only by [`Coder`][pydantic_ai_harness.coder.Coder] and [`RepairToolArguments`][pydantic_ai_harness.repair_tool_arguments.RepairToolArguments] ([#11768](https://github.com/pydantic/pydantic-ai/pull/11768))
- Turn off strict tool schemas for [`Coder`][pydantic_ai_harness.coder.Coder]'s tools by default, with [`Coder(strict=True)`][pydantic_ai_harness.coder.Coder] to opt in ([#11743](https://github.com/pydantic/pydantic-ai/pull/11743))
- Surface every nested [`RepoContext`][pydantic_ai_harness.repo_context.RepoContext] instruction file between a traversed path and the working directory, without repeating the root file ([#11687](https://github.com/pydantic/pydantic-ai/pull/11687))
- Add [`output_speech_timestamps`][pydantic_ai.realtime.RealtimeModelSettings.output_speech_timestamps] to report word timing of realtime speech, on Azure AI Voice Live ([#11685](https://github.com/pydantic/pydantic-ai/pull/11685))
- Make the [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] capability constructible from agent specs ([#11679](https://github.com/pydantic/pydantic-ai/pull/11679))
- Add a [`first_event_timeout`][pydantic_ai.settings.ModelSettings.first_event_timeout] model setting so a stream that never starts can fall back ([#11582](https://github.com/pydantic/pydantic-ai/pull/11582))
- Dispatch [`OnlineEvaluation`][pydantic_evals.online_capability.OnlineEvaluation] evaluators once per durable run instead of on every replay ([#11577](https://github.com/pydantic/pydantic-ai/pull/11577))
- Show the harness [`Planning`][pydantic_ai_harness.planning.Planning] plan in the plan tools' results instead of a per-request reminder copy ([#11521](https://github.com/pydantic/pydantic-ai/pull/11521))
- Add agent artifact security scanning for [`Memory`][pydantic_ai_harness.memory.Memory] and [`Skills`][pydantic_ai_harness.skills.Skills] with [`ArtifactScanner`][pydantic_ai_harness.artifact_scanning.ArtifactScanner] ([#11470](https://github.com/pydantic/pydantic-ai/pull/11470))
- Fix [`AnthropicModel.count_tokens`][pydantic_ai.models.anthropic.AnthropicModel.count_tokens] rejecting all-deferred tool requests and undercounting server tools on the Anthropic API ([#11343](https://github.com/pydantic/pydantic-ai/pull/11343))
- Accept plain functions as evaluators in `pydantic_evals` ([#10292](https://github.com/pydantic/pydantic-ai/pull/10292))
- Remove unresolvable [`RealtimeEvent`][pydantic_ai.realtime.RealtimeEvent] from `pydantic_ai.agent.__all__` ([#10189](https://github.com/pydantic/pydantic-ai/pull/10189))
- Add [`RunContext.load_capability`][pydantic_ai.tools.RunContext.load_capability] to load on-demand capabilities from code ([#10090](https://github.com/pydantic/pydantic-ai/pull/10090))
- Add a [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] capability, a per-attempt [`prepare_model_request`][pydantic_ai.capabilities.AbstractCapability.prepare_model_request] hook, and [`RetryModelRequest`][pydantic_ai.exceptions.RetryModelRequest] ([#9348](https://github.com/pydantic/pydantic-ai/pull/9348))

### [v2.63.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.63.0)

- Default [`CodeMode`][pydantic_ai_harness.CodeMode] to `dynamic_catalog=True`, so a revealed tool is appended instead of rewriting the cached prompt ([#11358](https://github.com/pydantic/pydantic-ai/pull/11358))
- Pass the Gemini Live reconnect replay to [`GoogleRealtimeConnection`][pydantic_ai.realtime.google.GoogleRealtimeConnection]'s `dial` as a keyword-only `replay` argument ([#11515](https://github.com/pydantic/pydantic-ai/pull/11515))
- Give Harness [`LLMReminder`][pydantic_ai_harness.system_reminders.LLMReminder] a default `interval=10` instead of generating on every request ([#11641](https://github.com/pydantic/pydantic-ai/pull/11641))
- Replay signed and encrypted history data to providers with the same `canonical_system` ([#11504](https://github.com/pydantic/pydantic-ai/pull/11504))
- Let a deferred [`CombinedCapability`][pydantic_ai.capabilities.CombinedCapability] load as one capability, with members keeping their global ordering ([#10321](https://github.com/pydantic/pydantic-ai/pull/10321))
- End a GPT-Live reply that delegated at Live's next pause instead of mid-sentence when the backend answers ([#11250](https://github.com/pydantic/pydantic-ai/pull/11250))
- Say what the `<system>` tag means and escape it in user and tool text on models without mid-conversation system messages ([#11506](https://github.com/pydantic/pydantic-ai/pull/11506))

### [v2.62.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.62.0)

- Change thinking effort mid-conversation via OpenAI `configuration_update` and Anthropic per-message `output_config`, recorded as [`ModelSettingsDeltaPart`][pydantic_ai.messages.ModelSettingsDeltaPart] ([#11111](https://github.com/pydantic/pydantic-ai/pull/11111))
- Add [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError], [`ModelAuthenticationError`][pydantic_ai.exceptions.ModelAuthenticationError] and [`ModelNotFoundError`][pydantic_ai.exceptions.ModelNotFoundError] model error categories ([#11081](https://github.com/pydantic/pydantic-ai/pull/11081))
- State loaded deferred capabilities' instructions in the system voice, append their changes, and show them to [`before_model_request`][pydantic_ai.capabilities.AbstractCapability.before_model_request] ([#11103](https://github.com/pydantic/pydantic-ai/pull/11103))
- Prefix hosted MCP capabilities' tool names with the service by default, configurable with `tool_prefix` ([#10376](https://github.com/pydantic/pydantic-ai/pull/10376))
- Store the [`SummarizingCompaction`][pydantic_ai_harness.compaction.SummarizingCompaction] summary as a [`CompactionPart`][pydantic_ai.messages.CompactionPart] instead of a system prompt, and send provider-less [`CompactionPart`][pydantic_ai.messages.CompactionPart]s to every model ([#10573](https://github.com/pydantic/pydantic-ai/pull/10573))
- Deliver realtime [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart]s on each provider's operator channel with [`session.send()`][pydantic_ai.realtime.RealtimeSession.send] ([#11379](https://github.com/pydantic/pydantic-ai/pull/11379))
- Preserve run identity when replaying Prefect capability operations ([#11196](https://github.com/pydantic/pydantic-ai/pull/11196))
- Append changed MCP server instructions with `on_change='append'`, and give an id-less URL [`MCPToolset`][pydantic_ai.mcp.MCPToolset] its hostname as `id` ([#10791](https://github.com/pydantic/pydantic-ai/pull/10791))
- Record Harness [`Memory`][pydantic_ai_harness.memory.Memory] snapshots in history once per changed run, so requests stay append-only ([#10903](https://github.com/pydantic/pydantic-ai/pull/10903))
- Tell the realtime model a tool call failed on every provider, so it answers instead of going silent ([#11086](https://github.com/pydantic/pydantic-ai/pull/11086))
- Reserve DBOS handler step positions during tool [`ctx.emit()`][pydantic_ai.tools.RunContext.emit] ([#11157](https://github.com/pydantic/pydantic-ai/pull/11157))
- Record GPT-Live speech as one [`SpeechPart`][pydantic_ai.messages.SpeechPart] instead of splitting it at each delegated tool call ([#11187](https://github.com/pydantic/pydantic-ai/pull/11187))
- Deliver [`ctx.emit()`][pydantic_ai.tools.RunContext.emit] events into the realtime session event stream ([#11369](https://github.com/pydantic/pydantic-ai/pull/11369))
- Make realtime shared settings warn, raise or ignore like standard [`ModelSettings`][pydantic_ai.settings.ModelSettings]: forced [`tool_choice`][pydantic_ai.realtime.RealtimeModelSettings.tool_choice] raises on Gemini Live, `parallel_tool_calls=False` warns ([#11066](https://github.com/pydantic/pydantic-ai/pull/11066))
- Keep the prompt cache when changing thinking effort mid-conversation on OpenRouter, via its `configuration_update` system message ([#11426](https://github.com/pydantic/pydantic-ai/pull/11426))
- Start [`GraphBuilder`][pydantic_graph.graph_builder.GraphBuilder] broadcast branches in `.to()` order instead of reversed, which can break replay of durable workflows paused across the upgrade ([#11408](https://github.com/pydantic/pydantic-ai/pull/11408))
- Cache `on_change='append'` instruction blocks behind a second cache point after the static instructions ([#11351](https://github.com/pydantic/pydantic-ai/pull/11351))
- Build Harness [`SystemReminders`][pydantic_ai_harness.system_reminders.SystemReminders] on request-scoped system prompts and deprecate `cache_ttl` ([#9712](https://github.com/pydantic/pydantic-ai/pull/9712))
- Add [`CodeMode(monty_sandbox=...)`][pydantic_ai_harness.CodeMode], which takes a remote Monty URL or a function that builds the pool, and deprecate `monty_sandbox_url` ([#11141](https://github.com/pydantic/pydantic-ai/pull/11141))

### [v2.61.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.61.0)

- Warn when a provider-specific thinking setting from a broader scope overrides [`thinking`][pydantic_ai.settings.ModelSettings.thinking] ([#10231](https://github.com/pydantic/pydantic-ai/pull/10231))
- Send the least thinking a model accepts for [`thinking=False`][pydantic_ai.settings.ModelSettings.thinking] on models that can't turn thinking off ([#11036](https://github.com/pydantic/pydantic-ai/pull/11036))
- Raise `NotImplementedError` for a file in a [`CohereModel`][pydantic_ai.models.cohere.CohereModel] tool return instead of dropping it ([#11114](https://github.com/pydantic/pydantic-ai/pull/11114))
- Keep concurrent workspace runs attached to their own Prefect environments ([#11160](https://github.com/pydantic/pydantic-ai/pull/11160))
- Keep `bool` and `int` inputs on separate `Literal` decision branches in `pydantic_graph` ([#9091](https://github.com/pydantic/pydantic-ai/pull/9091))
- Deprecate [`google_multi_speaker`][pydantic_ai.realtime.google.GoogleRealtimeModelSettings.google_multi_speaker] on [`GoogleRealtimeModel`][pydantic_ai.realtime.google.GoogleRealtimeModel], which no Gemini Live model supports ([#11064](https://github.com/pydantic/pydantic-ai/pull/11064))
- Accept async `auth` functions in the hosted MCP capabilities ([#10835](https://github.com/pydantic/pydantic-ai/pull/10835))
- Run the authoring checks in [`CapabilityStore.load_active`][pydantic_ai_harness.capability_creation.CapabilityStore.load_active] and stop overwriting unreadable manifests ([#10731](https://github.com/pydantic/pydantic-ai/pull/10731))
- Keep the last valid authored capability on a failed re-author, share the [`CapabilityStore`][pydantic_ai_harness.capability_creation.CapabilityStore] lock per directory, and let runs cancel authoring ([#10767](https://github.com/pydantic/pydantic-ai/pull/10767))
- Reject [`BrowserUse`][pydantic_ai_harness.browser_use.BrowserUse] prohibited lists browser-use would match by exact hostname, and retry when redacted schema keys collide ([#10775](https://github.com/pydantic/pydantic-ai/pull/10775))
- Share one [`LocalStack`][pydantic_ai_harness.localstack.LocalStack] container inside `async with agent:`, stop service-list bypasses and `aws configure` writes to `~/.aws`, and cap `aws_cli` output ([#10828](https://github.com/pydantic/pydantic-ai/pull/10828))
- Make `InputGuardrail` redact the user's own prompt and close fail-open paths in guardrails ([#10841](https://github.com/pydantic/pydantic-ai/pull/10841))
- Keep [`CodeMode(dynamic_catalog=True)`][pydantic_ai_harness.CodeMode] discoveries from rewriting the cached prompt ([#10906](https://github.com/pydantic/pydantic-ai/pull/10906))

### [v2.60.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.60.0)

- Raise model error categories like [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError] from embedding models ([#10804](https://github.com/pydantic/pydantic-ai/pull/10804))
- Add [`usage_limits`][pydantic_ai.models.ModelSelectionContext.usage_limits], [`deadline`][pydantic_ai.models.ModelSelectionContext.deadline], [`run_id`][pydantic_ai.models.ModelSelectionContext.run_id] and [`conversation_id`][pydantic_ai.models.ModelSelectionContext.conversation_id] to [`ModelSelectionContext`][pydantic_ai.models.ModelSelectionContext] ([#10856](https://github.com/pydantic/pydantic-ai/pull/10856))
- Default [`BedrockConverseModel`][pydantic_ai.models.bedrock.BedrockConverseModel]'s `maxTokens` to Claude's maximum output, streaming such requests behind the scenes ([#10845](https://github.com/pydantic/pydantic-ai/pull/10845))
- Deprecate [`RetryPromptPart`][pydantic_ai.messages.RetryPromptPart] in favor of [`ToolReturnPart(outcome='retried')`][pydantic_ai.messages.ToolReturnPart] and [`RetryFeedbackPart`][pydantic_ai.messages.RetryFeedbackPart] ([#8094](https://github.com/pydantic/pydantic-ai/pull/8094)). Code that finds tool errors with `isinstance(part, RetryPromptPart)` now finds none, in new runs or loaded histories: see the [`RetryPromptPart` deprecation entry](#deprecated-in-v2-to-be-removed-in-v3)
- Summarize harness-added user-channel content as `<harness_data>` instead of user messages in [`SummarizingCompaction`][pydantic_ai_harness.compaction.SummarizingCompaction] ([#10833](https://github.com/pydantic/pydantic-ai/pull/10833))
- Give [`AskUser`][pydantic_ai_harness.ask_user.AskUser], [`ConversationSearch`][pydantic_ai_harness.conversation_search.ConversationSearch], [`Macroscope`][pydantic_ai_harness.macroscope.Macroscope], [`ManagedPrompt`][pydantic_ai_harness.ManagedPrompt], [`PlaywrightBrowser`][pydantic_ai_harness.playwright.PlaywrightBrowser] and [`PydanticAIDocs`][pydantic_ai_harness.pydantic_ai_docs.PydanticAIDocs] a stable default `id`, and append [`ManagedPrompt`][pydantic_ai_harness.ManagedPrompt] version changes ([#10904](https://github.com/pydantic/pydantic-ai/pull/10904))
- Derive the [`MCP`][pydantic_ai.capabilities.MCP] capability's default `id` from the server URL's hostname only, and reject two servers on one host without explicit ids ([#10807](https://github.com/pydantic/pydantic-ai/pull/10807))
- Record who wrote a memory file with an opt-in `MetadataMemoryStore` and [`Memory(write_metadata=...)`][pydantic_ai_harness.memory.Memory] ([#10892](https://github.com/pydantic/pydantic-ai/pull/10892))
- Let a named [`InstructionPart`][pydantic_ai.messages.InstructionPart] passed to a run's `instructions` opt into `on_change='append'`, keyed `run:<name>` ([#10789](https://github.com/pydantic/pydantic-ai/pull/10789))
- Keep [`SummarizingCompaction(keep_user_messages=True)`][pydantic_ai_harness.compaction.SummarizingCompaction] copies recognized after their request is merged ([#10914](https://github.com/pydantic/pydantic-ai/pull/10914))
- Strip request-level `instructions` from untrusted history in [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] and server-managed UI adapters ([#10897](https://github.com/pydantic/pydantic-ai/pull/10897))
- Send tool returns whose JSON form is a string, like `datetime` and `UUID`, to the model unquoted so restored histories match the first run ([#10488](https://github.com/pydantic/pydantic-ai/pull/10488))
- Keep the ids of instructions a wrapper toolset passes on from the toolsets it wraps ([#10909](https://github.com/pydantic/pydantic-ai/pull/10909))
- Include [`settings`][pydantic_ai.models.Model.settings] and [`profile`][pydantic_ai.models.Model.profile] in model equality and [`Model`][pydantic_ai.models.Model] `repr` ([#9474](https://github.com/pydantic/pydantic-ai/pull/9474))
- Deprecate [`OpenAIDecisionsProvider`][pydantic_ai.providers.openai_decisions.OpenAIDecisionsProvider] and let [`OpenAIDecisionsModel`][pydantic_ai.models.openai_decisions.OpenAIDecisionsModel] take [`OpenAIProvider`][pydantic_ai.providers.openai.OpenAIProvider] ([#10951](https://github.com/pydantic/pydantic-ai/pull/10951))
- Record every mid-run tool population change as a [`ToolAvailabilityDeltaPart`][pydantic_ai.messages.ToolAvailabilityDeltaPart] ([#9405](https://github.com/pydantic/pydantic-ai/pull/9405))
- Send typed text to the GPT-Live backend as a user turn, so [`send(text)`][pydantic_ai.realtime.RealtimeSession.send] runs the agent's tools ([#10960](https://github.com/pydantic/pydantic-ai/pull/10960))
- Keep tool returns shaped like media markers from breaking [`StepPersistence`][pydantic_ai_harness.step_persistence.StepPersistence] snapshots, and fix `SqliteMediaStore`, `DiskMediaStore`, `MongoMediaStore` and `S3MediaStore` edge cases ([#10834](https://github.com/pydantic/pydantic-ai/pull/10834))
- Send settings stated by either of two merged [`Advisor`][pydantic_ai_harness.advisor.Advisor] capabilities ([#10726](https://github.com/pydantic/pydantic-ai/pull/10726))
- Drop client-supplied [`TextContent.metadata`][pydantic_ai.messages.TextContent.metadata] from user prompts in [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] ([#10943](https://github.com/pydantic/pydantic-ai/pull/10943))
- Raise [`ModelConnectionError`][pydantic_ai.exceptions.ModelConnectionError] and [`ModelTimeoutError`][pydantic_ai.exceptions.ModelTimeoutError] for xAI gRPC connection failures and client timeouts ([#11080](https://github.com/pydantic/pydantic-ai/pull/11080))
- Send the agent's [`system_prompt`][pydantic_ai.agent.Agent.system_prompt] and seeded history's system prompts to realtime sessions ([#11055](https://github.com/pydantic/pydantic-ai/pull/11055))
- Deliver [`SubAgents`][pydantic_ai_harness.subagents.SubAgents] background task output as framed `<task_output>` data instead of in a [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] ([#10550](https://github.com/pydantic/pydantic-ai/pull/10550))
- Keep [`BrowserUse`][pydantic_ai_harness.browser_use.BrowserUse] secrets on allowlisted sites and out of tool results, and fix allowlist and `file://` gaps ([#10771](https://github.com/pydantic/pydantic-ai/pull/10771))
- Match [`FileSystem`][pydantic_ai_harness.FileSystem] denied and read-only patterns case-insensitively, protect `.git` files, and bound reads and Python regex searches ([#10825](https://github.com/pydantic/pydantic-ai/pull/10825))
- Filter `GitHub` tools on `readOnlyHint` under `read_only=True`, reject `'oauth'`, and deprecate plain `http://` URLs ([#10815](https://github.com/pydantic/pydantic-ai/pull/10815))
- Add `'max'` to unified [`thinking`][pydantic_ai.settings.ModelSettings.thinking] effort levels ([#10920](https://github.com/pydantic/pydantic-ai/pull/10920))

### [v2.59.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.59.0)

- Remove shut-down Groq models `playai-tts`, `playai-tts-arabic`, `meta-llama/llama-guard-4-12b` and `meta-llama/llama-4-maverick-17b-128e-instruct` ([#10306](https://github.com/pydantic/pydantic-ai/pull/10306))
- Distinguish omitted provider usage from reported zero and add [`UsageLimitUnavailableWarning`][pydantic_ai.exceptions.UsageLimitUnavailableWarning] ([#9491](https://github.com/pydantic/pydantic-ai/pull/9491))
- Add `on_change='append'` to preserve dynamic instruction prefixes ([#8188](https://github.com/pydantic/pydantic-ai/pull/8188))
- Stop recording that a realtime session ended when a tool raised, and document that it goes on ([#10782](https://github.com/pydantic/pydantic-ai/pull/10782))
- Record what the user heard of ElevenLabs Agents replies they barged in on, adding the [`OutputItemCut`][pydantic_ai.realtime.lifecycle.OutputItemCut] lifecycle event ([#10739](https://github.com/pydantic/pydantic-ai/pull/10739))
- Append the next hour to `LogfireMCP` history instead of rewriting its instructions, keeping the prompt cache ([#10543](https://github.com/pydantic/pydantic-ai/pull/10543))
- Settle a realtime reply only with the response that answers it, adding [`AnswersRevised`][pydantic_ai.realtime.lifecycle.AnswersRevised] ([#10668](https://github.com/pydantic/pydantic-ai/pull/10668))
- Add provider-neutral model error categories like [`ModelRateLimitError`][pydantic_ai.exceptions.ModelRateLimitError], [`ModelUnavailableError`][pydantic_ai.exceptions.ModelUnavailableError], [`ModelServerError`][pydantic_ai.exceptions.ModelServerError] and [`ModelContextWindowExceededError`][pydantic_ai.exceptions.ModelContextWindowExceededError], and [`ModelHTTPError.for_category`][pydantic_ai.exceptions.ModelHTTPError.for_category] ([#9354](https://github.com/pydantic/pydantic-ai/pull/9354))
- Frame `BackgroundTools` results as `<tool_result>` tool output instead of untagged user text ([#10548](https://github.com/pydantic/pydantic-ai/pull/10548))
- Send [`TrajectoryJudge`][pydantic_ai_harness.TrajectoryJudge] steering as a framework [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] note plus the judge message as escaped `<judge_feedback>` data, both marked with `metadata` ([#10545](https://github.com/pydantic/pydantic-ai/pull/10545))
- Check [`tool_calls_limit`][pydantic_ai.usage.UsageLimits.tool_calls_limit] before each [`CodeMode`][pydantic_ai_harness.CodeMode] nested tool call ([#10362](https://github.com/pydantic/pydantic-ai/pull/10362))
- Let [`GitHubCopilotProvider`][pydantic_ai.providers.github_copilot.GitHubCopilotProvider] send a configurable `copilot-integration-id` via `integration_id` or `GITHUB_COPILOT_INTEGRATION_ID` ([#10784](https://github.com/pydantic/pydantic-ai/pull/10784))

### [v2.58.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.58.0)

- Count a resumed `'suspended'` response's usage only in the run that produced it, in [`RunUsage`][pydantic_ai.usage.RunUsage], [`UsageLimits`][pydantic_ai.usage.UsageLimits] and [`SpendLimits`][pydantic_ai_harness.spend.SpendLimits] ([#10078](https://github.com/pydantic/pydantic-ai/pull/10078))
- Make [`RealtimeConnection`][pydantic_ai.realtime.codec.RealtimeConnection] yield lifecycle events through a public [`pydantic_ai.realtime.lifecycle`][pydantic_ai.realtime.lifecycle] module ([#10353](https://github.com/pydantic/pydantic-ai/pull/10353))
- Let `read_file` return images and PDFs, and describe other binary files ([#9596](https://github.com/pydantic/pydantic-ai/pull/9596))
- Record a realtime reply the user cut off after it finished generating as interrupted, and mark interrupted speech when seeding ([#10466](https://github.com/pydantic/pydantic-ai/pull/10466))
- Treat a native tool as unsupported when the model can't apply its `allowed_domains`, `blocked_domains`, `max_uses` or `external_web_access` setting ([#10451](https://github.com/pydantic/pydantic-ai/pull/10451))
- Add request-scoped [`SystemPromptPart(scope='request')`][pydantic_ai.messages.SystemPromptPart] sent natively as Anthropic `clear_at` system messages ([#9711](https://github.com/pydantic/pydantic-ai/pull/9711))
- Send Harness [`WarnNearLimits`][pydantic_ai_harness.compaction.WarnNearLimits] warnings as request-scoped system prompts ([#10561](https://github.com/pydantic/pydantic-ai/pull/10561))
- Escape [`RepoContext`][pydantic_ai_harness.repo_context.RepoContext] `<context-file>` blocks and send the nested-directory pointer as a [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] ([#10558](https://github.com/pydantic/pydantic-ai/pull/10558))
- Make the profile's [`supports_auto_cache`][pydantic_ai.profiles.ModelProfile.supports_auto_cache] decide [`anthropic_cache`][pydantic_ai.models.anthropic.AnthropicModelSettings.anthropic_cache], and use automatic caching on legacy `AsyncAnthropicBedrock` for Claude Opus 4.7 and later ([#10551](https://github.com/pydantic/pydantic-ai/pull/10551))
- Let any module define a [`ToolKind`][pydantic_ai.messages.ToolKind] with typed tool parts, and keep unknown kinds loadable ([#9710](https://github.com/pydantic/pydantic-ai/pull/9710))
- Emit [`Planning`][pydantic_ai_harness.planning.Planning] status-tool events after their store reads, so DBOS recovery with an `event_stream_handler` replays in order. Existing DBOS workflows using [`Planning`][pydantic_ai_harness.planning.Planning] with an `event_stream_handler` may not recover after upgrading; let in-flight workflows finish first or deploy a new DBOS application version ([#10343](https://github.com/pydantic/pydantic-ai/pull/10343))
- Align [`RealtimeTurnCompleteEvent`][pydantic_ai.realtime.RealtimeTurnCompleteEvent] with the exchange boundary that [`wait_for_reply()`][pydantic_ai.realtime.RealtimeSession.wait_for_reply] waits for. To react when a particular response ends, use its [`PartEndEvent`][pydantic_ai.messages.PartEndEvent]s. Caption UIs should keep user parts open until their [`PartEndEvent`][pydantic_ai.messages.PartEndEvent], which can arrive after the reply completes ([#10517](https://github.com/pydantic/pydantic-ai/pull/10517))

### [v2.57.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.57.0)

- Attach namespaced `origin` and `tool_call_id` metadata to `BackgroundTools` completions ([#10196](https://github.com/pydantic/pydantic-ai/pull/10196))
- Take GPT-Live realtime history, usage, and reply waits from the session core ([#10083](https://github.com/pydantic/pydantic-ai/pull/10083))
- Honour `disable-model-invocation` and `user-invocable` in [`Skills`][pydantic_ai_harness.skills.Skills], and skip stray skill library paths ([#10378](https://github.com/pydantic/pydantic-ai/pull/10378))
- Take Gemini Live realtime history, usage, and reply waits from the session core ([#10082](https://github.com/pydantic/pydantic-ai/pull/10082))

### [v2.56.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.56.0)

- Run [`BrowserUse`][pydantic_ai_harness.browser_use.BrowserUse] on the host model by default and make browser-use telemetry opt-in ([#9506](https://github.com/pydantic/pydantic-ai/pull/9506))

### [v2.55.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.55.0)

- Require Python 3.11 or newer in every package; Python 3.10 installs resolve to 2.54.0 and earlier ([#9526](https://github.com/pydantic/pydantic-ai/pull/9526))
- Record the tool requests of [`ExaSearch`][pydantic_ai_harness.exa.ExaSearch], [`YouSearch`][pydantic_ai_harness.youdotcom.YouSearch], [`LocalStack`][pydantic_ai_harness.localstack.LocalStack] and other harness capabilities under durable execution ([#9705](https://github.com/pydantic/pydantic-ai/pull/9705))
- Bound retained realtime audio like retained images with `retain_audio_max_seconds` ([#9702](https://github.com/pydantic/pydantic-ai/pull/9702))
- Prefix `LogfireMCP` tool names with `logfire_` ([#9868](https://github.com/pydantic/pydantic-ai/pull/9868))
- Serialize [`FileUrl.media_type`][pydantic_ai.messages.FileUrl.media_type] as `null` for extensionless URLs instead of raising ([#8405](https://github.com/pydantic/pydantic-ai/pull/8405))
- Take realtime history, usage, and reply waits from the session core on OpenAI, Azure OpenAI, and xAI ([#9612](https://github.com/pydantic/pydantic-ai/pull/9612))
- Keep default `run_id` and `conversation_id` stable when a durable run is re-executed ([#9701](https://github.com/pydantic/pydantic-ai/pull/9701))
- Record each failed [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] attempt with its model, timing, error and usage, and count rejected responses in [`RunUsage`][pydantic_ai.usage.RunUsage] ([#8745](https://github.com/pydantic/pydantic-ai/pull/8745))

### [v2.54.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.54.0)

- Handle draft-7 list-form `items` in [`JsonSchemaTransformer`][pydantic_ai.profiles.JsonSchemaTransformer], [`TestModel`][pydantic_ai.models.test.TestModel] and Mistral streamed output, and make [`TestModel`][pydantic_ai.models.test.TestModel] accept boolean subschemas and cap `prefixItems` at `maxItems` ([#9560](https://github.com/pydantic/pydantic-ai/pull/9560))
- Fix [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration] under [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] and `dataclasses.replace`, and compare [`Embedder`][pydantic_ai.embeddings.Embedder] by identity ([#9477](https://github.com/pydantic/pydantic-ai/pull/9477))
- Refuse a second durable execution engine on an agent before either binds ([#9391](https://github.com/pydantic/pydantic-ai/pull/9391))
- Make `wrap_*` hooks enclose complete stage lifecycles ([#7053](https://github.com/pydantic/pydantic-ai/pull/7053))
- Re-raise model errors from Temporal model activities with their original type in workflow code ([#9580](https://github.com/pydantic/pydantic-ai/pull/9580))
- End the run when a `BackgroundTools` tool raises an unexpected exception, as a sequential tool does ([#9434](https://github.com/pydantic/pydantic-ai/pull/9434))
- Drop the [`SubAgents`][pydantic_ai_harness.subagents.SubAgents] `agent_folders` default-change warning: since v2.52.0 ([#9023](https://github.com/pydantic/pydantic-ai/pull/9023)) the `agents` folder is not loaded by default, so pass `agent_folders='agents'` to keep loading it ([#9424](https://github.com/pydantic/pydantic-ai/pull/9424))

### [v2.53.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.53.0)

- Add `oneOf` schema support to [`TestModel`][pydantic_ai.models.test.TestModel]'s generated data ([#8783](https://github.com/pydantic/pydantic-ai/pull/8783))
- Deprecate `pydantic_ai_harness.step_persistence.naming` ([#9499](https://github.com/pydantic/pydantic-ai/pull/9499))

### [v2.52.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.52.0)

- Run harness capabilities in any workspace: [`Coder`][pydantic_ai_harness.coder.Coder], [`FileSystem`][pydantic_ai_harness.FileSystem], [`Shell`][pydantic_ai_harness.Shell] and the rest work through [`ctx.workspace`][pydantic_ai.tools.RunContext.workspace], locally or in a sandbox ([#8866](https://github.com/pydantic/pydantic-ai/pull/8866))
- Replace [`ModalSandbox`][pydantic_ai_harness.modal_sandbox.ModalSandbox]'s own tools with a Modal workspace, so [`Coder`][pydantic_ai_harness.coder.Coder], [`Shell`][pydantic_ai_harness.Shell] and [`FileSystem`][pydantic_ai_harness.FileSystem] run in the sandbox; [`ModalSandboxBackend`][pydantic_ai_harness.modal_sandbox.ModalSandboxBackend] replaces `ModalSandboxSession` ([#8867](https://github.com/pydantic/pydantic-ai/pull/8867))
- Raise [`AnthropicModel`][pydantic_ai.models.anthropic.AnthropicModel]'s default [`max_tokens`][pydantic_ai.settings.ModelSettings.max_tokens] from 4096 to 16384 on Claude Sonnet 4.5 and later ([#9025](https://github.com/pydantic/pydantic-ai/pull/9025))
- Keep the prompt as a [`DecisionModel`][pydantic_ai.models.decision.DecisionModel]'s judged `text` after a retry ([#8967](https://github.com/pydantic/pydantic-ai/pull/8967))
- Stop [`SubAgents`][pydantic_ai_harness.subagents.SubAgents] loading agent files by default, and deprecate `inherit_tools` ([#9023](https://github.com/pydantic/pydantic-ai/pull/9023))
- Default [`AnthropicModel`][pydantic_ai.models.anthropic.AnthropicModel]'s [`max_tokens`][pydantic_ai.settings.ModelSettings.max_tokens] to the model's maximum output, streaming such requests behind the scenes ([#9298](https://github.com/pydantic/pydantic-ai/pull/9298))

### [v2.51.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.51.0)

- Match dated `gemini-3.8-live` ids, reject [`google_affective_dialog`][pydantic_ai.realtime.google.GoogleRealtimeModelSettings.google_affective_dialog] on Gemini 3.1 Flash Live and 3.8 Live at connect, and raise [`RealtimeError`][pydantic_ai.realtime.RealtimeError] for Gemini Live close codes ([#8761](https://github.com/pydantic/pydantic-ai/pull/8761))
- Raise a [`UserError`][pydantic_ai.exceptions.UserError] for a realtime [`tool_choice`][pydantic_ai.realtime.RealtimeModelSettings.tool_choice] that forces a tool call on OpenAI, Azure OpenAI, and xAI ([#8755](https://github.com/pydantic/pydantic-ai/pull/8755))

### [v2.50.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.50.0)

- Ask a [`DecisionModel`][pydantic_ai.models.decision.DecisionModel] which route to take by name, with one label per route ([#8733](https://github.com/pydantic/pydantic-ai/pull/8733))
- Make [`ModelSelectionContext.messages`][pydantic_ai.models.ModelSelectionContext.messages] end with the request being routed, and add [`ModelSelectionContext.prompt`][pydantic_ai.models.ModelSelectionContext.prompt] ([#8737](https://github.com/pydantic/pydantic-ai/pull/8737))
- Replace the decision model's tool-call lean with an opt-in [`decision_route_threshold`][pydantic_ai.models.decision.DecisionModelSettings.decision_route_threshold] ([#8739](https://github.com/pydantic/pydantic-ai/pull/8739))

### [v2.47.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.47.0)

- Name a `None` output route `None` rather than `NoneType` ([#8590](https://github.com/pydantic/pydantic-ai/pull/8590))
- Raise when [`UserPromptPart.content`][pydantic_ai.messages.UserPromptPart.content] is not a `str` or a sequence, instead of silently sending a `dict`'s keys ([#8595](https://github.com/pydantic/pydantic-ai/pull/8595))

### [v2.44.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.44.0)

- Make [`RunContext.enqueue()`][pydantic_ai.tools.RunContext.enqueue] safe from worker threads ([#7758](https://github.com/pydantic/pydantic-ai/pull/7758))
- Require a JSON `Content-Type` on UI adapter requests ([#8396](https://github.com/pydantic/pydantic-ai/pull/8396))
- Dispatch a capability `@durable_operation` called from a per-request hook, instead of silently running it inline ([#8395](https://github.com/pydantic/pydantic-ai/pull/8395))

### [v2.42.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.42.0)

- Reject invalid [`DeferredToolResults.approvals`][pydantic_ai.tools.DeferredToolResults.approvals] values ([#8081](https://github.com/pydantic/pydantic-ai/pull/8081))

### [v2.38.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.38.0)

- Give one-off capabilities a default `id` and a [`combine`][pydantic_ai.capabilities.AbstractCapability.combine] rule for repeats ([#7248](https://github.com/pydantic/pydantic-ai/pull/7248))

### [v2.36.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.36.0)

- Add `--mcp-config` support and tool-call streaming to `clai` ([#1374](https://github.com/pydantic/pydantic-ai/pull/1374))

### [v2.35.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.35.0)

- Deprecate [`RunContext.capability_loaded`][pydantic_ai.tools.RunContext.capability_loaded] and [`available_capability_ids`][pydantic_ai.tools.RunContext.available_capability_ids] in favor of [`capability_active`][pydantic_ai.tools.RunContext.capability_active] and [`active_capability_ids`][pydantic_ai.tools.RunContext.active_capability_ids] ([#7454](https://github.com/pydantic/pydantic-ai/pull/7454))
- Make inclusive integer `maximum` reachable in [`TestModel`][pydantic_ai.models.test.TestModel] ([#7697](https://github.com/pydantic/pydantic-ai/pull/7697))

### [v2.33.0](https://github.com/pydantic/pydantic-ai/releases/tag/v2.33.0)

- Use `httpx2` for Anthropic clients, requiring `anthropic>=1.0.0`. An `http_client` you pass to [`AnthropicProvider`][pydantic_ai.providers.anthropic.AnthropicProvider] must now be an `httpx2.AsyncClient` ([#7657](https://github.com/pydantic/pydantic-ai/pull/7657))

## Breaking Changes

Here's a filtered list of the breaking changes for each version to help you upgrade Pydantic AI.

### v2.62.0 (2026-10-26)

- See [#11111](https://github.com/pydantic/pydantic-ai/pull/11111) - A model request whose `thinking` effort level differs from the one in effect, like a run's first request with `thinking='low'`, emits a [`ModelSettingsDeltaEvent`][pydantic_ai.messages.ModelSettingsDeltaEvent], which a durability `event_stream_handler=` receives in an event-handler activity or step of its own. This can break replay of durable workflows paused across the upgrade: see [Temporal](durable_execution/temporal.md#streaming) and [DBOS](durable_execution/dbos.md#streaming) for who is affected and how to upgrade.

### v2.60.0 (2026-10-22)

Nothing was removed, but code that reads message history behaves differently, and some durable workflows record a different sequence of activities or steps:

- See [#8094](https://github.com/pydantic/pydantic-ai/pull/8094) - Pydantic AI no longer records a [`RetryPromptPart`][pydantic_ai.messages.RetryPromptPart]. A tool retry is that call's [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] with `outcome='retried'`, and a retry that answers no tool call is a [`RetryFeedbackPart`][pydantic_ai.messages.RetryFeedbackPart]. A stored `'retry-prompt'` part loads as one of those too, so `isinstance(part, RetryPromptPart)` matches nothing, and code that counts tool errors that way reports none without an error or warning. Replace that check with [`is_retry(part)`][pydantic_ai.messages.is_retry], which matches both new parts, or on a release that predates it, with `isinstance(part, RetryFeedbackPart) or (isinstance(part, ToolReturnPart) and part.outcome == 'retried')`; [Finding tool errors in history](retries.md#finding-tool-errors-in-history) shows it in use, and how to also find tool calls that failed. The retry text sent to the model changed too, and changed again in v2.68.0: see "What the model now sees" in the [deprecation entry](#deprecated-in-v2-to-be-removed-in-v3), which lists the other changes.
- See [#9405](https://github.com/pydantic/pydantic-ai/pull/9405) - A tool that joins the agent's tools mid-run emits a [`ToolAvailabilityDeltaEvent`][pydantic_ai.messages.ToolAvailabilityDeltaEvent], which a durability `event_stream_handler=` receives in an event-handler activity or step of its own. This can break replay of durable workflows paused across the upgrade: see [Temporal](durable_execution/temporal.md#streaming) and [DBOS](durable_execution/dbos.md#streaming) for who is affected and how to upgrade.

### v2.0.0 (2026-06-23)

The stable V2.0 release. There are no new breaking or behavior changes since the betas; the full breaking-change list and recommended upgrade path are in the [v2.0.0b1](#v200b1-2026-05-20) entry below. Install it with:

```bash
uv add pydantic-ai
```

### v2.0.0b7 (2026-06-10)

The seventh V2 beta, forked from **v1.107.0**. There are no new V2 breaking or behavior changes since [v2.0.0b6](#v200b6-2026-06-04) below — everything in that entry applies unchanged — but this beta picks up the latest V1 release on top, which adds Claude Fable 5 / Mythos 5 model support and OpenRouter prompt caching (`CachePoint`), plus `known_model_names()` and Anthropic fixes; see the [v1.107.0 release notes](https://github.com/pydantic/pydantic-ai/releases/tag/v1.107.0) for the full list.

Install it the same way, pinning the exact pre-release version:

```bash
pip/uv-add "pydantic-ai==2.0.0b7"
```

For the full breaking-change list and the recommended upgrade path, see the [v2.0.0b1](#v200b1-2026-05-20) entry below; the only difference is that the latest V1 to upgrade through first is now **v1.107.0**.

### v2.0.0b6 (2026-06-04)

The sixth V2 beta, forked from **v1.106.0**. There are no new V2 breaking or behavior changes since [v2.0.0b5](#v200b5-2026-06-02) below — everything in that entry applies unchanged — but this beta picks up the latest V1 release on top, which adds `api_host`/`timeout` configuration and base `seed` mapping for the xAI provider, plus streaming and data-URI handling fixes; see the [v1.106.0 release notes](https://github.com/pydantic/pydantic-ai/releases/tag/v1.106.0) for the full list.

Install it the same way, pinning the exact pre-release version:

```bash
pip/uv-add "pydantic-ai==2.0.0b6"
```

For the full breaking-change list and the recommended upgrade path, see the [v2.0.0b1](#v200b1-2026-05-20) entry below; the only difference is that the latest V1 to upgrade through first is now **v1.106.0**.

### v2.0.0b5 (2026-06-02)

The fifth V2 beta, forked from **v1.105.0**. There are no new V2 breaking or behavior changes since [v2.0.0b4](#v200b4-2026-05-28) below — everything in that entry (including the prepare-callbacks change) still applies — but this beta picks up the latest V1 release on top, which adds [on-demand (deferred-loading) capabilities](https://github.com/pydantic/pydantic-ai/pull/5230) and [Grok 4.3 `reasoning_effort` support](https://github.com/pydantic/pydantic-ai/pull/5454), plus `GoogleModelSettings.google_cached_content` and Temporal `gateway/` fixes; see the [v1.105.0 release notes](https://github.com/pydantic/pydantic-ai/releases/tag/v1.105.0) for the full list.

Install it the same way, pinning the exact pre-release version:

```bash
pip/uv-add "pydantic-ai==2.0.0b5"
```

For the full breaking-change list and the recommended upgrade path, see the [v2.0.0b1](#v200b1-2026-05-20) entry below; the only difference is that the latest V1 to upgrade through first is now **v1.105.0**.

### v2.0.0b4 (2026-05-28)

The fourth V2 beta, forked from **v1.104.0**. One new V2 behavior change since [v2.0.0b3](#v200b3-2026-05-22):

- Prepare callbacks (`prepare_tools=` / `PrepareTools` capability) that return `None` now raise `TypeError` instead of silently stripping all tools. V1.103.0 announces this change via `PydanticAIDeprecationWarning` (see [#5188](https://github.com/pydantic/pydantic-ai/pull/5188)); V2 turns the warning into a hard error (see [#5668](https://github.com/pydantic/pydantic-ai/pull/5668)). Return an empty list (`[]`) when you mean "no tools for this turn."

This beta also picks up two V1 releases on top — [v1.103.0](https://github.com/pydantic/pydantic-ai/releases/tag/v1.103.0) and [v1.104.0](https://github.com/pydantic/pydantic-ai/releases/tag/v1.104.0) — together adding Claude Opus 4.8 support, `McpServer.list_prompts` / `get_prompt`, message-timestamp roundtripping through `VercelAIAdapter`'s `UIMessage.metadata`, OpenRouter eager input streaming, and several Bedrock and UI fixes. See those release notes for the full list.

Install it the same way, pinning the exact pre-release version:

```bash
pip/uv-add "pydantic-ai==2.0.0b4"
```

For the full breaking-change list and the recommended upgrade path, see the [v2.0.0b1](#v200b1-2026-05-20) entry below; the only difference is that the latest V1 to upgrade through first is now **v1.104.0**.

### v2.0.0b3 (2026-05-22)

The third V2 beta, forked from **v1.102.0**. There are no new V2 breaking changes since [v2.0.0b1](#v200b1-2026-05-20) below — everything in that entry applies unchanged — but this beta picks up the latest V1 release on top, which is a bug-fix release; see the [v1.102.0 release notes](https://github.com/pydantic/pydantic-ai/releases/tag/v1.102.0) for the full list.

Install it the same way, pinning the exact pre-release version:

```bash
pip/uv-add "pydantic-ai==2.0.0b3"
```

For the full breaking-change list and the recommended upgrade path, see the [v2.0.0b1](#v200b1-2026-05-20) entry below; the only difference is that the latest V1 to upgrade through first is now **v1.102.0**.

### v2.0.0b2 (2026-05-21)

The second V2 beta, forked from **v1.101.0**. There are no new V2 breaking changes since [v2.0.0b1](#v200b1-2026-05-20) below — everything in that entry applies unchanged — but this beta picks up the latest V1 release on top, which adds the [pending message queue](https://github.com/pydantic/pydantic-ai/pull/4980) (`ctx.enqueue` / `agent_run.enqueue`).

Install it the same way, pinning the exact pre-release version:

```bash
pip/uv-add "pydantic-ai==2.0.0b2"
```

For the full breaking-change list and the recommended upgrade path, see the [v2.0.0b1](#v200b1-2026-05-20) entry below; the only difference is that the latest V1 to upgrade through first is now **v1.101.0**.

### v2.0.0b1 (2026-05-20)

The first V2 beta, forked from **v1.100.0**, which deprecates most of what V2 removes. V2 leans into a harness-first design with [capabilities](capabilities/overview.md) as a core primitive: a single, composable unit that bundles an agent's tools, [hooks](hooks.md), instructions, and model settings, reaching every layer of the agent through one concept. Many of V2's changes move configuration that used to be spread across `Agent` arguments onto that primitive, alongside the behavior changes that V1's stability guarantee didn't allow. Pydantic AI stays a small core: some capabilities ship with it, more come from the first-party [Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/), and others are third-party or your own.

The breaking changes below are split into two groups:

- [**Changes not covered by deprecation warnings**](#changes-not-covered-by-deprecation-warnings) — removals and behavior changes that couldn't be announced via a V1 deprecation warning. Review these even if you're already on the latest V1 with no warnings.
- [**Changes covered by deprecation warnings**](#changes-covered-by-deprecation-warnings) — if you upgraded to the latest V1 and resolved every deprecation warning, you've already made these. They're listed with full before → after for reference.

**Recommended upgrade path.** To make the jump as smooth as possible:

1. **Upgrade to the latest V1 release.** Most of what V2 removes is deprecated as of **v1.100.0** (the release this beta is forked from), so any V1 at or above that version surfaces those warnings.
2. **Resolve every deprecation warning.** The [changes covered by deprecation warnings](#changes-covered-by-deprecation-warnings) were announced in V1 via warnings that name the new API and, where possible, include a migration snippet. Run your test suite (or app) with warnings visible and address each one — by hand or by pointing a coding agent at them — to migrate across the bulk of V2 ahead of time.
3. **Upgrade to V2** and make the [changes not covered by deprecation warnings](#changes-not-covered-by-deprecation-warnings) — primarily default-behavior changes and a handful of removals with no V1 deprecation.

You can also upgrade straight to V2 and work through the list below directly — it's organized so a coding agent can apply the code changes mechanically. Resolving deprecation warnings on the latest V1 first is still the smoother path, since it spreads the work out and leaves you only the behavior changes to reason about consciously at the end.

Message history serialized with V1 (via [`ModelMessagesTypeAdapter`][pydantic_ai.messages.ModelMessagesTypeAdapter]) continues to deserialize in V2.

#### Changes not covered by deprecation warnings

These removals and behavior changes could not be announced via a V1 deprecation warning, so review them even if you've resolved every deprecation warning on the latest V1.

**Code changes:**

- Generic type parameter defaults changed from `None` to `object`: an un-parameterized `Agent(...)` now infers `Agent[object, str]` instead of `Agent[None, str]`, and the `pydantic_graph` `StateT`/`RunEndT`/`DepsT` defaults changed to match. Update explicit `Agent[None, ...]`, `RunContext[None]`, and `Tool[None]` annotations that don't actually require `None` dependencies to use `object`. This is a type-checking-only change; runtime behavior is unchanged. See [#5307](https://github.com/pydantic/pydantic-ai/pull/5307).
- The `pydantic_graph.persistence` package and the `pydantic_graph.mermaid` module are removed, with no V2 equivalent for standalone Mermaid generation (render diagrams with `Graph.render()`). The builder API deliberately does not snapshot graph state, so there is no `pydantic_graph` replacement for the persistence package; to save, resume, and fork **agent run** state, [Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/) ships the [`StepPersistence`](https://pydantic.dev/docs/ai/harness/step-persistence/) capability. The move of the [`GraphBuilder`][pydantic_graph.GraphBuilder] API out of `pydantic_graph.beta` to the top-level `pydantic_graph` *was* deprecation-announced; see [below](#changes-covered-by-deprecation-warnings). See [#5470](https://github.com/pydantic/pydantic-ai/pull/5470).
- [`ModelProfile`][pydantic_ai.profiles.ModelProfile] and its subclasses are now `TypedDict`s instead of dataclasses. Passing `profile=OpenAIModelProfile(field=value)` into a model still works unchanged; the migration only matters if you read or mutate profile fields, or call `.update()`/`.from_profile()`. See [`ModelProfile` is now a `TypedDict`](#modelprofile-is-now-a-typeddict) below. ([#5481](https://github.com/pydantic/pydantic-ai/pull/5481))

**Default behavior changes** — same API, different runtime behavior (roughly ordered by how many users they affect):

- A bare `uv add pydantic-ai` / `pip install pydantic-ai` now installs a slimmer set of extras (frontier providers plus minimal integrations); providers like `bedrock`, `groq`, and `mistral` are no longer included by default, so you'll need to add the extras you use. See [Slimmer default extras](#slimmer-default-pydantic-ai-extras) below. ([#5467](https://github.com/pydantic/pydantic-ai/pull/5467))
- The default `end_strategy` changed from `'early'` to `'graceful'`: when a model calls function tools in the same response as a successful output tool, those function tools now run (and their side effects happen) instead of being skipped, and tool calls run in the order the model emitted them. See [Parallel tool-call execution order](#parallel-tool-call-execution-runs-in-emission-order) below. ([#5339](https://github.com/pydantic/pydantic-ai/pull/5339))
- The default instrumentation format is now version 5, and agent run spans report token usage under `gen_ai.aggregated_usage.*`. See [Instrumentation defaults](#instrumentation-defaults-to-version-5-with-aggregated-usage-attributes) below. ([#5523](https://github.com/pydantic/pydantic-ai/pull/5523))
- [`capture_run_messages()`][pydantic_ai.capture_run_messages] now also captures the partial `ModelRequest`/`ModelResponse` from an interrupted run, marked with `state='interrupted'` (a new `ModelRequest.state` field is added). Code that asserts on exact captured-message counts on error paths may need updating. See [#5364](https://github.com/pydantic/pydantic-ai/pull/5364).
- Output tool calls and returns now emit dedicated `OutputToolCallEvent`/`OutputToolResultEvent` instead of `FunctionToolCallEvent`/`FunctionToolResultEvent`. Separately, native tool calls and returns no longer emit dedicated events at all — the `BuiltinToolCallEvent`/`BuiltinToolResultEvent` classes are removed and they surface only via the standard `PartStartEvent`/`PartDeltaEvent`. See [#5332](https://github.com/pydantic/pydantic-ai/pull/5332) and [#5476](https://github.com/pydantic/pydantic-ai/pull/5476).

##### [`ModelProfile`][pydantic_ai.profiles.ModelProfile] is now a `TypedDict` {#modelprofile-is-now-a-typeddict}

See the [Model Profile guide](models/compatible-apis.md#model-profile) for an overview of what a model profile is and how to configure one.

[`ModelProfile`][pydantic_ai.profiles.ModelProfile] and all its subclasses ([`OpenAIModelProfile`][pydantic_ai.profiles.openai.OpenAIModelProfile], [`AnthropicModelProfile`][pydantic_ai.profiles.anthropic.AnthropicModelProfile], [`GoogleModelProfile`][pydantic_ai.profiles.google.GoogleModelProfile], `BedrockModelProfile`, etc.) are now `TypedDict(total=False)` instead of `@dataclass`. This unifies the mental model with [`ModelSettings`][pydantic_ai.settings.ModelSettings] (also a `TypedDict`) and enables direct dict-spread for cross-class merging.

`ModelProfile.update()` and `ModelProfile.from_profile()` are removed; use the module-level [`merge_profile`][pydantic_ai.profiles.merge_profile] (later argument wins per key).

Migration recipes:

| v1 (dataclass) | v2 (TypedDict) |
|---|---|
| `OpenAIModelProfile(field=value)` | Same syntax; returns a partial `dict` instead of a fully-defaulted instance. |
| `profile.field` (attribute read) | `profile.get('field', <default>)` — non-trivial defaults are exported from [`pydantic_ai.profiles`][pydantic_ai.profiles] (e.g. [`DEFAULT_THINKING_TAGS`][pydantic_ai.profiles.DEFAULT_THINKING_TAGS], [`DEFAULT_PROMPTED_OUTPUT_TEMPLATE`][pydantic_ai.profiles.DEFAULT_PROMPTED_OUTPUT_TEMPLATE]); the fully-merged base is [`DEFAULT_PROFILE`][pydantic_ai.profiles.DEFAULT_PROFILE]. |
| `profile.field = value` (attribute write) | `profile['field'] = value` |
| `dataclasses.replace(profile, field=value)` | `{**profile, 'field': value}` or `merge_profile(profile, ModelProfile(field=value))` |
| `profile.update(other)` | `merge_profile(profile, other)` |
| `OpenAIModelProfile.from_profile(p)` | Just `p` — no upcasting needed |
| `Model(name, profile=full_profile)` (full replace) | Now merges on top of the provider's default profile — usually what you want. For a hard replace use `Model(name, profile=lambda _default: full_profile)`. |
| `Model(name, profile=fn)` where `fn: Callable[[str], ModelProfile \| None]` | Removed — the user-passed callable is now `Callable[[ModelProfile], ModelProfile]`, receiving the resolved default and returning the final profile. The `(model_name: str) -> ModelProfile \| None` shape is still accepted internally by `Provider.model_profile`. |
| `isinstance(profile, OpenAIModelProfile)` | Not supported by `TypedDict` at runtime — raises `TypeError`. Use `isinstance(profile, dict)` or check key presence (`'openai_chat_supports_web_search' in profile`). Pyright still narrows correctly via the TypedDict subclass annotation. |

`Model.profile` is now the single source of truth for the **resolved** profile. It is composed by [`merge_profile`][pydantic_ai.profiles.merge_profile] in this order (later wins):

1. [`DEFAULT_PROFILE`][pydantic_ai.profiles.DEFAULT_PROFILE] — base defaults for every documented key.
2. `Provider.model_profile(model_name)` — provider/model-specific resolution.
3. The user's `profile=` argument — either a partial dict (merged on top) or a `Callable[[ModelProfile], ModelProfile]` (full control: receives the resolved default, returns the final profile).

##### Resolved profiles now carry cross-class fields

In v1, `ModelProfile.update()` silently filtered out fields not declared on the target class. In v2, dict-spread preserves every key.

This means e.g. a Bedrock-hosted Anthropic model's resolved profile now carries the upstream `anthropic_*` fields alongside the `bedrock_*` fields, where v1 dropped them. No in-tree model class reads cross-class fields, so behavior is unchanged in the standard providers; but custom model classes that do `profile.get('anthropic_supports_adaptive_thinking', False)` on a non-Anthropic route will now see the value the upstream Anthropic profile set, where v1 always returned the default.

See the [Model Profile guide](models/compatible-apis.md#model-profile) for how to configure a profile, and [PR #5481](https://github.com/pydantic/pydantic-ai/pull/5481) for the full `ModelProfile` redesign.

##### Parallel tool-call execution runs in emission order

The default [`end_strategy`][pydantic_ai.agent.EndStrategy] changed from `'early'` to `'graceful'`. This only affects responses where a model calls function tools in the *same* response as an [output tool](output.md#tool-output) (the call that ends the run). When that output tool **succeeds**, the function tools requested alongside it now **run** by default instead of being skipped, so their side effects happen and their results reach the model if the run continues; and a function tool's [`ModelRetry`][pydantic_ai.exceptions.ModelRetry] now suppresses the output result so the model can correct itself on the next round. The case where *every* output tool fails is unchanged: function tools run and the run continues either way. Most agents don't need any change. If you relied on the run ending the instant an output tool succeeds — skipping any function tools requested in the same response — set `end_strategy='early'` explicitly.

The [`sequential=True`](tools-advanced.md#parallel-tool-calls-concurrency) flag on a tool is now a per-tool **barrier** rather than a batch-wide serial switch: a sequential tool runs alone, but other tools in the same response still run in parallel around it. The barrier now also applies to output tools via [`ToolOutput(sequential=True)`][pydantic_ai.output.ToolOutput], not just function tools. To run *all* of a run's tools serially, wrap the run in [`agent.parallel_tool_call_execution_mode('sequential')`][pydantic_ai.agent.AbstractAgent.parallel_tool_call_execution_mode] or set `parallel_tool_calls=False` on the [model settings][pydantic_ai.settings.ModelSettings].

See [Parallel Output Tool Calls](output.md#parallel-output-tool-calls) for the full behavior of all three strategies, and [#5339](https://github.com/pydantic/pydantic-ai/pull/5339).

##### Slimmer default `pydantic-ai` extras

A bare `uv add pydantic-ai` / `pip install pydantic-ai` now installs `pydantic-ai-slim[openai,anthropic,google,cli,mcp,evals,web,retries,logfire]` — frontier providers plus minimal integrations. Providers and integrations that were previously bundled are no longer installed by default; add the ones you use explicitly, e.g. `uv add 'pydantic-ai[bedrock,groq]'`: `bedrock`, `groq`, `mistral`, `cohere`, `xai`, `huggingface`, `temporal`, `ag-ui`, `ui`, and `spec`. See the [installation guide](install.md) for the full list of extras.

Some `pydantic-ai-slim` extras were also removed outright (not just dropped from the default bundle): the `outlines-*` extras (the Outlines integration is removed), `vertexai` (Vertex AI is now served by the `google` extra), `fastmcp` (the FastMCP back-compat shim is removed), and `a2a` (A2A now lives in the upstream `fasta2a` package). See [#5467](https://github.com/pydantic/pydantic-ai/pull/5467).

##### Instrumentation defaults to version 5 with aggregated usage attributes

The default [instrumentation format](logfire.md#configuring-data-format) is now version 5 (versions 2–4 still work but emit a deprecation warning; version 1 and its `event_mode=`/`logger_provider=` arguments are removed). In version 5, deferred tool calls (`CallDeferred`/`ApprovalRequired`) are no longer recorded as span errors.

Separately, [`InstrumentationSettings`][pydantic_ai.models.instrumented.InstrumentationSettings]'s [`use_aggregated_usage_attribute_names`](logfire.md#aggregated-usage-attribute-names) now defaults to `True`: agent run spans report token usage under `gen_ai.aggregated_usage.*` while model request spans keep `gen_ai.usage.*`, which avoids double-counting in backends that sum parent and child usage. Dashboards and alerts that read token usage from run spans must be updated, or set `use_aggregated_usage_attribute_names=False` to keep the V1 attribute names.

See [#5523](https://github.com/pydantic/pydantic-ai/pull/5523).

#### Changes covered by deprecation warnings

These changes were announced in the latest V1 releases via deprecation warnings that name the replacement API. If you upgraded to the latest V1 and resolved every warning, you've already made them. The [V1 → V2 migration map](migration.md) carries the full before → after for every symbol; this section records the behavior that changes with them and the PRs each one landed in.

**Behavior changes that flip silently if the V1 deprecation warning was not addressed** — even though these were announced, an unaddressed warning means the behavior changes without raising an error, so confirm you've handled them:

- The bare `openai:` model prefix now uses the OpenAI Responses API ([`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel]) instead of the Chat Completions API ([`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel]). Use `openai-chat:` to keep Chat Completions, or `openai-responses:` to opt into the new default explicitly. Announced via [#5334](https://github.com/pydantic/pydantic-ai/pull/5334); flipped in [#5469](https://github.com/pydantic/pydantic-ai/pull/5469).
- Provider-adaptive `WebSearch` and `WebFetch` capabilities are now native-only and raise on models that don't support them, and `MCP(url=...)` runs the server locally by default. Restore the V1 fallbacks with `WebSearch(local='duckduckgo')`, `WebFetch(local=True)`, and `MCP(url=..., native=True)`. Announced via [#5331](https://github.com/pydantic/pydantic-ai/pull/5331); changed in [#5333](https://github.com/pydantic/pydantic-ai/pull/5333).

**API removals and renames** — look each old name up in the [migration map](migration.md); the PRs that announced and landed each group are:

| Group | PRs |
| --- | --- |
| Providers: Grok → xAI (`grok:` prefix → `xai:`) | [#5460](https://github.com/pydantic/pydantic-ai/pull/5460) |
| Providers: Google GLA/Vertex → `GoogleProvider`/`GoogleCloudProvider`, `GeminiModel` → `GoogleModel` | [#5336](https://github.com/pydantic/pydantic-ai/pull/5336), [#5543](https://github.com/pydantic/pydantic-ai/pull/5543), [#5479](https://github.com/pydantic/pydantic-ai/pull/5479) |
| Models: `OpenAIModel` → `OpenAIChatModel`, `system_prompt_role` and sampling-settings move into the profile | [#5468](https://github.com/pydantic/pydantic-ai/pull/5468) |
| Models: `StreamedResponse.usage()` becomes a property (affects custom `Model` subclasses) | [#5546](https://github.com/pydantic/pydantic-ai/pull/5546) |
| Models: bare provider-prefix-less names (`Agent('gpt-5')`) now raise `UserError` | [#5464](https://github.com/pydantic/pydantic-ai/pull/5464) |
| Native tools: `builtin_tools` → `native_tools` throughout | [#5338](https://github.com/pydantic/pydantic-ai/pull/5338), [#5396](https://github.com/pydantic/pydantic-ai/pull/5396) |
| Native tools: `UrlContextTool` → `WebFetchTool` | [#5458](https://github.com/pydantic/pydantic-ai/pull/5458) |
| MCP: per-transport server classes → `MCPToolset` | [#5325](https://github.com/pydantic/pydantic-ai/pull/5325), [#5337](https://github.com/pydantic/pydantic-ai/pull/5337) |
| Agent config → capabilities: `instrument=` | [#5434](https://github.com/pydantic/pydantic-ai/pull/5434) |
| Agent config → capabilities: `event_stream_handler=`, `prepare_tools=` | [#5335](https://github.com/pydantic/pydantic-ai/pull/5335), [#5475](https://github.com/pydantic/pydantic-ai/pull/5475) |
| Agent config → capabilities: `history_processors=` | [#5425](https://github.com/pydantic/pydantic-ai/pull/5425) |
| Agent config: `mcp_servers=` → `toolsets=`, `sequential_tool_calls()` → `parallel_tool_call_execution_mode()` | [#5466](https://github.com/pydantic/pydantic-ai/pull/5466) |
| Tools: `DeferredToolCalls` → `DeferredToolRequests`, `DeferredToolset` → `ExternalToolset` | [#5459](https://github.com/pydantic/pydantic-ai/pull/5459) |
| Tools: `FunctionToolset.tool()` now requires a `RunContext` first parameter | [#5462](https://github.com/pydantic/pydantic-ai/pull/5462) |
| Tools: `pydantic_ai.ext.aci` removed (wrap with `Tool.from_schema`) | [#5510](https://github.com/pydantic/pydantic-ai/pull/5510), [#5467](https://github.com/pydantic/pydantic-ai/pull/5467) |
| Usage and response-field renames (`request_tokens` → `input_tokens`, `vendor_details` → `provider_details`, …) | [#5476](https://github.com/pydantic/pydantic-ai/pull/5476) |
| Events: dedicated `OutputToolCallEvent`/`OutputToolResultEvent`, `FunctionToolResultEvent.result` → `.part` | [#5332](https://github.com/pydantic/pydantic-ai/pull/5332) |
| Streaming: `StreamedRunResult` accessor renames, `stream_responses()` → `stream_response()` | [#5296](https://github.com/pydantic/pydantic-ai/pull/5296), [#5463](https://github.com/pydantic/pydantic-ai/pull/5463) |
| Streaming: `Agent.run_stream_events()` is an async context manager only | [#5440](https://github.com/pydantic/pydantic-ai/pull/5440) |
| Results: `result.usage()`/`result.timestamp()`/`stream.get()` become properties | [#5263](https://github.com/pydantic/pydantic-ai/pull/5263) |
| Integrations: `Agent.to_a2a()` and the bundled `fasta2a` move upstream | [#5426](https://github.com/pydantic/pydantic-ai/pull/5426), [#5502](https://github.com/pydantic/pydantic-ai/pull/5502) |
| Integrations: `Agent.to_ag_ui()`/`AGUIApp` → `AGUIAdapter`, `cached_async_http_client` → `create_async_http_client()` | [#5345](https://github.com/pydantic/pydantic-ai/pull/5345), [#5464](https://github.com/pydantic/pydantic-ai/pull/5464) |
| Graph: `pydantic_graph.beta` imports move to top-level `pydantic_graph` | [#5306](https://github.com/pydantic/pydantic-ai/pull/5306), [#5470](https://github.com/pydantic/pydantic-ai/pull/5470) |
| Instrumentation: `version=1` and its `event_mode=`/`logger_provider=` arguments removed | [#5523](https://github.com/pydantic/pydantic-ai/pull/5523) |
| Pydantic Evals: keyword-only arguments, required `Dataset(name=...)`, `Evaluator.name` → `get_serialization_name()` | [#5547](https://github.com/pydantic/pydantic-ai/pull/5547), [#5548](https://github.com/pydantic/pydantic-ai/pull/5548) |
| Pydantic Evals: `evaluation_name`/`evaluator_version` class attributes → `get_default_evaluation_name()`/`get_evaluator_version()` | [#5554](https://github.com/pydantic/pydantic-ai/pull/5554), [#5556](https://github.com/pydantic/pydantic-ai/pull/5556) |

Four of these carry a caveat the name mapping alone doesn't convey:

- **MCP:** `Agent.set_mcp_sampling_model()` is *not* removed — it still sets the sampling model on every registered `MCPToolset`, while `MCPToolset(sampling_model=...)` sets it on one toolset at construction.
- **Instrumentation:** `version=2`/`3`/`4` still work but now emit a deprecation warning, and the default is `version=5` — see [Instrumentation defaults](#instrumentation-defaults-to-version-5-with-aggregated-usage-attributes) above for the behavior changes that ship with it.
- **`Agent(instrument=...)`:** only the constructor arguments are removed. The `Agent.instrument` property, `Agent.instrument_all()`, and `InstrumentedModel` are unchanged.
- **Outlines:** the integration is removed outright. If you'd like to keep using Outlines with Pydantic AI, please file an issue at [dottxt-ai/outlines](https://github.com/dottxt-ai/outlines/issues). See [#5444](https://github.com/pydantic/pydantic-ai/pull/5444).

### v1.0.1 (2025-09-05)

The following breaking change was accidentally left out of v1.0.0:

- See [#2808](https://github.com/pydantic/pydantic-ai/pull/2808) - Remove `Python` evaluator from `pydantic_evals` for security reasons

### v1.0.0 (2025-09-04)

- See [#2725](https://github.com/pydantic/pydantic-ai/pull/2725) - Drop support for Python 3.9
- See [#2738](https://github.com/pydantic/pydantic-ai/pull/2738) - Make many dataclasses require keyword arguments
- See [#2715](https://github.com/pydantic/pydantic-ai/pull/2715) - Remove `cases` and `averages` attributes from `pydantic_evals` spans
- See [#2798](https://github.com/pydantic/pydantic-ai/pull/2798) - Change `ModelRequest.parts` and `ModelResponse.parts` types from `list` to `Sequence`
- See [#2726](https://github.com/pydantic/pydantic-ai/pull/2726) - Default `InstrumentationSettings` version to 2
- See [#2717](https://github.com/pydantic/pydantic-ai/pull/2717) - Remove errors when passing `AsyncRetrying` or `Retrying` object to `AsyncTenacityTransport` or `TenacityTransport` instead of `RetryConfig`

### v0.x.x

Before V1, minor versions were used to introduce breaking changes:

**v0.8.0 (2025-08-26)**

See [#2689](https://github.com/pydantic/pydantic-ai/pull/2689) - `AgentStreamEvent` was expanded to be a union of `ModelResponseStreamEvent` and `HandleResponseEvent`, simplifying the `event_stream_handler` function signature. Existing code accepting `AgentStreamEvent | HandleResponseEvent` will continue to work.

**v0.7.6 (2025-08-26)**

The following breaking change was inadvertently released in a patch version rather than a minor version:

See [#2670](https://github.com/pydantic/pydantic-ai/pull/2670) - `TenacityTransport` and `AsyncTenacityTransport` now require the use of `pydantic_ai.retries.RetryConfig` (which is just a `TypedDict` containing the kwargs to `tenacity.retry`) instead of `tenacity.Retrying` or `tenacity.AsyncRetrying`.

**v0.7.0 (2025-08-12)**

See [#2458](https://github.com/pydantic/pydantic-ai/pull/2458) - `pydantic_ai.models.StreamedResponse` now yields a `FinalResultEvent` along with the existing `PartStartEvent` and `PartDeltaEvent`. If you're using `pydantic_ai.direct.model_request_stream` or `pydantic_ai.direct.model_request_stream_sync`, you may need to update your code to account for this.

See [#2458](https://github.com/pydantic/pydantic-ai/pull/2458) - `pydantic_ai.models.Model.request_stream` now receives a `run_context` argument. If you've implemented a custom `Model` subclass, you will need to account for this.

See [#2458](https://github.com/pydantic/pydantic-ai/pull/2458) - `pydantic_ai.models.StreamedResponse` now requires a `model_request_parameters` field and constructor argument. If you've implemented a custom `Model` subclass and implemented `request_stream`, you will need to account for this.

**v0.6.0 (2025-08-06)**

This release was meant to clean some old deprecated code, so we can get a step closer to V1.

See [#2440](https://github.com/pydantic/pydantic-ai/pull/2440) - The `next` method was removed from the `Graph` class. Use `async with graph.iter(...) as run:  run.next()` instead.

See [#2441](https://github.com/pydantic/pydantic-ai/pull/2441) - The `result_type`, `result_tool_name` and `result_tool_description` arguments were removed from the `Agent` class. Use `output_type` instead.

See [#2441](https://github.com/pydantic/pydantic-ai/pull/2441) - The `result_retries` argument was also removed from the `Agent` class. Use `output_retries` instead.

See [#2443](https://github.com/pydantic/pydantic-ai/pull/2443) - The `data` property was removed from the `FinalResult` class. Use `output` instead.

See [#2445](https://github.com/pydantic/pydantic-ai/pull/2445) - The `get_data` and `validate_structured_result` methods were removed from the
`StreamedRunResult` class. Use `get_output` and `validate_response_output` instead.

See [#2446](https://github.com/pydantic/pydantic-ai/pull/2446) - The `format_as_xml` function was moved to the `pydantic_ai.format_as_xml` module.
Import it via `from pydantic_ai import format_as_xml` instead.

See [#2451](https://github.com/pydantic/pydantic-ai/pull/2451) - Removed deprecated `Agent.result_validator` method, `Agent.last_run_messages` property, `AgentRunResult.data` property, and `result_tool_return_content` parameters from result classes.

**v0.5.0 (2025-08-04)**

See [#2388](https://github.com/pydantic/pydantic-ai/pull/2388) - The `source` field of an `EvaluationResult` is now of type `EvaluatorSpec` rather than the actual source `Evaluator` instance, to help with serialization/deserialization.

See [#2163](https://github.com/pydantic/pydantic-ai/pull/2163) - The `EvaluationReport.print` and `EvaluationReport.console_table` methods now require most arguments be passed by keyword.

**v0.4.0 (2025-07-08)**

See [#1799](https://github.com/pydantic/pydantic-ai/pull/1799) - Pydantic Evals `EvaluationReport` and `ReportCase` are now generic dataclasses instead of Pydantic models. If you were serializing them using `model_dump()`, you will now need to use the `EvaluationReportAdapter` and `ReportCaseAdapter` type adapters instead.

See [#1507](https://github.com/pydantic/pydantic-ai/pull/1507) - The `ToolDefinition` `description` argument is now optional and the order of positional arguments has changed from `name, description, parameters_json_schema, ...` to `name, parameters_json_schema, description, ...` to account for this.

**v0.3.0 (2025-06-18)**

See [#1142](https://github.com/pydantic/pydantic-ai/pull/1142) — Adds support for thinking parts.

We now convert the thinking blocks (`"<think>..."</think>"`) in provider specific text parts to
Pydantic AI `ThinkingPart`s. Also, as part of this release, we made the choice to not send back the
`ThinkingPart`s to the provider - the idea is to save costs on behalf of the user. In the future, we
intend to add a setting to customize this behavior.

**v0.2.0 (2025-05-12)**

See [#1647](https://github.com/pydantic/pydantic-ai/pull/1647) — usage makes sense as part of `ModelResponse`, and could be really useful in "messages" (really a sequence of requests and response). In this PR:

- Adds `usage` to `ModelResponse` (field has a default factory of `Usage()` so it'll work to load data that doesn't have usage)
- changes the return type of `Model.request` to just `ModelResponse` instead of `tuple[ModelResponse, Usage]`

**v0.1.0 (2025-04-15)**

See [#1248](https://github.com/pydantic/pydantic-ai/pull/1248) — the attribute/parameter name `result` was renamed to `output` in many places. Hopefully all changes keep a deprecated attribute or parameter with the old name, so you should get many deprecation warnings.

See [#1484](https://github.com/pydantic/pydantic-ai/pull/1484) — `format_as_xml` was moved and made available to import from the package root, e.g. `from pydantic_ai import format_as_xml`.

## Full Changelog

<div id="display-changelog">
  For the full changelog, see <a href="https://github.com/pydantic/pydantic-ai/releases">GitHub Releases</a>.
</div>

<script>
  fetch('/changelog.html').then(r => {
    if (r.ok) {
      r.text().then(t => {
        document.getElementById('display-changelog').innerHTML = t;
      });
    }
  });
</script>

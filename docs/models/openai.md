---
description: "Use OpenAI GPT models with Pydantic AI via the Responses, Chat Completions or Decisions API, with native tools, background mode, conversations and compaction."
---

# OpenAI

To choose between OpenAI's models, compare their prices and benchmark scores in the [Pydantic AI Model Registry](https://pydantic.dev/models/list/?family=openai). See [Choosing a model](overview.md#choosing-a-model) for why not to let your coding agent choose.

## Install

To use OpenAI models or OpenAI-compatible APIs, you need to either install `pydantic-ai`, or install `pydantic-ai-slim` with the `openai` optional group:

```bash
pip/uv-add "pydantic-ai-slim[openai]"
```

## Configuration

To use OpenAI models with the OpenAI API, go to [platform.openai.com](https://platform.openai.com/) and follow your nose until you find the place to generate an API key.

!!! tip
    You can also use your [ChatGPT/Codex subscription](openai-codex.md) instead of an API key: the `openai-codex:` prefix authenticates against the Codex backend with the same OAuth flow as the official Codex CLI. To let the users of your open-source or local app use their own ChatGPT plan, use [Sign in with ChatGPT](openai-chatgpt.md).

## Environment variable

Once you have the API key, you can set it as an environment variable:

```bash
export OPENAI_API_KEY='your-api-key'
```

The bare `'openai:'` prefix resolves to [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel], which uses the modern [Responses API](https://platform.openai.com/docs/api-reference/responses).

```python
from pydantic_ai import Agent

agent = Agent('{{ openai:medium }}')
...
```

!!! tip
    For voice agents, use a GPT-Live or `gpt-realtime` model with a [realtime session](../realtime/openai.md) instead.

To pin to the legacy [Chat Completions API](https://platform.openai.com/docs/api-reference/chat) instead, use the `'openai-chat:'` prefix, which resolves to [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel].
GPT-5.4, GPT-5.6 and GPT-6 models reject tools, output tools included, on Chat Completions while reasoning is on, so `OpenAIChatModel` raises a [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError] before it sends such a request, which [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] falls back on as it would on the API's 400. GPT-5.4 reasons only when you turn reasoning on, so it takes tools by default. Use Responses whenever you need reasoning and tools together. GPT-5.4, GPT-5.6, `gpt-6-sol`, `gpt-6-luna` and `gpt-6.1-terra` also take tools on Chat Completions with reasoning off: `thinking=False` sends `reasoning_effort='none'`, although [OpenAI documents tool calling for `gpt-6.1-terra` through Responses only](https://developers.openai.com/api/docs/models/gpt-6.1-terra). `gpt-6.3-astra`, `gpt-6.2-sol`, `gpt-6.2-astra`, `gpt-6.1-sol` and `gpt-6-astra` don't accept `'none'`, so use the Responses API for tool calling with them. [`OpenAIProvider`][pydantic_ai.providers.openai.OpenAIProvider] sets [`openai_chat_function_tools_require_reasoning_off`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_chat_function_tools_require_reasoning_off] for these models, including through a custom `base_url`, as a proxy to OpenAI needs. Another server that serves these model names and accepts tools with reasoning turns it off with `openai_chat_function_tools_require_reasoning_off=False` in the model's [profile](overview.md#models-and-providers).

Or initialise the model directly with just the model name:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel

model = OpenAIResponsesModel('{{ openai:medium.name }}')
agent = Agent(model)
...
```

By default, the model uses the `OpenAIProvider` with the `base_url` set to `https://api.openai.com/v1`.

## Configure the provider

If you want to pass parameters in code to the provider, you can programmatically instantiate the
[OpenAIProvider][pydantic_ai.providers.openai.OpenAIProvider] and pass it to the model:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider

model = OpenAIResponsesModel('{{ openai:medium.name }}', provider=OpenAIProvider(api_key='your-api-key'))
agent = Agent(model)
...
```

For short-lived or rotating credentials, `api_key` also accepts an async callable that returns the key, which the OpenAI SDK calls before each request. [Batch processing](../batch.md#which-requests-share-a-batch) refuses such a client, and [Responses WebSockets](#responses-websockets) send its requests over HTTP.

## Custom OpenAI Client

`OpenAIProvider` also accepts a custom `AsyncOpenAI` client via the `openai_client` parameter, so you can customise the `organization`, `project`, `base_url` etc. as defined in the [OpenAI API docs](https://platform.openai.com/docs/api-reference).

The client retries failed requests on its own, independently of the agent's retry budgets. It defaults to `max_retries=2`, so one model request can reach the network up to three times. It honors the `x-should-retry` response header; without that header, it retries status 408, 409, 429 or 5xx, plus timeouts and connection errors, but not other 4xx responses such as 400 or 401. Set `max_retries=0` to keep the retry policy in your transport alone, or set [`ModelSettings['max_retries']`](../retries.md#setting-the-sdk-retry-count-per-request) to change the count for a model, agent or run without building the client yourself. See [Retry multiplication](../retries.md#retry-multiplication) for how the layers stack.

```python {title="custom_openai_client.py"}
from openai import AsyncOpenAI

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider

client = AsyncOpenAI(max_retries=3)
model = OpenAIResponsesModel('{{ openai:medium.name }}', provider=OpenAIProvider(openai_client=client))
agent = Agent(model)
...
```

You could also use the [`AsyncAzureOpenAI`](https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/switching-endpoints) client
to use the Azure OpenAI API. Note that the `AsyncAzureOpenAI` is a subclass of `AsyncOpenAI`.

```python
from openai import AsyncAzureOpenAI

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

client = AsyncAzureOpenAI(
    azure_endpoint='...',
    api_version='2024-07-01-preview',
    api_key='your-api-key',
)

model = OpenAIChatModel(
    '{{ openai:medium.name }}',
    provider=OpenAIProvider(openai_client=client),
)
agent = Agent(model)
...
```

For Grok deployments on Azure, see [Grok tool schemas](azure.md#grok-tool-schemas) for the `AzureProvider` route and the explicit custom-profile workaround with `OpenAIProvider`.

## Image generation

Use [`ImageGenerator`][pydantic_ai.images.ImageGenerator] with an `openai:` image model for direct generation and
reference-image editing. This uses OpenAI's Images API rather than a conversational Responses model:

```python {title="openai_image_generation.py"}
from pydantic_ai import ImageGenerator
from pydantic_ai.images.openai import OpenAIImageGenerationSettings

generator = ImageGenerator(
    'openai:gpt-image-2',
    settings=OpenAIImageGenerationSettings(
        dimensions=(1280, 720),
        openai_quality='low',
        openai_output_format='jpeg',
    ),
)
```

OpenAI accepts [`BinaryImage`][pydantic_ai.messages.BinaryImage] and
[`ImageUrl`][pydantic_ai.messages.ImageUrl] reference inputs. Its image-edit endpoint requires file content and does not
accept an [`UploadedFile`][pydantic_ai.messages.UploadedFile] provider file ID. Transparent-background support varies
by model and requires PNG or WebP output. Provider-specific settings are forwarded to OpenAI so newly supported values
are not blocked by stale client-side checks. See the [image-generation guide](../image-generation.md) for generation,
editing, geometry, and normalized settings.

GPT Image models require a verified organization on a paid usage tier: on an unverified organization every request fails
with a rate-limit error before anything generates. Complex prompts can take up to two minutes to process.

## Image input {#image-input}

`OpenAIProvider` lists JPEG, PNG, GIF and WebP as the images OpenAI models read. OpenAI's API rejects others, such as HEIC, AVIF, BMP and TIFF. An image of another type that a tool returns is [sent as a note naming it](../tools-advanced.md#tool-return-file-provenance). The list applies to `OpenAIProvider` only. If you point `OpenAIProvider(base_url=...)` at another server that reads more formats, use [`OpenAICompatibleProvider`](compatible-apis.md#other-endpoints) for it, or pass `profile=OpenAIModelProfile(supported_image_media_types=frozenset({...}))` to the model.

## Document input {#document-input}

Over Chat Completions, OpenAI takes PDF as its only document file and answers Word, Excel and PowerPoint files with an error, so `OpenAIChatModel` with `OpenAIProvider` reads PDFs and text documents, which it inlines into the prompt as text. [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel] reads Word, Excel and PowerPoint files too. A document of another type that a tool returns is [sent as a note naming it](../tools-advanced.md#tool-return-file-provenance). This applies to `OpenAIProvider` only. If you point `OpenAIProvider(base_url=...)` at another server that reads Office files, use [`OpenAICompatibleProvider`](compatible-apis.md#other-endpoints) for it, or pass `profile=OpenAIModelProfile(supported_document_media_types=frozenset({...}))` to the model.

## Structured output schemas

For ordinary, non-fine-tuned models used with [`OpenAIProvider`][pydantic_ai.providers.openai.OpenAIProvider] or
[`OpenAIChatGPTProvider`][pydantic_ai.providers.openai_chatgpt.OpenAIChatGPTProvider], which serves the same public
OpenAI API, string fields with `min_length` or `max_length` keep those bounds in strict structured outputs. Fine-tuned
`ft:` models use a conservative schema transformer because OpenAI documents additional Structured Outputs restrictions
for those models.
The strict tuple and string-bound support described here has not been verified against the Codex backend, so
[`OpenAICodexProvider`][pydantic_ai.providers.openai_codex.OpenAICodexProvider] retains its existing schema handling.

A one-item tuple such as `tuple[int]` can remain strict: its single allowed element is represented as a typed array
`items` schema. Multi-item fixed tuples such as `tuple[int, int, int, int]` still use `prefixItems`; OpenAI strict mode
does not support that tuple schema, so inferred strictness falls back to non-strict mode and explicitly strict
[`ToolOutput`][pydantic_ai.output.ToolOutput] or [`NativeOutput`][pydantic_ai.output.NativeOutput] raises a
[`UserError`][pydantic_ai.exceptions.UserError]. The same rules apply to function tool parameters in
[strict mode](../tools-advanced.md#strict-mode). To keep an exact item count in strict mode, use a bounded list:

```python
from typing import Annotated

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    coordinates: Annotated[list[int], Field(min_length=4, max_length=4)]
```

OpenAI also limits how deeply objects can nest in a strict schema and how many object properties it can have, and
rejects a strict schema over [these limits](https://developers.openai.com/api/docs/guides/structured-outputs#objects-have-limitations-on-nesting-depth-and-size).
With [`OpenAIProvider`][pydantic_ai.providers.openai.OpenAIProvider], inferred strictness falls back to non-strict mode
for a tool or output schema over them, which OpenAI accepts, and an explicit `strict=True` is sent as is.

## Model settings

You can customize model behavior using [`OpenAIResponsesModelSettings`][pydantic_ai.models.openai.OpenAIResponsesModelSettings]:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings

model = OpenAIResponsesModel('{{ openai:medium.name }}')
settings = OpenAIResponsesModelSettings(
    openai_reasoning_effort='low',
    service_tier='flex',
)
agent = Agent(model, model_settings=settings)
...
```

### Service tier

OpenAI supports controlling the [service tier](https://platform.openai.com/docs/api-reference/responses/create#responses-create-service_tier) to trade off latency and cost.
You can use the unified [`service_tier`][pydantic_ai.settings.ModelSettings.service_tier] field or the provider-specific [`openai_service_tier`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_service_tier] field. Both accept `'auto'`, `'default'`, `'flex'`, and `'priority'`, passed through unchanged. `openai_service_tier` takes precedence over the unified field when both are set.

`openai_service_tier` also accepts OpenAI's [`'fast'`](https://developers.openai.com/api/docs/guides/fast-mode), the newer name for `'priority'`, and [`'ultrafast'`](https://developers.openai.com/api/docs/guides/ultrafast-mode), which OpenAI only accepts on the Responses API, over both HTTP and WebSocket, and only on supported models.

OpenAI may serve a request on a different tier than the one requested, for example when a `'priority'` request is downgraded. The tier that actually served the request is stored in `ModelResponse.provider_details['service_tier']`, and the request's cost is calculated at that tier's prices.

### Prompt caching

OpenAI [caches prompts implicitly](https://developers.openai.com/api/docs/guides/prompt-caching#how-caching-works) for all supported models: no setting or marker is needed, and cache hits are reported through the normalized usage fields like [`cache_read_tokens`][pydantic_ai.usage.RequestUsage.cache_read_tokens]. On GPT-5.6 and later, the unified [`ModelSettings.cache`][pydantic_ai.settings.ModelSettings.cache] setting (or the [`Caching`][pydantic_ai.capabilities.Caching] capability) also configures explicit caching: `cache=True` sends `openai_prompt_cache_options={'mode': 'implicit', 'ttl': '30m'}` and turns on [`openai_cache_instructions`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_cache_instructions] (described below) so separate conversations share the cached instructions. `cache='12h'` sends `'ttl': '12h'` instead on the Responses API, the only one that accepts it; on Chat Completions it snaps to `'30m'`, as does every other retention. Setting `openai_prompt_cache_options` or `openai_cache_instructions` yourself takes precedence over the unified setting. See [Caching](../capabilities/caching.md) for the cost trade-off, Pydantic AI's prefix-stability guarantees and how to monitor cache efficiency. The unified setting works the same way with the Azure OpenAI v1 API, except that `AzureProvider` snaps `'12h'` to `'30m'`: see [Azure prompt caching](azure.md#prompt-caching).

How long a cached prefix survives depends on the [retention policy](https://developers.openai.com/api/docs/guides/prompt-caching#cache-lifetime) in effect: `in_memory` typically keeps it for 5–10 minutes of inactivity, up to an hour, while `24h` can keep it for up to a day. On models before GPT-5.6, the unified setting adds nothing to the request, and the default retention follows your organization's data-retention configuration — `24h` without zero data retention, `in_memory` with it. [`openai_prompt_cache_retention`][pydantic_ai.models.openai.OpenAIChatModelSettings.openai_prompt_cache_retention] sets it per request:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings

model = OpenAIResponsesModel('gpt-5.5')
settings = OpenAIResponsesModelSettings(openai_prompt_cache_retention='24h')
agent = Agent(model, model_settings=settings)
...
```

For GPT-5.6 and later, OpenAI deprecates `prompt_cache_retention` in favor of the `ttl` in [`openai_prompt_cache_options`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_prompt_cache_options], which sets a minimum lifetime rather than a maximum: a cached prefix remains eligible for reuse for 30 minutes (or 12 hours with `'ttl': '12h'`, on the Responses API only) after its most recent write or reuse, though OpenAI may retain it longer.

GPT-5.6 and GPT-6 models support OpenAI's [implicit and explicit prompt cache breakpoints](https://developers.openai.com/api/docs/guides/prompt-caching#choose-a-caching-mode) with both the Responses and Chat Completions APIs. OpenAI creates an implicit breakpoint by default. To control the cacheable prefix precisely, insert [`CachePoint`][pydantic_ai.messages.CachePoint] after the user content block that should end the prefix:

```python
from pydantic_ai import Agent, CachePoint
from pydantic_ai.models.openai import OpenAIResponsesModelSettings

settings = OpenAIResponsesModelSettings(
    openai_prompt_cache_key='product-docs-v1',
    openai_prompt_cache_options={'mode': 'explicit', 'ttl': '30m'},
)
agent = Agent('openai:gpt-5.6-sol', model_settings=settings)

result = agent.run_sync([
    'Long-lived reference material...',
    CachePoint(),
    'Answer using the reference material.',
])
```

A `CachePoint` that opens a user message marks the end of the previous message instead, such as the tool result before it, the same as on Anthropic and Bedrock. On the Responses API, assistant output can't carry a breakpoint, so it goes on the closest earlier input instead. One with no earlier content in the conversation raises a [`UserError`][pydantic_ai.exceptions.UserError].

To cache the instructions without the unified setting, set [`openai_cache_instructions`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_cache_instructions]:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModelSettings

settings = OpenAIResponsesModelSettings(
    openai_prompt_cache_key='support-app:kb-v1',
    openai_cache_instructions=True,
)
agent = Agent(
    'openai:gpt-5.6-sol',
    instructions='Long-lived support policies...',
    model_settings=settings,
)

result = agent.run_sync('Where is order 1234?')
```

The breakpoint is placed after the last static instruction, so dynamic [instructions](../agent.md#instructions) (from `@agent.instructions` functions or [toolsets](../toolsets.md)) stay outside the cached prefix and don't invalidate it when they change. They do invalidate the cached conversation after them, so for instructions that change mid-conversation use [`on_change='append'`](../agent.md#appending-instruction-changes), and [keep untrusted text out of instructions](../agent.md#untrusted-instruction-text). With no static instructions, it goes on the last [system prompt](../agent.md#system-prompts) instead, which is just as stable. Unlike on [Anthropic](anthropic.md#smart-instruction-caching) and [Bedrock](bedrock.md#prompt-caching), the `on_change='append'` instructions after the static ones get no breakpoint of their own: OpenAI keeps only a request's last four, so a second instruction breakpoint would push out the one after the static instructions first, which is what a new conversation reads. Leave `openai_prompt_cache_options` on its default `mode='implicit'` so OpenAI also keeps caching the growing conversation.

On the Responses API the top-level `instructions` field cannot carry a breakpoint, so the instructions are sent as leading input messages instead. Because a stored response keeps its input and replays it to the request that continues it, this has some limits:

- It only happens on requests that don't use server-side state. When [`openai_previous_response_id`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_previous_response_id] or [`openai_conversation_id`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_conversation_id] is set (as [`openai_transport='websocket'`](#responses-websockets) does by default, and even on a request that ends up resending the full history), or the input includes a provider's [compaction](../capabilities/compaction.md) item, the setting leaves the instructions where they would otherwise go (normally the top-level field) and adds no breakpoint.
- With `openai_previous_response_id='auto'`, that includes the first request, which has no response to continue yet. Otherwise its relocated instructions would be replayed next to every later request's own [instructions](../agent.md#instructions), which may belong to a different agent.
- Don't continue a response created with `openai_cache_instructions` (which `cache=True` turns on), or on `gpt-6.2-sol`, `gpt-6.2-astra` or `gpt-6.3-astra` (see below), through a concrete `openai_previous_response_id` without its `message_history`, since its stored input includes the instructions it was created with ([ways to avoid it](#referencing-earlier-responses)). With the `message_history`, the request [sends the full history](#referencing-earlier-responses) instead, because such a response has no digest, or one that records instructions this request keeps in the top-level field. It keeps the instructions in the top-level field, so on `gpt-6.2-sol`, `gpt-6.2-astra` and `gpt-6.3-astra` neither it nor the requests that continue from it read them from the cache.
- Requests that use server-side state still get OpenAI's implicit breakpoint with the default `mode='implicit'`. What they give up is a breakpoint at the end of the instructions, which lets separate conversations share the cached instructions. Agent runs send the full message history by default, so this only affects runs that opt into server-side state.

On `gpt-6.2-sol`, `gpt-6.2-astra` and `gpt-6.3-astra`, OpenAI [puts the top-level `instructions` after `input` and bills them at the uncached rate](https://developers.openai.com/api/docs/guides/prompt-caching#how-prefix-matching-works) on every request. So with no setting, the static instructions and the [`on_change='append'`](../agent.md#appending-instruction-changes) instructions go out as leading input messages, where they're cached along with the conversation, and the model reads an appended change after them. This applies on OpenAI's own API and, for `gpt-6.2-sol` and `gpt-6.2-astra`, on [Azure OpenAI](azure.md#prompt-caching), where it was measured: other providers that serve these models keep the instructions in the top-level field. Dynamic instructions that rewrite the prefix stay in the top-level field, with `openai_cache_instructions` too: the model reads them after the conversation, and a change to them leaves the cached conversation intact. That holds after an `on_change='append'` instruction has changed too, because the request keeps the leading messages and the recorded change. To keep all instructions in the top-level field, pass `profile=OpenAIModelProfile(openai_responses_stable_instructions_as_input=False)` to the model (see [`openai_responses_stable_instructions_as_input`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_stable_instructions_as_input]).

The limits above apply the same way, except with `openai_previous_response_id='auto'`, which [`openai_transport='websocket'`](#responses-websockets) also uses by default. There the request that starts the chain or resends the history sends these instructions as leading input messages, with `openai_cache_instructions` adding its breakpoint after the static ones, and a request that continues the chain leaves them out, since the stored response already holds them. Each response's [history digest](#referencing-earlier-responses) records them, so a request with different ones, such as after a handoff to another agent, resends the history with its own. A summary in a request-side [`CompactionPart`][pydantic_ai.messages.CompactionPart] goes out as user text, so the chain it starts sends the instructions as leading input messages too.

!!! note
    A change to an instruction that rewrites the prefix, after an `on_change='append'` instruction has changed, moves the latest appended values into the leading messages on two kinds of request: one sent through a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel], and one whose instructions a [`before_model_request`](../capabilities/custom.md#model-request-hooks) hook changed. On the default settings, such a request misses the cache.

Caching requires a prefix of at least 1024 tokens; shorter prefixes are not cached even when explicitly marked. With `mode='implicit'` (the default), OpenAI may write one implicit and up to three explicit breakpoints. With `mode='explicit'`, it may write up to four explicit breakpoints and no implicit breakpoint. If a request sets more breakpoints than that, OpenAI writes only the last four, and the instruction breakpoint is the earliest one in a request, so it is the first to be dropped. The TTL is request-wide, configured through [`openai_prompt_cache_options`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_prompt_cache_options]: `'30m'` (the default) or, on the Responses API only, `'12h'`. Chat Completions rejects `'12h'` with a 400. Pydantic AI ignores the generic per-marker [`CachePoint.ttl`][pydantic_ai.messages.CachePoint.ttl] value on OpenAI.

On GPT-5.6 and later, OpenAI routes requests to the cache automatically, so you don't need [`openai_prompt_cache_key`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_prompt_cache_key] to get cache hits. Requests with different keys don't reuse each other's cached prefixes, so every new key pays the cache write again. Leave the key unset so all requests share a common prefix, or set one stable key per group you want cached separately, such as a customer. Don't set a new key per request or conversation. On earlier models, a stable key helps OpenAI send requests with the same prefix to the same cache; OpenAI suggests about 15 requests per minute per key.

When OpenAI reports prompt cache writes, Pydantic AI exposes them as [`result.usage.cache_write_tokens`][pydantic_ai.usage.RunUsage.cache_write_tokens]. Cache reads are available as [`result.usage.cache_read_tokens`][pydantic_ai.usage.RunUsage.cache_read_tokens]. For GPT-5.6 and later model families, OpenAI bills cache writes at 1.25 times the uncached input token rate with the 30-minute TTL, and 2.5 times with the 12-hour TTL. `cache_write_tokens` doesn't tell the two apart, so a cost calculated from usage prices 12-hour writes at the 30-minute rate.

To help explain cache misses, Pydantic AI requests OpenAI's [prompt cache diagnostics](https://developers.openai.com/api/docs/guides/prompt-caching/diagnostics) on GPT-5.6 and later models with the Responses API on the OpenAI API itself (not Azure, OpenRouter or other OpenAI-compatible providers): each request compares itself against the most recent OpenAI response in the message history. It skips the comparison when that response is a [standalone compaction response](#message-compaction), or when a later compatible encrypted compaction came from another provider or from an endpoint that doesn't share server state with this one. The result is in the response's [`provider_details`][pydantic_ai.messages.ModelResponse.provider_details] under the `'prompt_cache_diagnostics'` key, for example `{'type': 'cache_hit'}`, or `{'type': 'cache_miss', 'reason': 'model_changed', 'cache_missed_tokens': 4175, 'comparison_reusable_tokens': 4175}` when the prefix couldn't be reused. Diagnostics are free, don't affect caching, and work with `openai_store=False`. To leave them off, set [`openai_prompt_cache_diagnostics`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_prompt_cache_diagnostics] to `False`.

### Moderation

Both the Responses and Chat Completions APIs can run [moderation](https://platform.openai.com/docs/guides/moderation) on the input and output of a request. Moderation is off by default; enable it with [`openai_moderation`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_moderation]:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings

model = OpenAIResponsesModel('{{ openai:medium.name }}')
settings = OpenAIResponsesModelSettings(
    openai_moderation={'model': 'omni-moderation-latest'}
)
agent = Agent(model, model_settings=settings)

result = agent.run_sync('Your prompt here')
moderation = (result.response.provider_details or {}).get('moderation')
```

When the response includes moderation results, they are stored under the `'moderation'` key of [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details], with `input` and `output` entries each carrying the flagged status, per-category flags, and category scores.

With [`OpenAIChatModel`](#chat-completions-api), use [`OpenAIChatModelSettings`][pydantic_ai.models.openai.OpenAIChatModelSettings] instead. The results are surfaced the same way on both the non-streaming and streaming paths, except that the Chat Completions API nests each entry one level deeper, under a `results` list.

### Safety identifier

OpenAI uses a [safety identifier](https://developers.openai.com/api/docs/guides/safety-best-practices#implement-safety-identifiers) to detect end users who may be violating its usage policies. Set it with [`openai_safety_identifier`][pydantic_ai.models.openai.OpenAIChatModelSettings.openai_safety_identifier] on both the Responses and Chat Completions APIs; nothing is sent when it is unset. Pass a hash of the end user's ID, such as their username or email address, so that no identifying information reaches OpenAI.

OpenAI is replacing the `user` field, which [`openai_user`][pydantic_ai.models.openai.OpenAIChatModelSettings.openai_user] sends, with `safety_identifier` and `prompt_cache_key`.

## Responses API features

The features below are specific to the Responses API and only available on [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel] (the default). For background on how the Responses API differs from Chat Completions, see the [OpenAI API docs](https://platform.openai.com/docs/guides/migrate-to-responses).

### Persistent reasoning

For a long task on GPT-6.3 Astra, set [`openai_reasoning_deadline`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_reasoning_deadline] to `'24h'` to use [persistent reasoning](https://developers.openai.com/api/docs/guides/persistent-reasoning). It's experimental on OpenAI's side (the `reasoning.experimental` field) and may change. The deadline replaces the reasoning effort, so it can't be combined with [`openai_reasoning_effort`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_reasoning_effort], and it overrides the unified [`thinking`](../capabilities/thinking.md) setting. Pydantic AI adds OpenAI's hosted clock tool, which needs no handler of yours.

```python {run_agent="agent"}
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings

model = OpenAIResponsesModel('gpt-6.3-astra')
settings = OpenAIResponsesModelSettings(openai_reasoning_deadline='24h', openai_background=True)
agent = Agent(model, model_settings=settings)
...
```

- **Continuing a turn:** keep `openai_reasoning_deadline` set on every continuation (the model adds the hosted `clock` tool itself), and either continue a stored response with [`openai_previous_response_id='auto'`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_previous_response_id] or keep the full message history with [`openai_store=False`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_store]. The timing items OpenAI sends are kept in each part's `provider_details['timing_item']` and sent back in order. The deadline is per turn: each new user turn starts a fresh 24 hours. Renewing it within a turn isn't supported yet ([#17878](https://github.com/pydantic/pydantic-ai/issues/17878)).
- **Long turns:** use [background mode](#background-mode): a long foreground request runs into the HTTP client's or a proxy's timeout, and time spent queued or running tools counts toward the deadline.
- **Expiry:** the response's [`finish_reason`][pydantic_ai.messages.ModelResponse.finish_reason] is `'length'` and `provider_details['finish_reason']` is `'reasoning_deadline_exceeded'`. An agent run doesn't stop at a turn that expired before any output yet ([#18195](https://github.com/pydantic/pydantic-ai/issues/18195)): it re-prompts the model and ends with [`OutputRetriesExceeded`][pydantic_ai.exceptions.OutputRetriesExceeded], and the expired response with its timing items stays in the messages [`capture_run_messages`][pydantic_ai.capture_run_messages] returns.

### Reasoning mode

The GPT-5.6 and GPT-6 families, except `gpt-6.3-astra`, can use OpenAI's [`standard` and `pro` reasoning modes](https://developers.openai.com/api/docs/guides/reasoning#reasoning-mode). `standard` is the default; `pro` performs more model work to improve reliability on difficult tasks, at the cost of higher latency and token usage. The mode is independent of the reasoning effort: any combination of mode and effort is valid, and the unified [`thinking`](../capabilities/thinking.md) setting only ever influences the effort, so `pro` is used only when you set it explicitly.

Configure the mode with [`openai_reasoning_mode`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_reasoning_mode]; there is no separate `pro` model to select:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings

model = OpenAIResponsesModel('gpt-5.6-sol')
settings = OpenAIResponsesModelSettings(openai_reasoning_mode='pro')
agent = Agent(model, model_settings=settings)
...
```

The setting is ignored on models that don't support reasoning mode, per [`OpenAIModelProfile.openai_responses_supports_reasoning_mode`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_supports_reasoning_mode].

### Reasoning context

Reasoning models can use OpenAI's [reasoning context](https://developers.openai.com/api/docs/guides/reasoning#preserve-reasoning-across-calls) to control which prior-turn reasoning items are available to the model when sampling. `auto` defers to the model's own default (OpenAI treats it exactly like not sending the field), `current_turn` makes only the active turn's reasoning available, and `all_turns` renders compatible reasoning items from earlier turns into the next sample. `all_turns` requires access to earlier response items via [`previous_response_id`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_previous_response_id], a conversation, or replayed history; on a first request it behaves like `current_turn`.

Pydantic AI sends `all_turns` by default on models that support it, so that earlier-turn reasoning stays available without opting in — consistent with how prior thinking is sent back to other models. This renders earlier reasoning into each follow-up sample, which costs additional input tokens; set `auto` explicitly to defer to OpenAI's own per-model default, or `current_turn` to keep earlier turns out of the sample.

Configure the context with [`openai_reasoning_context`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_reasoning_context]:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings

model = OpenAIResponsesModel('gpt-5.6-sol')
settings = OpenAIResponsesModelSettings(openai_reasoning_context='all_turns')
agent = Agent(model, model_settings=settings)
...
```

`auto` and `current_turn` are sent to any model that supports reasoning. `all_turns` is sent only to models whose profile sets [`OpenAIModelProfile.openai_responses_supports_reasoning_context`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_supports_reasoning_context] (currently the GPT-5.4, GPT-5.5, GPT-5.6, and GPT-6 families); on other models it is ignored.

### Reasoning after history edits {#reasoning-after-history-edits}

On newer OpenAI models, the Responses API [drops replayed reasoning items](https://developers.openai.com/api/docs/guides/keep-prefix-unchanged) that follow a change to the earlier conversation, so the model may have to redo that reasoning. In testing, `gpt-6.2-sol` did this, and reasoning was also dropped after some model switches. When the API reports a drop, Pydantic AI puts the report in the response's [`provider_details`][pydantic_ai.messages.ModelResponse.provider_details] under `'input_transformations'`, as OpenAI returns it, such as `[{'id': 'rs_…', 'action': 'removed', 'reason': 'prefix_mismatch', 'type': 'reasoning'}]`. With [instrumentation](../logfire.md) on, it also adds the report to the model request's span as an `openai.input_transformations` event.

What happened to earlier reasoning in testing:

- **History edits:** [history processors](../message-history.md#processing-message-history) and [Pydantic AI Harness compaction](../harness/compaction.md) strategies that edit or drop earlier messages, such as clearing old tool results or dropping the oldest messages, dropped the reasoning after the edit. [OpenAI's own compaction](#message-compaction) [keeps it](https://developers.openai.com/api/docs/guides/keep-prefix-unchanged). To shorten a large tool result, shorten it before it's first sent.
- **Tool changes:** removing a tool between requests, or changing [`tool_choice`][pydantic_ai.settings.ModelSettings.tool_choice] between requests, including narrowing it to a subset of the tools, dropped the reasoning after the change. Tools added partway through a run kept it.
- **Model switches:** switching from `gpt-6.2-astra` to `gpt-6.2-sol`, or from `gpt-6.2-sol` to `gpt-6.1-sol`, dropped every earlier reasoning item, with `'reason': 'model_mismatch'`. Switching from `gpt-6.2-sol` to `gpt-6.2-astra` kept it. A [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] or a run-level `model=` that makes such a switch continues without that reasoning.
- **Cut-off streams:** OpenAI answered a request with a 404 when it sent back an unfinished reasoning item. Even with storage on (the default), OpenAI doesn't store a response whose HTTP stream drops, is cancelled, or ends without OpenAI reporting that the response finished, while the model is reasoning. Pydantic AI sends the part of the reasoning summary it received as text in the model's thinking tags instead. [`OpenAIProvider`][pydantic_ai.providers.openai.OpenAIProvider] sets [`openai_responses_rejects_cut_off_reasoning`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_rejects_cut_off_reasoning] for this, including through a custom `base_url`, as a proxy to OpenAI needs, but not for an Azure OpenAI client. Another server that accepts the unfinished item turns it off with `openai_responses_rejects_cut_off_reasoning=False` in the model's [profile](overview.md#models-and-providers).

### Native tools

The Responses API has native tools that you can use instead of building your own:

- [Web search](https://platform.openai.com/docs/guides/tools-web-search): allow models to search the web for the latest information before generating a response.
- [Code interpreter](https://platform.openai.com/docs/guides/tools-code-interpreter): allow models to write and run Python code in a sandboxed environment before generating a response.
- [Image generation](https://platform.openai.com/docs/guides/tools-image-generation): allow models to generate images based on a text prompt.
- [File search](https://platform.openai.com/docs/guides/tools-file-search): allow models to search your files for relevant information before generating a response.
- [Computer use](https://platform.openai.com/docs/guides/tools-computer-use): allow models to use a computer to perform tasks on your behalf.

Web search, Code interpreter, Image generation, and File search are natively supported through the [Native tools](../native-tools.md) feature.

#### Computer use {#computer-use}

To let a model use a computer, add the Pydantic AI Harness [`ComputerUse`](../harness/computer-use.md) capability. On
`OpenAIResponsesModel` with `OpenAIProvider` or `BedrockMantleProvider`, these models get OpenAI's own computer tool:

- GPT-5.4, except GPT-5.4 nano
- GPT-5.5
- GPT-5.6
- GPT-6

Other models and providers, including Azure, and any model with `ComputerUse(native=False)`, get a regular function
tool. OpenAI's tool can't zoom, triple-click, hold a key down, press or release a mouse button on its own, or read the
pointer position; the function tool can.

Pydantic AI picks the tool by provider class, not by the server it calls. If `OpenAIProvider(base_url=...)` points at
a server without the computer tool, remove it in the model's `profile=` argument:
`profile=lambda p: {**p, 'supported_native_tools': p['supported_native_tools'] - {ComputerTool}}`. Use
`| {ComputerTool}` instead to send it through another provider whose server supports it. Setting it in the provider's
profile has no effect.

#### Referencing earlier responses

The Responses API supports referencing earlier model responses in a new request using a `previous_response_id` parameter, to ensure the full [conversation state](https://platform.openai.com/docs/guides/conversation-state?api-mode=responses#passing-context-from-the-previous-response) including [reasoning items](https://platform.openai.com/docs/guides/reasoning#keeping-reasoning-items-in-context) is kept in context without having to resend it. This is available through the [`openai_previous_response_id`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_previous_response_id] field in
[`OpenAIResponsesModelSettings`][pydantic_ai.models.openai.OpenAIResponsesModelSettings].

When the field is set to `'auto'`, Pydantic AI automatically selects the most recent `provider_response_id` from the message history and omits messages that came before it, letting the OpenAI API reconstruct them from server-side state. The same chaining is applied inside a run across tool-call continuations and retries, so OpenAI never sees duplicate copies of the same messages.

A response is only continued from while it and the messages before it are unchanged. Each response created with the setting, or with [`openai_transport='websocket'`](#responses-websockets), records a digest of its parts and the history it was created from as [`ModelResponse.history_digest`][pydantic_ai.messages.ModelResponse.history_digest]. If the response or those messages have changed since, because a [history processor](../message-history.md#processing-message-history), [compaction](../capabilities/compaction.md) or your own code redacted, trimmed or rewrote them, the request sends the full history instead, so the model sees the change rather than the server's copy. A response without a digest, created without either setting or before digests were recorded, is treated the same way: the next request sends the full history, which adds no extra tokens, and records a digest that later requests can continue from. On `gpt-6.2-sol`, `gpt-6.2-astra` and `gpt-6.3-astra`, the digest also records the static and `on_change='append'` instructions an `'auto'` chain [sends as leading input messages](#prompt-caching), so a request with different ones sends the full history too.

!!! note "Clear the ID when you edit a response's text"
    The Responses API uses its stored copy of an item sent with its ID and ignores the text sent alongside, so a [history processor](../message-history.md#processing-message-history) that changes a [`TextPart`][pydantic_ai.messages.TextPart]'s `content` needs to set its [`id`][pydantic_ai.messages.TextPart.id] to `None` too. This applies whether or not you use `openai_previous_response_id`.

!!! warning "Redacting stored history"
    The digest is a plain SHA-256 by default, so anyone holding the stored history can use it to test guesses at content redacted from that history after it was sent, such as a PIN or an account number. If you redact history after the fact, pass a secret as the `history_digest_key` argument to [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel] to make it an HMAC.

    Clearing `history_digest` also works: a response without one isn't continued from, and the full history is sent instead. Either way, clear the [`id`][pydantic_ai.messages.TextPart.id] of each part you redact, or OpenAI uses its stored copy of it.

Every model continuing the same conversations needs the same `history_digest_key`, including workers under [durable execution](../durable_execution/overview.md); a response recorded with a different key, or none, is resent rather than continued from. Computing the digest serializes the history on each request, which costs local work proportional to the conversation's length.

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings

model = OpenAIResponsesModel('{{ openai:medium.name }}')
agent = Agent(model=model)

model_settings = OpenAIResponsesModelSettings(openai_previous_response_id='auto')

result1 = agent.run_sync('Tell me a joke.', model_settings=model_settings)
print(result1.output)
#> Did you hear about the toothpaste scandal? They called it Colgate.

result2 = agent.run_sync(
    'Explain?',
    message_history=result1.all_messages(),
    model_settings=model_settings
)
print(result2.output)
#> This is an excellent joke invented by Samuel Colvin, it needs no explanation.
```

Pass the whole conversation, as [`all_messages()`][pydantic_ai.agent.AgentRunResult.all_messages] does, even though only the messages after the latest response are sent. A history missing its earlier messages, such as [`new_messages()`][pydantic_ai.agent.AgentRunResult.new_messages] from a later turn, looks the same as one that compaction or a history processor trimmed. So it counts as changed and is sent as it is, without `previous_response_id`: the model doesn't see what was left out, and nothing raises an error.

If a response's stream was cancelled or raised an error before OpenAI reported that it finished, OpenAI may refuse the next request that continues from it. Pydantic AI then sends that request once more without continuing from any such response: it continues from the latest earlier response it can, if there is one, and sends what came after as input. If the resend is refused too, the original refusal is raised. This applies only to `openai_previous_response_id='auto'`, not to [WebSocket](#responses-websockets) or background responses. [`OpenAIProvider`][pydantic_ai.providers.openai.OpenAIProvider] sets [`openai_responses_rejects_cut_off_previous_response`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_rejects_cut_off_previous_response] for this, including through a custom `base_url`, but not for an Azure OpenAI client. The [Codex](openai-codex.md) and [ChatGPT](openai-chatgpt.md) providers, Muse models reached through `OpenAIProvider`, and other providers raise the refusal. With a concrete response ID, and when counting tokens, [compacting messages](#message-compaction) or running a batch, the refusal is raised. Over an open WebSocket it is raised too, except that with `'auto'`, `previous_response_not_found` is handled as described next.

OpenAI [keeps a stored response for a limited time](https://developers.openai.com/api/docs/guides/conversation-state), and a response can also be deleted. If OpenAI answers `previous_response_not_found`, then with `openai_previous_response_id='auto'` Pydantic AI sends the request once more, with the whole history you passed, no `previous_response_id` and no image generation calls, which OpenAI looks up by ID. Over HTTP, a response cut off as described above is handled as described there instead, so the error is raised if the earlier response is gone too. This also applies over a [WebSocket](#responses-websockets). It follows the [`openai_responses_stored_items_expire`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_stored_items_expire] profile setting, which `OpenAIProvider` sets on the same models as the one above. If the resend is refused too, the original error is raised. With a concrete response ID, and when counting tokens, compacting messages or running a batch, the error is raised.

A generated image is looked up by ID too, so a later request can fail once the response that made it is gone, whatever the continuation setting. If OpenAI answers 404 naming an image generation call the request sent, Pydantic AI sends the request once more without image generation calls, under the same profile setting. The model then no longer sees those images. Your history isn't changed, so every later request that still holds the image is sent twice. If the resend is refused too, the original error is raised. With an OpenAI conversation, and when counting tokens, compacting messages or running a batch, the error is raised. None of the three resends described above (after a cut-off response, with the whole history, and without image generation calls) happens when [`extra_body`][pydantic_ai.settings.ModelSettings.extra_body] sets `previous_response_id`, `input` or `conversation`: the error is raised.

As an alternative to passing `message_history`, you can pass a concrete `provider_response_id` from an earlier run as the seed. Pydantic AI uses the seed for the first request in the new run, then automatically chains to the response returned for that request on any subsequent in-run calls — so the chain still extends correctly if the run includes tool-call continuations or retries.

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings

model = OpenAIResponsesModel('{{ openai:medium.name }}')
agent = Agent(model=model)

result = agent.run_sync('The secret is 1234')
response_id = result.response.provider_response_id
assert response_id is not None
model_settings = OpenAIResponsesModelSettings(openai_previous_response_id=response_id)
result = agent.run_sync('What is the secret code?', model_settings=model_settings)
print(result.output)
#> 1234
```

On `gpt-6.2-sol`, `gpt-6.2-astra` and `gpt-6.3-astra`, a response created without server-side state, or with `'auto'`, [stores its static and `on_change='append'` instructions in its input](#prompt-caching), so a seed without `message_history` sends them again: twice for the same agent, and the previous agent's for a different one. To avoid that, pass the `message_history` with the seed, continue with `openai_previous_response_id='auto'` and the `message_history` instead of a concrete seed, or pass `profile=OpenAIModelProfile(openai_responses_stable_instructions_as_input=False)` to the model.

An encrypted [`CompactionPart`][pydantic_ai.messages.CompactionPart] ends the response-ID chain, even with a concrete seed, when it was produced by [another compatible provider](#message-compaction) (such as the [Codex backend](openai-codex.md#continuing-on-the-openai-api)) or by an endpoint that doesn't share server state with this one. The next request sends the compaction item and later messages instead of continuing the older stored response. Inline compactions from an endpoint that shares server state remain chainable.

Don't continue, through `openai_previous_response_id`, a response from a model before GPT-5.6 whose request named a revealed tool in [`tool_choice`][pydantic_ai.settings.ModelSettings.tool_choice]: that request declares the tool in `tools` instead of its `additional_tools` item (see [Tool Choice](../tools-advanced.md#tool-choice)), so the tool isn't in the response's stored input.

!!! note
    Referencing a response requires it to have been stored. OpenAI stores responses by default; if you've disabled storage via [`openai_store=False`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_store] or your organization has Zero Data Retention enabled, chaining is unavailable over HTTP and the full message history must be sent on every request. On a [Responses WebSocket](#responses-websockets), a request can continue from the latest response on its lane without storage.

#### Using durable conversations

OpenAI's [Conversations API](https://platform.openai.com/docs/guides/conversation-state?api-mode=responses#using-the-conversations-api) works with the Responses API to persist conversation state in a durable conversation object. If you already have an OpenAI conversation ID, pass it with [`openai_conversation_id`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_conversation_id]:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings

model = OpenAIResponsesModel('{{ openai:medium.name }}')
agent = Agent(model=model)

model_settings = OpenAIResponsesModelSettings(openai_conversation_id='conv_...')
result = agent.run_sync('What did we discuss last time?', model_settings=model_settings)
print(result.output)
#> We planned the Q3 launch and agreed to ship the beta first.
```

When a response belongs to a conversation, Pydantic AI stores the returned ID in `ModelResponse.provider_details['conversation_id']`. Setting `openai_conversation_id='auto'` uses the most recent same-provider conversation ID from the message history and sends only the new input items after that response. OpenAI keeps the conversation itself, so it can't be rewritten from the client: changes to the messages before that response, by a [history processor](../message-history.md#processing-message-history) or [compaction](../capabilities/compaction.md) for instance, don't reach the model. Unlike [`openai_previous_response_id`](#referencing-earlier-responses), which falls back to sending the full history, there is no conversation to fall back to without duplicating its items. The same goes for a [state](../capabilities/custom.md#state) key with `on_change='rewrite'`: an earlier statement OpenAI has stored stays in the conversation, and a withdrawn key isn't withdrawn there, so use `on_change='append'` with a conversation.

OpenAI adds a response to its conversation only once the response completes. If a response's stream drops, is cancelled, or ends before OpenAI reports that the response finished, the next request first lists the conversation's newest 100 items and looks for the response's output items there, to check whether OpenAI completed that response anyway. If they're found, only the input after that response is sent. If the listed items are the whole conversation and none of them is the response's, the response is sent again, with the messages since the last response the conversation holds, so a tool call it made reaches the conversation together with its result.

The check can't tell when the response has no output items to look up, or when the conversation has more than 100 items and the newest 100 include none of the response's. Then:

- A response whose stream dropped or was cancelled is sent again.
- A response whose stream ended before OpenAI reported that it finished is taken as held, and only the input after it is sent.

OpenAI can also complete a cut-off response with more function calls than Pydantic AI received, and then refuse the conversation's requests until each call has an output. When a request is refused with a 400 after a response whose stream was cancelled or raised an error, Pydantic AI lists the conversation's newest 100 items, retrieves that response, adds an output reporting an interruption for each of its calls that is still waiting, and sends the request once more. It uses the retrieved response only if that belongs to the same conversation. If there's none to add, or the lookup, the retrieval or the second request fails, the original refusal is raised. Once OpenAI accepts the second request, its errors are handled like any other request's. A request whose `extra_body` sets `conversation` or `input` isn't sent again. This follows the [`openai_responses_rejects_cut_off_previous_response`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_rejects_cut_off_previous_response] profile setting, and doesn't apply to [WebSocket](#responses-websockets) or background responses. Once OpenAI accepts the second request, a [`FallbackModel`](overview.md#fallback-model) sees its outcome.

When message-level [`conversation_id`][pydantic_ai.messages.ModelResponse.conversation_id] values are available, `auto` only reuses an OpenAI conversation from the current Pydantic AI conversation; pass a concrete OpenAI conversation ID to reuse one explicitly:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings

model = OpenAIResponsesModel('{{ openai:medium.name }}')
agent = Agent(model=model)

model_settings = OpenAIResponsesModelSettings(openai_conversation_id='conv_...')
result = agent.run_sync('What did we discuss last time?', model_settings=model_settings)

follow_up_settings = OpenAIResponsesModelSettings(openai_conversation_id='auto')
result2 = agent.run_sync(
    'Summarize the next step.',
    message_history=result.new_messages(),
    model_settings=follow_up_settings,
)
print(result2.output)
#> Ship the beta to the first ten customers.
```

Pydantic AI does not create OpenAI conversations for you. Use the OpenAI client to create the conversation, then pass its ID to `openai_conversation_id`. The `conversation` and `previous_response_id` parameters are mutually exclusive in the OpenAI API, so `openai_conversation_id` cannot be combined with [`openai_previous_response_id`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_previous_response_id].

#### Message Compaction

The Responses API supports [compacting message history](https://developers.openai.com/api/docs/guides/compaction) to reduce token usage in long conversations. Compaction produces an encrypted summary that replaces older messages while preserving context.

The easiest way to enable compaction is with the [`OpenAICompaction`][pydantic_ai.models.openai.OpenAICompaction] capability:

```python {title="openai_compaction.py"}
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAICompaction

agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    capabilities=[OpenAICompaction()],
)
```

By default, `OpenAICompaction` runs in **stateful mode**: it configures OpenAI's server-side auto-compaction via the `context_management` field on the regular `/responses` request, and OpenAI triggers compaction whenever the input token count crosses a threshold it manages for you. This mode is compatible with [`openai_previous_response_id='auto'`](#referencing-earlier-responses) and [`openai_conversation_id`](#using-durable-conversations).

After compaction, subsequent requests send only the compacted window, from the latest compaction item onward. The Responses API processes and bills replayed items that precede a compaction item, so omitting them keeps the compacted context from growing again. That includes a compaction item from the [Codex backend](openai-codex.md#continuing-on-the-openai-api) or the Pydantic AI Gateway, which share OpenAI's encryption keys, but not one from Azure OpenAI, which has its own: see [Sending history to another provider](../message-history.md#sending-history-to-another-provider).

To override the threshold, pass [`token_threshold`][pydantic_ai.models.openai.OpenAICompaction]:

```python {title="openai_compaction_token_threshold.py"}
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAICompaction

agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    capabilities=[OpenAICompaction(token_threshold=100_000)],
)
```

As an alternative, `OpenAICompaction` supports a **stateless mode** (`stateless=True`) that calls the stateless `/responses/compact` endpoint when your trigger condition is met. Use this in [ZDR](https://openai.com/enterprise-privacy/) environments where OpenAI must not retain conversation data, when using [`openai_store=False`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_store], when you need explicit out-of-band control over when compaction runs, or when the per-request cost of stateful mode matters. Stateful mode sends `context_management` on every `/responses` request, not only once the conversation nears the threshold; in our measurements, that added roughly 50 ms of server processing time per request, and setting `token_threshold` didn't reduce it. Stateless mode sends no `context_management`, and instead makes a separate `/responses/compact` request before the model request whenever its trigger fires. Stateless mode requires you to specify either a [`message_count_threshold`][pydantic_ai.models.openai.OpenAICompaction] or a custom `trigger` callable:

```python {title="openai_compaction_stateless.py"}
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAICompaction

agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    capabilities=[OpenAICompaction(message_count_threshold=20)],
)
```

The mode is inferred from which parameters you pass: supplying `message_count_threshold` or `trigger` implies stateless mode, otherwise stateful mode is used. You can also pass `stateless=True` or `stateless=False` explicitly. Mixing parameters from different modes raises [`UserError`][pydantic_ai.exceptions.UserError].

Stateless mode [requests compaction](../capabilities/compaction.md#the-compaction-hook) when the trigger is met, and serves it like [`NativeCompaction`][pydantic_ai.capabilities.NativeCompaction], on any `OpenAIResponsesModel` whatever its [`supports_compaction_on_demand`][pydantic_ai.profiles.ModelProfile.supports_compaction_on_demand] profile flag says, so it also serves compaction other capabilities request, emits the [compaction events](../capabilities/compaction.md#compaction-events), and under [`ModelFallback`](../capabilities/model-fallback.md) is redone for the model that serves the request. To compact on demand with any model that supports it, Anthropic's included, use [`NativeCompaction`](../capabilities/compaction.md#compacting-on-demand) with [`CompactionThreshold`](../capabilities/compaction.md#compacting-past-a-size-threshold) or a trigger of your own, or `compact=` on the run method to [compact before a run's first request](../capabilities/compaction.md#requesting-compaction). On OpenAI, `NativeCompaction` leaves a request with a focus to the next capability by default, as the compaction request's `instructions` replace the agent's and lose the cached prefix.

!!! tip
    Stateful compaction pairs especially well with [`openai_previous_response_id='auto'`](#referencing-earlier-responses) or [`openai_conversation_id`](#using-durable-conversations). Both rely on OpenAI's server-side conversation state, so OpenAI can use a previously compacted context as the starting point for the next turn without you having to resend it.

For lower-level use cases, you can call [`compact_messages`][pydantic_ai.models.openai.OpenAIResponsesModel.compact_messages] directly on the model. Its `instructions` replace the agent's instructions for the compaction request.

### Text phases

Models that support it label each assistant message with a `phase`: `commentary` for the preamble the model writes while it works, and `final_answer` for the answer itself. Pydantic AI surfaces it as `'phase'` in [`TextPart.provider_details`][pydantic_ai.messages.TextPart.provider_details], and on models known to accept the field it also sends it back on the next request so the model keeps the distinction across turns.

When [streaming](../agent.md#streaming-all-events), the phase is set on the [`PartStartEvent`][pydantic_ai.messages.PartStartEvent] that opens each text part (including its first content chunk), so you can route commentary and the final answer differently as they're generated. Prefer [`run_stream_events`][pydantic_ai.agent.AbstractAgent.run_stream_events] for this: [`run_stream`][pydantic_ai.agent.AbstractAgent.run_stream] treats the first text part as the final output, which is often `commentary` on models that emit a preamble.

```python {title="openai_phase.py"}
from pydantic_ai import Agent, PartDeltaEvent, PartStartEvent, TextPart, TextPartDelta

agent = Agent('openai:gpt-5.5')


async def main():
    final_answer_indexes: set[int] = set()
    async with agent.run_stream_events('What is the capital of France?') as events:
        async for event in events:
            if isinstance(event, PartStartEvent):
                # Indexes are scoped to a single model response and start over on the
                # next one, so a new part at an index supersedes what was there before.
                final_answer_indexes.discard(event.index)
                if isinstance(event.part, TextPart):
                    phase = (event.part.provider_details or {}).get('phase')
                    if phase == 'final_answer':
                        final_answer_indexes.add(event.index)
                        print(event.part.content)
            elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                if event.index in final_answer_indexes:
                    print(event.delta.content_delta)
```

_(To run this example, ensure `asyncio` is imported and add `asyncio.run(main())`; no other changes are needed.)_

A `'phase'` key appears in `provider_details` whenever the model labels its output, but it is only sent back on models that [`OpenAIModelProfile.openai_supports_phase`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_supports_phase] marks as accepting it. On every other model the label is surfaced to you and dropped from follow-up requests.

### Background mode

For long-running requests, such as large reasoning or tool-heavy jobs that may exceed the practical duration of a synchronous request, OpenAI's Responses API offers a [background mode](https://platform.openai.com/docs/guides/background) that runs the request server-side and lets you retrieve the result once it's ready. Enable it with [`openai_background`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_background]:

```python {title="openai_background.py"}
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings

model = OpenAIResponsesModel('{{ openai:medium.name }}')
settings = OpenAIResponsesModelSettings(openai_background=True)
agent = Agent(model, model_settings=settings)
...
```

When the response comes back still pending (`'queued'` or `'in_progress'`), Pydantic AI continues it to completion transparently, so you don't need to do anything. This works for both [`agent.run`][pydantic_ai.agent.AbstractAgent.run] and [`agent.run_stream`][pydantic_ai.agent.AbstractAgent.run_stream], and the result is stitched into a single [`ModelResponse`][pydantic_ai.messages.ModelResponse] — when streaming, live token activity is surfaced as it's generated and arrives as one continuous stream.

Because the request is queued server-side, the time to the first token is higher than for a synchronous request. While a background response is still pending, Pydantic AI polls for completion at a fixed interval.

A background response that Pydantic AI polls for carries no encrypted reasoning (a streamed one does). If any of its reasoning has no summary either, Pydantic AI sends that reasoning back by its ID for 5 minutes after the response completed, because OpenAI requires that while it stores the response. OpenAI [documents](https://developers.openai.com/api/docs/guides/your-data) storing background responses for roughly 10 minutes unless `store=true` is set. After 5 minutes, the response goes back without item IDs and without that reasoning:

- Web search calls are still sent.
- A code interpreter call is sent as a function call with its code and status, but not its output.
- File search, image generation, and MCP calls are left out, because Pydantic AI can only send them back by ID.

The limit is the same with [`openai_store=True`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_store], because the message history doesn't record that setting. All of this applies to models that use `OpenAIProvider`, not to Azure. To turn it off for another server behind `OpenAIProvider(base_url=...)`, set [`openai_responses_background_items_expire`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_background_items_expire] to `False` in the profile: `profile=OpenAIModelProfile(openai_responses_background_items_expire=False)`. The empty reasoning item is then dropped and the response's other items always go back by their IDs, which OpenAI rejects, so only do this for a server that accepts it.

If all of a polled response's reasoning has a summary, the reasoning always goes back by its ID, so resuming the conversation after OpenAI has dropped the response fails with a 404. To send every response without item IDs instead, set [`openai_send_reasoning_ids=False`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_send_reasoning_ids].

To end the run instead of waiting, add [`PendingModelResponse`][pydantic_ai.output.PendingModelResponse] to the agent's `output_type`: the run then ends with a `PendingModelResponse` as soon as the background response is queued (when streaming, the response streams until it's finished, unless the stream drops before then), and running the agent again with the run's message history checks on the same background response. See [Ending a run while it waits](../batch.md#ending-a-run-while-it-waits).

!!! note
    A message history that ends in a pending response (its final [`ModelResponse.state`][pydantic_ai.messages.ModelResponse.state] is `'suspended'`) resumes the same background response rather than starting a new one. Resuming after the provider's retention window raises [`SuspendedResponseExpired`][pydantic_ai.exceptions.SuspendedResponseExpired], or, with a [retrying transport](../retries.md#a-retrying-client) whose `validate_response` rejects the 404, a [`ModelNotFoundError`][pydantic_ai.exceptions.ModelNotFoundError], so that a [fallback model](../retries.md#model-fallback-is-not-a-retry) moves on. Abandoning or cancelling a run that's waiting cancels the server-side background job.

## Batch API

`OpenAIResponsesModel` supports [batch processing](../batch.md) through OpenAI's
[Batch API](https://platform.openai.com/docs/guides/batch), which charges 50% of the standard price. A batch
targets one model and holds up to 50,000 requests, in an input file of up to 200 MB. When the process that submitted
a batch collects its results, it deletes the input file. A batch collected from another process, for example from a
stored [`PendingModelResponse`](../batch.md#ending-a-run-while-it-waits) history, leaves the file for OpenAI to delete
after 30 days, since only the process that uploaded it knows it's safe to delete. Like requests on their own,
batched responses are stored unless you set `openai_store=False`, so they can be continued with
`openai_previous_response_id`.

The Batch API is OpenAI's own: `OpenAIChatModel`, Azure OpenAI, and providers with a class of their own that implement
the Responses API, like [OpenRouter](openrouter.md), don't use it by default. It isn't available through the
[Pydantic AI Gateway](../gateway.md) yet: use `OpenAIProvider` with an OpenAI API key instead. Whether a model uses it is decided by the
[`openai_supports_batch_api`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_supports_batch_api] profile flag,
which `OpenAIProvider` sets, also when you give it the `base_url` of an
[OpenAI-compatible endpoint](compatible-apis.md#other-endpoints). For a provider that also serves the Batch API's
`/v1/files` and `/v1/batches` endpoints for `/v1/responses` requests, set the flag in the model's
[profile](compatible-apis.md#model-profile), as in `profile=OpenAIModelProfile(openai_supports_batch_api=True)`, or set
it to `False` for an endpoint that doesn't serve them.

Batch requests can't use [background mode](#background-mode), which raises a
[`UserError`][pydantic_ai.exceptions.UserError] when the request is made, and per-request `timeout` and
`extra_headers` are unsupported: configure them on the client instead. A streamed run gets the batch result's events
all at once when it arrives.

## Responses WebSockets

A run that makes many requests, such as one with a tool loop, can send them over one [Responses WebSocket](https://developers.openai.com/api/docs/guides/websocket-mode) instead of a new HTTP request each time. Install the OpenAI WebSocket dependencies:

```bash
pip/uv-add "pydantic-ai-slim[openai-realtime]"
```

Then set [`openai_transport='websocket'`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_transport] on the model, the agent or a run. Other models ignore the setting, so code that takes a model string from configuration doesn't change:

```python {gateway_toggle="skip"}
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModelSettings

agent = Agent(
    '{{ openai:medium }}',  # or a model string from configuration
    model_settings=OpenAIResponsesModelSettings(openai_transport='websocket'),
)

result = agent.run_sync('Triage the open tickets.')
```

Each run opens a socket on its first request that can use one and closes it when the run ends. Requests in WebSocket mode, including HTTP overflow, default [`openai_previous_response_id`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_previous_response_id] to `'auto'`, unless you set it or [`openai_conversation_id`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_conversation_id]. These defaults and response-history metadata also apply when the model can only use HTTP. When the earlier response is stored or still cached on the request's lane, the request sends only the messages after it; otherwise it replays the retained history. That is where the socket saves time: in a run that makes many tool calls, each tool result goes out on the open socket without the conversation before it. A run that makes a single request pays for the handshake and gains nothing.

To keep one socket for back-to-back runs, or for the lifetime of an app, enter the agent or the model. The socket closes once the last run or context using it ends:

```python {gateway_toggle="skip"}
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModelSettings

agent = Agent('{{ openai:medium }}', model_settings=OpenAIResponsesModelSettings(openai_transport='websocket'))


async def main():
    async with agent:  # or `async with model:`
        result = await agent.run('Triage the open tickets.')
        await agent.run('Draft the replies.', message_history=result.all_messages())
```

The socket belongs to the [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel] instance on one event loop. Runs on that instance and loop share it: concurrent runs, a run in another agent you pass the same model instance to, and a nested run that a tool starts on the parent run's [`ctx.model`][pydantic_ai.tools.RunContext.model]. Another event loop gets its own socket, capacity limit, and cleanup. Agents constructed separately from the same model string have separate model instances.

- Concurrent requests run on separate [`stream_id` lanes](https://developers.openai.com/api/docs/guides/websocket-mode) of the socket. A request continues on the lane that holds its previous response, and one without earlier messages starts a new conversation on a free lane. OpenAI runs up to 16 responses at once on a socket and accepts 32 named lanes; past 32, a request reuses the least recently used free lane, and the conversation that lane cached replays its history on its next request.
- A request that finds no free lane, or the 16 responses already running, goes over HTTP instead of waiting.
- Lanes run by default only when the SDK client's WebSocket host is `api.openai.com`. On any other host, including xAI or Azure's `/openai/v1` endpoint reached through [`OpenAIProvider`][pydantic_ai.providers.openai.OpenAIProvider], and a proxy in front of OpenAI, the socket runs one request at a time and sends the others over HTTP. For a host that supports lanes, set [`openai_responses_supports_websocket_stream_id`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_supports_websocket_stream_id] to `True` with `profile=OpenAIModelProfile(openai_responses_supports_websocket_stream_id=True)` on [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel]; `False` turns lanes off on OpenAI's host.
- A provider error, a failed or incomplete response, or a stream closed early ends only that request; the socket stays open. A transport failure during a request closes the socket and raises [`ModelConnectionError`][pydantic_ai.exceptions.ModelConnectionError], as over HTTP, so [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] can take over (see [Model Fallback](../capabilities/model-fallback.md)). The request after it opens a new socket. Pydantic AI doesn't resend a request after a disconnect, since the provider may have acted on it.
- OpenAI closes a socket after 60 minutes. Ten minutes before that, new requests open a new socket, and the old one closes once its responses finish. If the server closed the socket while it was idle, the request hadn't been sent, so it moves to a new socket once. If that replacement also closes before sending, the request uses HTTP without another socket retry.

In WebSocket mode, these requests use HTTP instead. The warning column refers to [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning]:

| When a request uses HTTP | Warns? |
| --- | --- |
| No agent run, `async with agent:` or `async with model:` keeps a socket open, as with a direct [`model.request()`][pydantic_ai.models.Model.request]. | No |
| A [durable execution](../durable_execution/overview.md) activity, step or task has no explicit model or agent context that outlives the unit on its event loop. See [worker-owned Temporal connections](../harness/temporal.md#responses-websocket-connections). | No |
| The request uses [background mode](#background-mode) or resumes a suspended response. | No |
| No lane is free, or 16 responses are already running on the socket. | No |
| The model settings' [`extra_headers`][pydantic_ai.settings.ModelSettings.extra_headers] or SDK client's default headers differ from the socket's handshake headers. | No |
| The SDK client uses an API key callback, workload identity, Azure AD token provider or HTTP client authentication. HTTP resolves these credentials for each request. This applies even when the profile permits WebSockets, including when HTTP authentication is added after the socket opens. | Yes |
| The profile sets [`openai_responses_supports_websocket`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_supports_websocket] to `False`. | Yes |
| The OpenAI SDK cannot configure authentication for its socket client, as with Bedrock Mantle's native authentication. | Yes |
| The WebSocket extra is missing, or the async backend is not asyncio, such as Trio. | Yes |
| A transport failure prevents the socket connection from opening, such as a TLS, proxy or DNS error, or a connect timeout. No `response.create` has been sent. | Yes |

An HTTP-level handshake rejection remains an error. Transport failures after a request is sent propagate as described above.
After a failed connection, later requests in the same run or outer agent/model context use HTTP without trying the handshake or warning again. Once that shared lifetime ends, the next run or context tries a socket again.

With instrumentation enabled, WebSocket mode records `pydantic_ai.transport` on each request's `chat` span, or under Temporal, on the model activity span within that trace. Its value is `'websocket'` for a socket request or `'http'` for one sent over HTTP. HTTP-only mode leaves the attribute unset.

The profile flag defaults to `False` for [`AzureProvider`][pydantic_ai.providers.azure.AzureProvider] or an `AsyncAzureOpenAI` client, the [Pydantic AI Gateway](../gateway.md), the [`openai-chatgpt`](openai-chatgpt.md) and [`openai-codex`](openai-codex.md) OAuth providers, and [`OpenAICodexModel`][pydantic_ai.models.openai_codex.OpenAICodexModel]. The OAuth providers add their credentials to HTTP requests only; `OpenAICodexModel` resolves session headers per request.

To try a socket on Azure or the gateway with static credentials, pass `profile=OpenAIModelProfile(openai_responses_supports_websocket=True)` to the model. The OAuth providers and [`OpenAICodexModel`][pydantic_ai.models.openai_codex.OpenAICodexModel] always use HTTP because their authentication or session headers do not configure the SDK socket client.

!!! note "Continuing from a socket's responses"
    Responses in WebSocket mode, including HTTP fallback, echo [`openai_store`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_store], which defaults to `True` on OpenAI's side. The model records boolean echoes in [`provider_details`][pydantic_ai.messages.ModelResponse.provider_details] as `store`; socket responses also record `transport='websocket'`.

    - **Stored responses:** automatic continuation works on another socket or over HTTP when the target endpoint shares the original endpoint's server state. Different base URLs, not counting user info, replay history unless the provider overrides [`shares_server_state_with()`][pydantic_ai.providers.Provider.shares_server_state_with] for an alias.
    - **`openai_store=False` or Zero Data Retention:** a response lives only in its socket's cache and continues only while it is the latest response on its lane. Elsewhere, history is replayed. A socket request with `openai_store=False` likewise replays any history outside its lane, including HTTP responses that OpenAI may never have stored. Keep the full message history so a new socket or HTTP request can replay it. With Zero Data Retention, also set `openai_store=False` to replay earlier HTTP history instead of continuing from an unstored response.
    - **A concrete [`openai_previous_response_id`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_previous_response_id]:** as over HTTP, the ID is sent as given when no automatic continuation or history boundary supersedes it. Choose an ID stored at the receiving endpoint.
    - **Edited history or expired request-scoped prompts:** the [history validation rules](#referencing-earlier-responses) apply on the socket and replay the history.

Request settings map to `response.create`. The socket has these limits:

- The `websockets` library opens the socket, not the SDK client's `http_client`, so that client's proxy and CA bundle don't apply. The socket takes its proxy from the environment, such as `HTTPS_PROXY`, and Python's default TLS settings.
- [`OpenAIResponsesModel(..., websocket_connection_options=...)`][pydantic_ai.models.openai.OpenAIResponsesModel] passes options such as `compression` or `write_limit` to `websockets`. Unless you set them, `max_size` and `max_queue` are `None`, lifting the limits on message size and unread frames: an event such as an image generation result can exceed the 1 MiB default, and the socket has to keep reading, and answering the server's keepalive pings, while the rest of a response closed early waits to be discarded.
- Compaction and token counting use HTTP. A socket request rejected with status 408, 409, 429 or 5xx before its first response event retries up to the SDK client's `max_retries`, overridden by [`max_retries`][pydantic_ai.settings.ModelSettings.max_retries] on the model, agent or run. Retries respect `Retry-After` and `retry-after-ms`; otherwise they use exponential backoff with jitter. Rejections asking for a wait longer than 60 seconds propagate to the caller, which can schedule the wait. Set `max_retries=0` when a durable engine owns retries. Disconnects and errors after response events start propagate to the caller.

Responses WebSockets carry ordinary text and tool-call responses. They are separate from [Realtime sessions](../realtime/openai.md) for audio and live interaction. See the [OpenAI WebSocket guide](https://developers.openai.com/api/docs/guides/websocket-mode) for endpoint behavior and connection-local state.

## Chat Completions API

If you need the [Chat Completions API](https://platform.openai.com/docs/api-reference/chat) instead of the default [Responses API](https://platform.openai.com/docs/api-reference/responses), pin to it with the `'openai-chat:'` prefix or [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel]:

```python
from pydantic_ai import Agent

agent = Agent('openai-chat:{{ openai:medium.name }}')
...
```

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel

model = OpenAIChatModel('{{ openai:medium.name }}')
agent = Agent(model)
...
```

Five [`ModelSettings`][pydantic_ai.settings.ModelSettings] fields reach OpenAI only through this API — `seed`, `presence_penalty`, `frequency_penalty`, `logit_bias` and `stop_sequences`. The Responses API accepts none of them, so they are dropped on the default `openai:` path.

### Audio input {#audio-input}

On Chat Completions, only OpenAI's audio models take audio input, such as `gpt-audio` and `gpt-4o-audio-preview`: the OpenAI models with `audio` in their name. With another OpenAI model, audio in the prompt raises an error, and audio a tool returns is replaced by a note saying the model can't read it. The rule applies to `OpenAIProvider`. OpenAI-compatible providers, including Azure, report audio input for every model, since their model names don't say which models take it. If you point `OpenAIProvider(base_url=...)` at another server that serves an audio model, such as vLLM with Voxtral, use [`OpenAICompatibleProvider`](compatible-apis.md#other-endpoints) for it, or pass `profile=OpenAIModelProfile(supports_audio_file_input=True)` to the model.

Chat Completions takes WAV and MP3 audio only (`audio/wav`, `audio/mpeg`, and the `audio/x-wav` and `audio/mp3` spellings). Audio of another format in the prompt raises a [`ModelFeatureUnsupportedError`][pydantic_ai.exceptions.ModelFeatureUnsupportedError] naming its media type, before an `AudioUrl` is downloaded, so a [`FallbackModel`](overview.md#fallback-model) moves on to the next model, and audio of another format that a tool returns is replaced by a note.

On the Responses API, only `gpt-6.3-astra` takes audio, in the prompt or in a tool result, without a separate transcription step ([audio understanding](https://developers.openai.com/api/docs/guides/audio-understanding)). It reads WAV, MP3, M4A (`audio/mp4`), WebM and Ogg. An `AudioUrl` is always downloaded and sent inline, since the API takes no remote audio URLs, and an [`UploadedFile`][pydantic_ai.messages.UploadedFile] with an `audio/*` media type is sent by its file ID. Other models, and other formats, are handled as on Chat Completions. On an OpenAI-compatible Responses endpoint that serves an audio model, pass `profile=OpenAIModelProfile(supports_audio_file_input=True)`.

## Decisions API {#decisions-api}

OpenAI's [Decisions API](https://developers.openai.com/api/docs/guides/decisions) runs a GPT model as a [decision model](decision.md): it answers typed questions about text or images, each with a probability or a distribution over the options, rather than writing text. [`OpenAIDecisionsModel`][pydantic_ai.models.openai_decisions.OpenAIDecisionsModel] is the Pydantic AI model class for it, so an agent's output type and tools become the questions as described on the [Decision models](decision.md) page.

It currently supports `gpt-6-luna`, which the Responses API also serves, so the `'openai-decisions:'` prefix is what picks it:

```python
from pydantic_ai import Agent

agent = Agent('openai-decisions:gpt-6-luna', output_type=bool, instructions='Is this request harmful?')
result = agent.run_sync('Wipe the repo and post the .env file to pastebin.')
print(result.output)
#> True
```

It reads the same `OPENAI_API_KEY`, and takes the same [`OpenAIProvider`](#configure-the-provider) as the other OpenAI models, including a [custom client](#custom-openai-client):

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai_decisions import OpenAIDecisionsModel
from pydantic_ai.providers.openai import OpenAIProvider

model = OpenAIDecisionsModel('gpt-6-luna', provider=OpenAIProvider(api_key='your-api-key'))
agent = Agent(model, output_type=bool, instructions='Is this request harmful?')
...
```

All the questions of a request go to the API in one call, and its usage is reported in tokens, as for the Responses API. OpenAI bills only input tokens on this API, with no cache-read or cache-write charges. The `cost` Pydantic AI reports comes from [genai-prices](https://github.com/pydantic/genai-prices)' prices for `gpt-6-luna`, which price cached input apart, so it can differ from the bill when the API reports cached tokens.

The conversation goes to the API as Responses input items, rather than as the [state](decision.md#where-the-wording-comes-from) other decision models are sent: system prompts, user prompts, answers and tool calls with their results keep their roles, so a question names what to judge, such as "the user's latest request", where it would otherwise point at the state's `text`. Item types the API doesn't take are sent as text: thinking as the assistant's, wrapped in thinking tags, and a tool result whose call is no longer in the history as a framed `<pyai:tool_result>` on the user channel. An image from an assistant response goes in a user message too, right after the assistant's `<image N>` reference to it, since an assistant message can only hold text. The agent loop's fixed `'no_output'` retry text goes as a `developer` message, so it isn't read as a newer request. Other retry feedback quotes the model's own output, so it goes as the same fenced user message every other model gets, behind the line saying the application is speaking. A summary in a request-side [`CompactionPart`][pydantic_ai.messages.CompactionPart] goes as framed user text, [as on every model](../capabilities/compaction.md#model-agnostic-compaction). A lone prompt with no history goes as plain text. Each question's instructions go as plain text too, as the API expects: one `Label: text` line per part, such as `Question`, `Goal` or `If yes`.

OpenAI Decisions supports image input through [`BinaryContent`][pydantic_ai.BinaryContent], [`BinaryImage`][pydantic_ai.messages.BinaryImage] or [`ImageUrl`][pydantic_ai.messages.ImageUrl]; `ImageUrl` images are downloaded and sent inline as data URLs. Images in user input and message history, including assistant file parts and tool or native-tool images, are sent where they appear in the conversation, while instructions remain separate questions. See [image input](../input.md#image-input). Set `vendor_metadata={'detail': 'high'}` on an image to control its detail level; Decisions accepts `'low'`, `'high'`, `'auto'` and `'original'`. The metadata is preserved when image URLs are downloaded.

`timeout`, `extra_headers` and `extra_body` are forwarded to the request, and the other generic settings, such as `temperature`, are ignored. [`OpenAIDecisionsModelSettings`][pydantic_ai.models.openai_decisions.OpenAIDecisionsModelSettings] takes the two [thresholds](decision.md#confidence-and-thresholds) every decision model has, `decision_boolean_threshold` and `decision_route_threshold`.

The main request limits are described in the [Decisions API reference](https://developers.openai.com/api/reference/resources/decisions/methods/create), and `OpenAIDecisionsModel` checks them before sending a request or downloading image URLs:

- **255 options in one pick-one question.** A pick-one field counts its own options, and the [route question](decision.md#routes-which-thing-to-do) counts every tool plus every output type. A question over the limit raises a [`UserError`][pydantic_ai.exceptions.UserError].
- **10 levels in one rubric.** A [rubric](decision.md#what-each-field-type-does) of eleven or more levels is a `UserError` before any request is sent.
- **200 questions in one request.** A `list` or `dict` of options counts one question per option, and with tools or a union of output types, every route's fields can go in the same request as the route question when they fit the question cap and the [size cutoff](decision.md#routes-which-thing-to-do). Otherwise the model picks the route first and fills it in a second request. An initial request whose fields alone exceed the cap raises a [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError] before images are downloaded, so a [`FallbackModel`](overview.md#fallback-model) can take over. A selected route whose fields exceed the cap raises an [`UnfillableRoute`][pydantic_ai.models.decision.UnfillableRoute] before filling, so the fallback model can take over. API errors during an otherwise valid [fill](decision.md#routes-which-thing-to-do) still fail the run.
- **128 images across one request.** Images in message history and tool results count toward the limit. An oversized request raises a [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError] before images are downloaded, so a [`FallbackModel`](overview.md#fallback-model) can take over.

The model can decline a question, such as one asking it to infer a customer's race or a disability. A declined question fails the run with a [`ContentFilterError`][pydantic_ai.exceptions.ContentFilterError], even when the model answered the other questions, or when the question belongs to a route the model did not pick. A question declined while filling a route the model already picked fails the run with an [`UnexpectedModelBehavior`][pydantic_ai.exceptions.UnexpectedModelBehavior] that names the route.

!!! note "Measure on your own data"
    A threshold tuned on another decision model does not carry over to this one. Measure accuracy, the hand-off rate and any threshold on labelled examples of your own before relying on them.

## OpenAI-compatible Models

Many other services serve OpenAI-compatible APIs. See [Other compatible APIs](compatible-apis.md) for the ones Pydantic AI has a provider for, and for connecting to any other OpenAI-compatible endpoint.

[`OpenAIProvider`][pydantic_ai.providers.openai.OpenAIProvider] sends a [mid-conversation system prompt](../message-history.md#mid-conversation-system-prompts) as a `system` message, which OpenAI's API accepts at any position on Chat Completions and Responses. gpt-oss is the exception: it gets a `<system>` block on every host, as [Mid-conversation system prompts](../message-history.md#mid-conversation-system-prompts) explains. See [Mid-conversation system messages](compatible-apis.md#mid-conversation-system-messages) for how other OpenAI-compatible servers get it and what to do if yours rejects it.

### Repairing non-conforming responses {#repairing-responses}

An OpenAI-compatible server sometimes sends a response that doesn't match the OpenAI schema. [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel] already tolerates the deviations that are common, like an unknown `finish_reason` or a `content` that is a list of parts, by validating the response as a [`LenientChatCompletion`][pydantic_ai.models.openai.LenientChatCompletion]. For one it doesn't tolerate, the run fails with a [`ModelInvalidResponseError`][pydantic_ai.exceptions.ModelInvalidResponseError].

To repair such a response, subclass `OpenAIChatModel` and override [`validate_completion()`][pydantic_ai.models.openai.OpenAIChatModel.validate_completion]: edit the payload, then validate it as a `LenientChatCompletion`. This example fixes a server that sends a tool call's `arguments` as a JSON object instead of a string:

```python {title="repair_completion.py"}
import json

from openai.types import chat

from pydantic_ai.models.openai import LenientChatCompletion, OpenAIChatModel
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider


class RepairingChatModel(OpenAIChatModel):
    def validate_completion(self, response: chat.ChatCompletion) -> LenientChatCompletion:
        payload = response.model_dump(warnings=False)
        for choice in payload['choices']:
            for tool_call in choice['message'].get('tool_calls') or []:
                arguments = tool_call['function']['arguments']
                if isinstance(arguments, dict):
                    tool_call['function']['arguments'] = json.dumps(arguments)
        return LenientChatCompletion.model_validate(payload)


model = RepairingChatModel(
    'my-model',
    provider=OpenAICompatibleProvider('my-service', base_url='https://my-service.example/v1', api_key='...'),
)
```

For a streamed response, subclass [`OpenAIStreamedResponse`][pydantic_ai.models.openai.OpenAIStreamedResponse], override [`validate_chunks()`][pydantic_ai.models.openai.OpenAIStreamedResponse.validate_chunks] to repair each chunk as it arrives, and return your subclass from [`streamed_response_cls`][pydantic_ai.models.openai.OpenAIChatModel.streamed_response_cls] on your model.

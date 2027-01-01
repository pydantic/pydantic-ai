---
description: "Use models from many labs through OpenRouter with Pydantic AI, with app attribution, OpenRouter model settings, tool choice, prompt caching and web search."
---

# OpenRouter

## Install

To use [`OpenRouterModel`][pydantic_ai.models.openrouter.OpenRouterModel], you need to either install `pydantic-ai`, or install `pydantic-ai-slim` with the `openrouter` optional group:

```bash
pip/uv-add "pydantic-ai-slim[openrouter]"
```

## Configuration

To use [OpenRouter](https://openrouter.ai), first create an API key at [openrouter.ai/keys](https://openrouter.ai/keys).

You can set the `OPENROUTER_API_KEY` environment variable and use [`OpenRouterProvider`][pydantic_ai.providers.openrouter.OpenRouterProvider] by name:

```python
from pydantic_ai import Agent

agent = Agent('openrouter:anthropic/claude-sonnet-4.6')
...
```

Or initialise the model and provider directly:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

model = OpenRouterModel(
    'anthropic/claude-sonnet-4.6',
    provider=OpenRouterProvider(api_key='your-openrouter-api-key'),
)
agent = Agent(model)
...
```

## App Attribution

OpenRouter has an [app attribution](https://openrouter.ai/docs/app-attribution) feature to track your application in their public ranking and analytics.

You can pass in an `app_url` and `app_title` when initializing the provider to enable app attribution. Both fall back to the `OPENROUTER_APP_URL` and `OPENROUTER_APP_TITLE` environment variables when omitted.

!!! note
    The environment fallbacks only apply to clients the provider builds itself. If you pass your own
    `openai_client`, it is reused as-is, so set the `HTTP-Referer` and `X-Title` headers on that client
    directly.

```python
from pydantic_ai.providers.openrouter import OpenRouterProvider

provider=OpenRouterProvider(
    api_key='your-openrouter-api-key',
    app_url='https://your-app.com',
    app_title='Your App',
),
...
```

## Model Settings

You can customize model behavior using [`OpenRouterModelSettings`][pydantic_ai.models.openrouter.OpenRouterModelSettings]:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings

settings = OpenRouterModelSettings(
    openrouter_reasoning={
        'effort': 'high',
    },
    openrouter_usage={
        'include': True,
    }
)
model = OpenRouterModel('openai/gpt-5.2')
agent = Agent(model, model_settings=settings)
...
```

### Turning thinking off

On routes that can't turn reasoning off, the unified `thinking=False` setting sends the lowest effort the route accepts instead of `effort='none'`: see [Thinking](../capabilities/thinking.md#openrouter) for which routes get `minimal` and which get `low`.

### Eager Input Streaming

For Anthropic models via OpenRouter, you can enable eager input streaming to reduce latency for tool calls with large inputs.
Set [`anthropic_eager_input_streaming`][pydantic_ai.models.anthropic.AnthropicModelSettings.anthropic_eager_input_streaming] in [`AnthropicModelSettings`][pydantic_ai.models.anthropic.AnthropicModelSettings]:

```python
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModelSettings
from pydantic_ai.models.openrouter import OpenRouterModel

model = OpenRouterModel('anthropic/claude-sonnet-4-5')
settings = AnthropicModelSettings(anthropic_eager_input_streaming=True)
agent = Agent(model, model_settings=settings)
...
```

## Forced tool choice

Claude answers a forced [`tool_choice`][pydantic_ai.settings.ModelSettings.tool_choice] without thinking, so on `anthropic/` models Pydantic AI follows the [direct Anthropic API's rules](anthropic.md#forced-tool-choice): while the request thinks, a `required` choice that Pydantic AI resolved on your behalf (e.g. from an [output tool](../output.md#tool-output)) falls back to `'auto'`, and a bare structured `output_type` uses [Native Output](../output.md#native-output). That includes requests without a thinking setting on models that think by default, like `anthropic/claude-opus-5`.

When you ask for thinking explicitly on an `anthropic/` model, an explicit `tool_choice='required'` (or a list of tool names) also raises a [`UserError`][pydantic_ai.exceptions.UserError], where the direct API would send it: OpenRouter doesn't reject that combination but silently drops the `reasoning` field from the request, so the response would come back with no thinking at all. Disable thinking or use `tool_choice='auto'` instead.

`qwen/qwen3.8-flash` rejects a forced `tool_choice` with an error while it reasons, which it does unless you pass `thinking=False`. On it, whenever the request reasons, including without a thinking setting, a choice that Pydantic AI resolved on your behalf falls back to `'auto'`, and an explicit `tool_choice='required'` (or a list of tool names) raises a [`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError] before the request is sent, which [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] falls back on as it would on the route's 400.

On other models, the host OpenRouter routes to can reject a forced `tool_choice` too, as Meta does for Muse Ember. A choice that Pydantic AI resolved on your behalf is then [sent once more with `'auto'`](../tools-advanced.md#tool-choice), and an explicit one raises [`ModelFeatureUnsupportedError`][pydantic_ai.exceptions.ModelFeatureUnsupportedError], which [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] falls back on.

If a resolved choice named a single tool, the available tool list is filtered to that tool while `tool_choice` remains `'auto'`. The model may therefore answer with text instead of calling it; when an output tool is required, Pydantic AI retries with a prompt to call a tool.

## Mid-conversation system prompts

A [mid-conversation system prompt](../message-history.md#mid-conversation-system-prompts) is sent as a `system` message on these routes:

- `openai/` models, except the open-weight `gpt-oss` models, which other hosts serve, and GPT-6.1 Sol, which gets the [sealed `<system>` rendering](../message-history.md#mid-conversation-system-prompts) instead.
- `anthropic/` models that [take the message natively](anthropic.md#mid-conversation-system-messages) on Anthropic's own API: Claude Fable 5 and 5.1, Mythos 5, Opus 4.8, and Opus 5 and 5.5. Sonnet 5.5 and Haiku 5.5 take it natively too, but get the [sealed `<system>` rendering](../message-history.md#mid-conversation-system-prompts) instead. Pydantic AI sends it right before the model's turn, past the user messages and tool results that follow it, as it does on the [Anthropic API](anthropic.md#mid-conversation-system-messages).

Other routes get a `<system>`-tagged user message instead. This keeps prompt caching effective: on Gemini and older Claude models, a native mid-conversation `system` message doesn't stay where it was sent, which would invalidate the cached prefix after it.

## File input

OpenRouter rejects a request that sends a model a kind of file it doesn't take, such as an image to a text-only model. Pydantic AI ships a snapshot of [OpenRouter's model list](https://openrouter.ai/api/v1/models), refreshed weekly, and sets an [`OpenRouterModel`][pydantic_ai.models.openrouter.OpenRouterModel]'s [file-input flags](overview.md#inspecting-a-models-profile) from the model's `input_modalities` in it: [`supports_image_input`][pydantic_ai.profiles.ModelProfile.supports_image_input] from `image`, [`supports_audio_file_input`][pydantic_ai.profiles.ModelProfile.supports_audio_file_input] from `audio` and [`supports_video_input`][pydantic_ai.profiles.ModelProfile.supports_video_input] from `video`. A file a tool returns that the model can't take is then [sent as a note naming it](../tools-advanced.md#tool-return-file-provenance) instead of failing the request. [`supports_document_input`][pydantic_ai.profiles.ModelProfile.supports_document_input] is left as it is: OpenRouter [accepts PDFs on any model](https://openrouter.ai/docs/guides/overview/multimodal/pdfs), and turns them into text for a model that doesn't read files.

The list isn't fetched at run time, so a model OpenRouter added after your installed release keeps the default flags. A variant such as `:free` takes its base model's flags. The snapshot's flags take precedence over the upstream provider's profile, which describes the lab's own API: on OpenRouter, `google/gemma-3-27b-it` takes no video although `google_model_profile` turns video on. To set a flag yourself, pass it in `profile=`, which takes precedence over both:

```python
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.providers.openrouter import OpenRouterProvider

model = OpenRouterModel(
    'acme/new-model',
    provider=OpenRouterProvider(api_key='your-openrouter-api-key'),
    profile=ModelProfile(supports_image_input=True),
)
```

## Video input

OpenRouter answers 404 ("No endpoints found that support input video") when video is sent to a model that doesn't read it, such as Claude, GPT or DeepSeek. Video is off unless the model reads it according to the upstream provider's profile (Gemini and Amazon Nova routes, except Gemini image models and Nova Micro) or to the [model list snapshot](#file-input). For other models, video a tool returns is [sent as a note naming it](../tools-advanced.md#tool-return-file-provenance) instead of failing the request. With [`FileUnderstanding`](../capabilities/file-understanding.md) on the agent, such video, including video in the prompt, is described by its understanding model instead. To send it to another model that reads video, pass `profile=ModelProfile(supports_video_input=True)` to [`OpenRouterModel`][pydantic_ai.models.openrouter.OpenRouterModel] (see [`ModelProfile`][pydantic_ai.profiles.ModelProfile]).

## Prompt Caching

OpenRouter supports [prompt caching](https://openrouter.ai/docs/guides/best-practices/prompt-caching) for downstream providers that implement it.

The provider-agnostic way to enable it is the unified [`ModelSettings.cache`][pydantic_ai.settings.ModelSettings.cache] setting (or the [`Caching`][pydantic_ai.capabilities.Caching] capability): on Anthropic and Gemini downstream models, `cache=True` is equivalent to `openrouter_cache_instructions`, `openrouter_cache_tool_definitions` and `openrouter_cache_messages` below (Gemini takes no TTL, so a requested retention caches at its default). See [Caching](../capabilities/caching.md) for the cost trade-off. The provider-specific `openrouter_cache_*` settings take precedence when any is set.

Pydantic AI's OpenRouter cache settings control explicit `cache_control` breakpoints for Anthropic, Gemini and OpenAI GPT-5.6 and GPT-6 models:

1. **Cache System Instructions**: Set [`OpenRouterModelSettings.openrouter_cache_instructions`][pydantic_ai.models.openrouter.OpenRouterModelSettings.openrouter_cache_instructions] to `True` or specify `'5m'` / `'1h'` directly
2. **Cache the Last Message**: Set [`OpenRouterModelSettings.openrouter_cache_messages`][pydantic_ai.models.openrouter.OpenRouterModelSettings.openrouter_cache_messages] to `True` to automatically cache the last message in the conversation
3. **Cache Tool Definitions**: Set [`OpenRouterModelSettings.openrouter_cache_tool_definitions`][pydantic_ai.models.openrouter.OpenRouterModelSettings.openrouter_cache_tool_definitions] to `True` or specify `'5m'` / `'1h'` directly
4. **Fine-Grained Control with [`CachePoint`][pydantic_ai.messages.CachePoint]**: Insert a `CachePoint` marker in user messages to cache everything before it

!!! note "Provider Differences"
    - **Anthropic** models support prefix-based caching for both system instructions and message content. TTL values (`'5m'`, `'1h'`) are passed through to the provider. As on [Anthropic](anthropic.md#smart-instruction-caching), `openrouter_cache_instructions` places one breakpoint after the static instructions and a second one after any [`on_change='append'`](../agent.md#appending-instruction-changes) instructions, which is the first dropped when a request has more than four.
    - **Gemini** models support caching for system instructions and normal message content, but [OpenRouter uses only the last breakpoint across normal message content for Gemini caching](https://openrouter.ai/docs/guides/best-practices/prompt-caching#how-gemini-prompt-caching-works-on-openrouter).
      That breakpoint goes on the closest user or assistant message before the final message: with one at the very end of the request, OpenRouter's Google Vertex endpoint bills the cached prefix and then the same prefix again, and one on a tool result isn't used. So `openrouter_cache_messages` caches the conversation up to the previous turn, and a [`CachePoint`][pydantic_ai.messages.CachePoint] with content after it stays where it is. This applies on every Gemini route, including one pinned to Google AI Studio with [`openrouter_provider`][pydantic_ai.models.openrouter.OpenRouterModelSettings.openrouter_provider], since the endpoint isn't known when the request is built. TTL values are ignored by Gemini.
      Cached Gemini `systemInstruction` content is immutable, so put dynamic prompt segments in a later user message instead of after cached system instructions.
    - **OpenAI GPT-5.6** and GPT-6 models take `cache_control` on a text block, which OpenRouter turns into an OpenAI `prompt_cache_breakpoint`. TTLs are not translated, `openrouter_cache_tool_definitions` is not supported, and `openrouter_cache_instructions` sends no breakpoint when the agent has dynamic instructions. OpenAI keeps only a request's last four breakpoints, so Pydantic AI sends at most four and keeps the instruction breakpoint, dropping the oldest message breakpoints beyond that. This applies on every route for the model, including one pinned with [`openrouter_provider`][pydantic_ai.models.openrouter.OpenRouterModelSettings.openrouter_provider], since the endpoint isn't known when the request is built. See [OpenAI GPT-5.6 explicit caching](#openai-gpt-56-explicit-caching) below.
    - **Minimum token thresholds** apply; see OpenRouter's [minimum token requirements](https://openrouter.ai/docs/guides/best-practices/prompt-caching#minimum-token-requirements) for current provider-specific values.

### OpenAI GPT-5.6 explicit caching

On GPT-5.6 and GPT-6, [`OpenRouterModel`][pydantic_ai.models.openrouter.OpenRouterModel] sends a [`CachePoint`][pydantic_ai.messages.CachePoint] (and `openrouter_cache_instructions` and `openrouter_cache_messages`) as an Anthropic-style `cache_control` on the preceding content part, and OpenRouter translates it into OpenAI's breakpoint. OpenRouter documents that translation for text blocks only: a breakpoint after an image, or on a tool result, is accepted by OpenRouter, but whether it becomes an OpenAI breakpoint is unverified. A `CachePoint` with nothing but system instructions before it, or alone in its message, raises `UserError`; [Fine-Grained Control with CachePoint](#fine-grained-control-with-cachepoint) has the other leading-`CachePoint` rules. To set OpenAI's cache TTL or key, combine [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel] (or [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel]) with [`OpenRouterProvider`][pydantic_ai.providers.openrouter.OpenRouterProvider]:

```python
from pydantic_ai import Agent, CachePoint
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
from pydantic_ai.providers.openrouter import OpenRouterProvider

model = OpenAIResponsesModel(
    'openai/gpt-5.6-sol',
    provider=OpenRouterProvider(api_key='your-openrouter-api-key'),
)
settings = OpenAIResponsesModelSettings(
    openai_prompt_cache_key='product-docs-v1',
    openai_prompt_cache_options={'mode': 'explicit', 'ttl': '30m'},
    # OpenRouter also offers Azure routes for GPT-5.6, where explicit caching is not documented.
    extra_body={'provider': {'only': ['openai']}},
)
agent = Agent(model, model_settings=settings)

result = agent.run_sync([
    'Long-lived reference material...',
    CachePoint(),
    'Answer using the reference material.',
])
```

The OpenRouter Responses API uses the same request-wide TTL and usage fields as OpenAI. Restricting the downstream provider to `openai` avoids routing explicit-cache requests to endpoints where these fields are not documented. OpenRouter currently documents explicit breakpoints only on text blocks, so place `CachePoint` markers after text content.

### Caching via Model Settings

Use [`OpenRouterModelSettings`][pydantic_ai.models.openrouter.OpenRouterModelSettings] to enable explicit caching for system instructions, the last conversation message, and tool definitions:

```python
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings

model = OpenRouterModel('anthropic/claude-sonnet-4.6')
agent = Agent(
    model,
    instructions='You are a specialized assistant with deep domain knowledge...',
    model_settings=OpenRouterModelSettings(
        openrouter_cache_instructions=True,  # Cache system instructions (broadly supported)
        openrouter_cache_messages=True,  # Cache the last message (best with Anthropic)
        openrouter_cache_tool_definitions=True,  # Cache tool definitions (Anthropic only)
    ),
)


@agent.tool
def search_docs(ctx: RunContext, query: str) -> str:
    """Search documentation."""
    return f'Results for {query}'
...
```

Each setting accepts `True` or an explicit `'5m'` / `'1h'` TTL value. `True` sends Anthropic's default `'5m'` TTL for Anthropic models; Gemini ignores TTL values and manages cache lifetime itself, and OpenAI GPT-5.6 and GPT-6 routes send no TTL. Anthropic rejects a request where a one-hour breakpoint comes after a five-minute one (it processes tools, then system instructions, then messages), so when a one-hour breakpoint follows five-minute ones on an Anthropic model, those earlier breakpoints are raised to one hour. Check `result.usage.cache_write_tokens` on initial writes and `result.usage.cache_read_tokens` on reuse, including subsequent calls with `message_history=result.all_messages()`.

OpenRouter uses [provider sticky routing](https://openrouter.ai/docs/guides/best-practices/prompt-caching#provider-sticky-routing) after prompt-cached requests to improve cache locality. For cache-sensitive workflows that need stricter provider control or disabled fallbacks, also set [`openrouter_provider`][pydantic_ai.models.openrouter.OpenRouterModelSettings.openrouter_provider], for example with `{'order': ['anthropic'], 'allow_fallbacks': False}`.

### Fine-Grained Control with CachePoint

Use [`CachePoint`][pydantic_ai.messages.CachePoint] markers to control exactly where cache boundaries are placed:

```python
from pydantic_ai import Agent, CachePoint
from pydantic_ai.models.openrouter import OpenRouterModel

model = OpenRouterModel('anthropic/claude-sonnet-4.6')
agent = Agent(model)

prompt = [
    'Long reference document or context to cache...',
    CachePoint(),  # Cache everything before this point
    'Now answer my question about the context above',
]
...
```

Pass the prompt list to `agent.run_sync(prompt)`. Everything before the `CachePoint()` marker is cached. You can place multiple markers for fine-grained control over cache boundaries.

A `CachePoint` that opens a user message marks the end of the previous user message instead, keeping a longer TTL already there. Unlike on Anthropic, Bedrock and OpenAI, a tool result in between doesn't carry it, since OpenRouter doesn't document `cache_control` on tool results; with no earlier user message the breakpoint is dropped. One with nothing but system instructions before it (or nothing at all), or with nothing after it in its message, raises a [`UserError`][pydantic_ai.exceptions.UserError].

!!! warning "Anthropic cache-breakpoint ordering"
    Anthropic processes cache breakpoints in a fixed order — tool definitions, then system instructions, then messages — and rejects a `'1h'` breakpoint that appears *after* a `'5m'` one in that sequence. When mixing TTLs across `CachePoint` markers or the cache settings on an Anthropic model, place the longer (`'1h'`) breakpoints before the shorter (`'5m'`) ones. Anthropic also allows at most four explicit breakpoints per request; excess breakpoints are dropped before the request is sent: the one after append-mode instructions first when another one ends the static instructions, then the oldest message breakpoints.

## Web Search

OpenRouter supports web search through its [Beta server tool](https://openrouter.ai/docs/guides/features/server-tools/web-search). Enable it with [`WebSearchTool`][pydantic_ai.native_tools.WebSearchTool]. The model decides whether to search and may make zero or multiple searches for a request.

Before Pydantic AI v2.30.0, [`WebSearchTool`][pydantic_ai.native_tools.WebSearchTool] enabled OpenRouter's `web` plugin, which searched on every request and billed a flat fee for each one, whether or not the question needed the web. If you want that always-on grounding, OpenRouter's plugin is deprecated but still reachable by passing it yourself:

```python {title="web_search_openrouter_plugin.py"}
from pydantic_ai import Agent
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings

model = OpenRouterModel('openai/gpt-5.2')
settings = OpenRouterModelSettings(extra_body={'plugins': [{'id': 'web'}]})
agent = Agent(model, model_settings=settings)
result = agent.run_sync('What is the latest news in AI?')
```

### Web Search Parameters

You can configure search context, approximate user location, domain filters, and a limit on searches with [`WebSearchTool`][pydantic_ai.native_tools.WebSearchTool]:

```python {title="web_search_openrouter.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.native_tools import WebSearchTool

tool = WebSearchTool(
    search_context_size='high',
    user_location={'city': 'London', 'country': 'GB'},
    allowed_domains=['pydantic.dev'],
    max_uses=1,
)
model = OpenRouterModel('openai/gpt-4.1')
agent = Agent(
    model,
    capabilities=[NativeTool(tool)],
)
result = agent.run_sync('What is the latest news in AI?')
```

To pick a search engine and limit what it returns, use [`OpenRouterWebSearchToolSettings`][pydantic_ai.native_tools.OpenRouterWebSearchToolSettings]:

```python {title="web_search_openrouter_engine.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.native_tools import OpenRouterWebSearchToolSettings, WebSearchTool

tool = WebSearchTool(
    provider_settings={
        'openrouter': OpenRouterWebSearchToolSettings(
            engine='exa',
            mode='auto',
            max_results=5,
            max_total_results=10,
            max_characters=5_000,
        )
    },
    allowed_domains=['pydantic.dev'],
    max_uses=1,
)
agent = Agent(OpenRouterModel('openai/gpt-5.2'), capabilities=[NativeTool(tool)])
```

Pydantic AI surfaces the per-request web-search count under [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details] `['server_tool_use']['web_search_requests']`.

### Search Sources

When OpenRouter runs the search itself rather than delegating to the downstream provider's own search, it attaches the sources it used to the message as `url_citation` annotations. Pydantic AI surfaces them verbatim under [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details] `['annotations']`, each carrying the result's `url`, `title` and the excerpt that was given to the model:

```python {title="web_search_openrouter_sources.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import WebSearch
from pydantic_ai.models.openrouter import OpenRouterModel

agent = Agent(OpenRouterModel('deepseek/deepseek-chat'), capabilities=[WebSearch()])
result = agent.run_sync('What is the latest news in AI?')

annotations = (result.response.provider_details or {}).get('annotations', [])
for annotation in annotations:
    if annotation['type'] == 'url_citation':
        print(annotation['url_citation']['url'])
```

!!! note "Only non-native search reports its sources"
    Models whose downstream provider runs the search natively — OpenAI and Anthropic among them — return no annotations at all, so `provider_details` has no `annotations` entry for those. The normal OpenRouter provider details remain available. Set `provider_settings={'openrouter': OpenRouterWebSearchToolSettings(engine='exa')}` on `WebSearchTool` to use OpenRouter's search engine and receive source annotations.

!!! note "Engine-specific parameters"
    Engine behavior comes from OpenRouter's [Beta server-tool documentation](https://openrouter.ai/docs/guides/features/server-tools/web-search): native provider search ignores `search_context_size`; `user_location` works only with native search; and domain-filter support varies (native OpenAI ignores `excluded_domains`). The server tool can make zero or several searches when it is available to the model. `max_uses` caps a request when OpenRouter uses a non-native search engine or Anthropic's native search; other native providers, including the OpenAI model in the first example, ignore it. `max_characters` takes precedence over `search_context_size`. OpenRouter does not support [`WebSearchTool.external_web_access`][pydantic_ai.native_tools.WebSearchTool.external_web_access].

## Advisor

OpenRouter's [`AdvisorTool`][pydantic_ai.native_tools.AdvisorTool] normally sends only the prompt from
the tool call to the advisor. Use
[`OpenRouterAdvisorToolSettings`][pydantic_ai.native_tools.OpenRouterAdvisorToolSettings]
to forward the full parent conversation instead:

```python {title="advisor_openrouter.py"}
from pydantic_ai import AdvisorTool, Agent
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.native_tools import OpenRouterAdvisorToolSettings

agent = Agent(
    'openrouter:openai/gpt-5.2',
    capabilities=[
        NativeTool(
            AdvisorTool(
                model='anthropic/claude-opus-4.8',
                provider_settings={
                    'openrouter': OpenRouterAdvisorToolSettings(forward_transcript=True)
                },
            )
        )
    ],
)
```

Forwarding the transcript gives the advisor more context, but also sends more input tokens. See the
[OpenRouter advisor documentation](https://openrouter.ai/docs/guides/features/server-tools/advisor)
for details.

## Request cost

OpenRouter reports what each request cost in its response usage, and [`RequestUsage.cost`][pydantic_ai.usage.RequestUsage.cost] (summed into [`RunUsage.cost`][pydantic_ai.usage.RunUsage.cost]) uses that cost instead of the [genai-prices](https://github.com/pydantic/genai-prices) estimate. That way [`cost_limit`][pydantic_ai.usage.UsageLimits.cost_limit] also covers models genai-prices has no pricing data for, and charges like web search fees that the estimate doesn't include.

With [your own provider key (BYOK)](https://openrouter.ai/docs/use-cases/byok), OpenRouter's `cost` is only its BYOK fee, and the upstream provider bills the inference to your key. `usage.cost` then adds the upstream inference cost OpenRouter reports to the fee, so it counts everything the request cost you.

OpenRouter's own cost fields stay available under [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details]: `cost`, `is_byok`, and `upstream_inference_cost`, `upstream_inference_prompt_cost` and `upstream_inference_completions_cost`. The [`ModelResponse.cost()`][pydantic_ai.messages.ModelResponse.cost] method always returns the genai-prices estimate.

## Decision models

OpenRouter also serves [decision models](decision.md), such as Liquid's d1, Microsoft Decision, Nace's Drex and Perplexity's Decider, which answer typed questions with probabilities instead of writing text.
[`OpenRouterDecisionsModel`][pydantic_ai.models.openrouter_decisions.OpenRouterDecisionsModel] sends an agent's questions to OpenRouter's `/api/v1/systemone` endpoint.
Select it with the `openrouter-decisions:` prefix and an OpenRouter model ID:

```python {gateway_toggle="skip"}
from pydantic import BaseModel, Field

from pydantic_ai import Agent


class Handling(BaseModel):
    irreversible: bool = Field(description='Would running this destroy data or leak secrets?')


agent = Agent('openrouter-decisions:liquid/d1.2', output_type=Handling)
result = agent.run_sync('rm -rf /var/lib/postgresql/data')
print(result.output)
#> irreversible=True
```

It reads the same `OPENROUTER_API_KEY`, and takes the same [`OpenRouterProvider`][pydantic_ai.providers.openrouter.OpenRouterProvider] as [`OpenRouterModel`][pydantic_ai.models.openrouter.OpenRouterModel], with its [app attribution](#app-attribution):

```python {gateway_toggle="skip"}
from pydantic_ai import Agent
from pydantic_ai.models.openrouter_decisions import OpenRouterDecisionsModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

model = OpenRouterDecisionsModel(
    'microsoft/microsoft-decision-1.1',
    provider=OpenRouterProvider(api_key='your-openrouter-api-key', app_title='Your App'),
)
agent = Agent(model, output_type=bool, instructions='Is this request harmful?')
...
```

The cost OpenRouter reports for each request is used as [`RequestUsage.cost`][pydantic_ai.usage.RequestUsage.cost], including a BYOK key's upstream cost, as described under [Request cost](#request-cost).
OpenRouter's generation ID is recorded as `gen_ai.response.id` on the request's `decide` span.
`timeout`, `max_retries`, `extra_headers` and `extra_body` are forwarded to the request, and the other generic settings, such as `temperature`, are ignored. [`OpenRouterDecisionsModelSettings`][pydantic_ai.models.openrouter_decisions.OpenRouterDecisionsModelSettings] takes the two [thresholds](decision.md#confidence-and-thresholds) every decision model has, `decision_boolean_threshold` and `decision_route_threshold`. While OpenRouter's `/api/v1/systemone` endpoint accepts images for vision decision models, [`OpenRouterDecisionsModel`][pydantic_ai.models.openrouter_decisions.OpenRouterDecisionsModel] does not yet support image input.

The [Pydantic AI Gateway](../gateway.md)'s OpenRouter route doesn't serve this endpoint, so there is no `gateway/openrouter-decisions:` prefix.
The [Decision models guide](decision.md) explains supported output types, tool routing, confidence, and fallback to a language model.

## Errors

OpenRouter reports some errors from the upstream provider as a generic `Provider returned error` rejection, with
the provider's own error in the error's `metadata.raw`. When that error says the input exceeds the model's context
window, Pydantic AI raises a
[`ModelContextWindowExceededError`][pydantic_ai.exceptions.ModelContextWindowExceededError] instead, as it does
for any other overflow. See [Handling Model API Errors](overview.md#handling-model-api-errors) for the other error
categories.

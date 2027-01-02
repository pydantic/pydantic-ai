---
description: "Use provider-executed native tools (formerly builtin tools) in Pydantic AI: web search, code execution, web fetch, image generation, file search, MCP and more."
---

# Native Tools

Native tools are provided and executed by LLM providers, while [common tools](common-tools.md) are custom implementations executed by Pydantic AI.

## Overview

Pydantic AI supports the following native tools:

- **[`WebSearchTool`][pydantic_ai.native_tools.WebSearchTool]**: Allows agents to search the web
- **[`XSearchTool`][pydantic_ai.native_tools.XSearchTool]**: Allows agents to search X/Twitter (xAI only)
- **[`CodeExecutionTool`][pydantic_ai.native_tools.CodeExecutionTool]**: Enables agents to execute code in a secure environment
- **[`ImageGenerationTool`][pydantic_ai.native_tools.ImageGenerationTool]**: Enables agents to generate images
- **[`WebFetchTool`][pydantic_ai.native_tools.WebFetchTool]**: Enables agents to fetch web pages
- **[`MemoryTool`][pydantic_ai.native_tools.MemoryTool]**: Enables agents to use memory
- **[`ComputerTool`][pydantic_ai.native_tools.ComputerTool]**: Sends the agent's [`computer`][pydantic_ai.computer_use.COMPUTER_KIND] tool to the model as the provider's own computer use tool
- **[`MCPServerTool`][pydantic_ai.native_tools.MCPServerTool]**: Enables agents to use remote MCP servers with communication handled by the model provider
- **[`FileSearchTool`][pydantic_ai.native_tools.FileSearchTool]**: Enables agents to search through uploaded files using vector search (RAG)
- **[`AdvisorTool`][pydantic_ai.native_tools.AdvisorTool]**: Lets a faster executor model consult a stronger advisor model mid-generation (Anthropic, OpenRouter)

These tools are passed to the agent's `capabilities` list, wrapped in [`NativeTool`][pydantic_ai.capabilities.NativeTool], and are executed by the model provider's infrastructure.

The calls and results show up in the model's response as [`NativeToolCallPart`][pydantic_ai.messages.NativeToolCallPart] and [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart]. Text the model writes before a native tool call is treated as commentary rather than output, unless no text follows the last native tool call: some providers, like Google GenerateContent with Gemini 2.5, report the searches that grounded a response after its text.

When a conversation continues on a model that can't send another provider's native tool calls back as they are, such as Claude's web searches on an OpenAI model, they go to it as calls to function tools of the same names, with their results as those tools' returns, so it still sees what the tools found: see [Native tool calls from another provider](message-history.md#native-tool-calls-from-another-provider).

!!! warning "Provider Support"
    Not all model providers support native tools. If you use a native tool with an unsupported provider, Pydantic AI will raise a [`UserError`][pydantic_ai.exceptions.UserError] when you try to run the agent.

    If a provider supports a native tool that is not currently supported by Pydantic AI, please file an issue.

!!! tip "Provider-adaptive capabilities"
    For a higher-level, model-agnostic approach, consider the [provider-adaptive tool capabilities](capabilities/overview.md#provider-adaptive-tools): [`WebSearch`][pydantic_ai.capabilities.WebSearch], [`WebFetch`][pydantic_ai.capabilities.WebFetch], [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration], and [`MCP`][pydantic_ai.capabilities.MCP]. These automatically use the model's native tool when supported and fall back to a local implementation you enable with `local=`, so your agent works across providers without code changes. Two work differently: `ImageGeneration` also enables built-in fallbacks with `fallback_image_model=` or `fallback_subagent_model=`, and `MCP` runs locally by default and opts into native MCP with `native=True`.

Provider-independent options are fields on the native tool. When a provider has extra options,
pass them to the tool's `provider_settings` field under the key for the model class. The outer dictionary
and each provider's entry are `TypedDict`s, so type checkers and IDEs can validate and complete both
levels. Each model reads only the options it knows from its own entry; like
[model settings](agent.md#model-run-settings), anything else is ignored rather than rejected.

The key follows the model class you use, not who makes the underlying model: Claude through
`OpenRouterModel` reads the `openrouter` entry, not `anthropic`, and `OpenAIChatModel` pointed at OpenRouter's
API reads neither. The provider's API judges whether a value is one it accepts. Settings that restrict what a
tool may do, such as `allowed_domains`, stay top-level fields, because a model that can't apply them
must not run the tool without them.

To keep the local fallback of a provider-adaptive capability, pass the configured tool to its `native=` argument,
for example `WebSearch(native=WebSearchTool(provider_settings={'openrouter': {'engine': 'exa'}}))`.

Some single-provider options used to be top-level fields, such as `ImageGenerationTool.quality`. Those fields
still work but are deprecated: set the option in `provider_settings` instead, and read it from there too. The old
field holds only a value set on it directly, so `ImageGenerationTool(provider_settings={'openai': {'quality': 'high'}}).quality`
is still the default `'auto'`. Setting the same option to different values in both places raises a
[`UserError`][pydantic_ai.exceptions.UserError].

See the [Anthropic web tool settings](models/anthropic.md#web-tool-settings),
[OpenRouter web search settings](models/openrouter.md#web-search-parameters), and
[OpenRouter advisor settings](models/openrouter.md#advisor).

### Google tool combinations

[Gemini 3 models](https://ai.google.dev/gemini-api/docs/structured-output#structured_outputs_with_tools) support combining native tools with function tools, including [output tools](output.md#tool-output), and [`NativeOutput`][pydantic_ai.output.NativeOutput]. Earlier Gemini models cannot use these combinations; use [`PromptedOutput`][pydantic_ai.output.PromptedOutput] for structured output alongside native tools.

## Dynamic Configuration

Sometimes you need to configure a native tool dynamically based on the [run context][pydantic_ai.tools.RunContext] (e.g., user dependencies), or conditionally omit it. You can achieve this by wrapping a function with [`NativeTool`][pydantic_ai.capabilities.NativeTool] in `capabilities`. The function takes [`RunContext`][pydantic_ai.tools.RunContext] as an argument and returns an [`AbstractNativeTool`][pydantic_ai.native_tools.AbstractNativeTool] or `None`.

This is particularly useful for tools like [`WebSearchTool`][pydantic_ai.native_tools.WebSearchTool] where you might want to set the user's location based on the current request, or disable the tool if the user provides no location.

```python {title="dynamic_native_tool.py"}
from pydantic_ai import Agent, RunContext, WebSearchTool
from pydantic_ai.capabilities import NativeTool


async def prepared_web_search(ctx: RunContext[dict]) -> WebSearchTool | None:
    if not ctx.deps.get('location'):
        return None

    return WebSearchTool(
        user_location={'city': ctx.deps['location']},
    )

agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    capabilities=[NativeTool(prepared_web_search)],
    deps_type=dict,
)

# Run with location
result = agent.run_sync(
    'What is the weather like?',
    deps={'location': 'London'},
)
print(result.output)
#> It's currently raining in London.

# Run without location (tool will be omitted)
result = agent.run_sync(
    'What is the capital of France?',
    deps={'location': None},
)
print(result.output)
#> The capital of France is Paris.
```

The function is called for each model request, with the model about to receive it as `ctx.model`, so it can decide by that model's provider or profile. When the [`ModelFallback`](capabilities/model-fallback.md) capability moves a request to another model, the function is called again with that model as `ctx.model`, so each model gets the tool it would get on its own.

!!! note "Returning `None` under a `fallback_subagent_model`"
    Omission is what `None` means everywhere the native tool is the only path. [`XSearch`][pydantic_ai.capabilities.XSearch] and [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration] are the exception: once `fallback_subagent_model` is set, their subagent tool is offered to the model whenever the factory returns `None`, and calling it raises [`UserError`][pydantic_ai.exceptions.UserError] instead of running with default settings. See [X Search](capabilities/x-search.md) and [Image Generation](capabilities/image-generation.md).

## Web Search Tool

!!! tip
    For a model-agnostic approach with an optional local fallback via `local='duckduckgo'`, see the [`WebSearch`][pydantic_ai.capabilities.WebSearch] [capability](capabilities/overview.md#provider-adaptive-tools).

The [`WebSearchTool`][pydantic_ai.native_tools.WebSearchTool] allows your agent to search the web,
making it ideal for queries that require up-to-date data.

### Provider Support

| Provider | Supported | Notes |
|----------|-----------|-------|
| OpenAI Responses | ✅ | Full feature support. To include the sources of each search on the [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart] that's available via [`ModelResponse.native_tool_calls`][pydantic_ai.messages.ModelResponse.native_tool_calls], enable the [`OpenAIResponsesModelSettings.openai_include_web_search_sources`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_include_web_search_sources] [model setting](agent.md#model-run-settings). To include the text the model read and send it back on later requests, which otherwise can't see it, enable [`OpenAIResponsesModelSettings.openai_include_web_search_results`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_include_web_search_results]: one search and one opened page add about 24,000 characters to the input of each later request. |
| Anthropic | ✅ | Full feature support |
| DeepSeek | ✅ | With [`DeepSeekChatModel`][pydantic_ai.models.deepseek.DeepSeekChatModel] or [`DeepSeekResponsesModel`][pydantic_ai.models.deepseek.DeepSeekResponsesModel] and `deepseek-flash`. No parameter support, so a [restricting parameter](#restricting-parameters) makes the tool unsupported. See [DeepSeek native web tools](models/deepseek.md#native-web-tools). |
| Google GenerateContent | ✅ | No parameter support, so a [restricting parameter](#restricting-parameters) makes the tool unsupported. The search sources are the [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart]'s content, except on Gemini 3 with the Gemini API, where they're under the `sources` key of the last web search return's content, as Gemini doesn't say which search found which source. Gemini 2.5 and Google Cloud report their searches after the text they ground, so the call and return come after the text. See [Google tool combinations](#google-tool-combinations). |
| Google Interactions | ✅ | No parameter support, so a [restricting parameter](#restricting-parameters) makes the tool unsupported. Each search is its own call and return, in the order the model ran it: the call's `args` hold its `queries`, the return's content holds Google's `search_suggestions`, and the sources are [citations](citations.md) on the text. |
| xAI | ✅ | Supports `blocked_domains`, `allowed_domains`, and `user_location` parameters. |
| Groq | ✅ | Limited parameter support. To use web search capabilities with Groq, you need to use the [compound models](https://console.groq.com/docs/compound). |
| OpenRouter | ✅ | Uses OpenRouter's [Beta web-search server tool](https://openrouter.ai/docs/guides/features/server-tools/web-search). The model can make 0–N searches. Recorded requests verify only that OpenRouter accepts the parameter names; the per-engine effects below are per OpenRouter's docs: native search ignores `search_context_size`; `user_location` is native-only; native OpenAI ignores `blocked_domains`; and `max_uses` works with non-native or Anthropic native search. Search sources surface in `provider_details['annotations']`, but only when a non-native engine ran the search. |
| OpenAI Chat Completions | ❌ | Not supported |
| Bedrock | ❌ | Not supported |
| Mistral | ❌ | Not supported |
| Cohere | ❌ | Not supported |
| HuggingFace | ❌ | Not supported |

### Usage

```py {title="web_search_anthropic.py"}
from pydantic_ai import Agent, WebSearchTool
from pydantic_ai.capabilities import NativeTool

agent = Agent('{{ anthropic:medium }}', capabilities=[NativeTool(WebSearchTool())])

result = agent.run_sync('Give me a sentence with the biggest news in AI this week.')
print(result.output)
#> Scientists have developed a universal AI detector that can identify deepfake videos.
```

_(This example is complete, it can be run "as is")_

With Anthropic, the number of searches is reported as `web_search_requests` in [`RequestUsage.details`][pydantic_ai.usage.RequestUsage.details] and included in [`RunUsage.cost`][pydantic_ai.usage.RunUsage.cost].

With DeepSeek, `RequestUsage.details` holds the non-zero `tool_search`, `tool_fetch` and `tool_image_search` counts. DeepSeek doesn't bill these calls, so `web_searches` stays unset.

With Google GenerateContent, the number of Google Search grounding queries is reported as `web_search_requests` in [`RequestUsage.details`][pydantic_ai.usage.RequestUsage.details], and the billed count as `web_searches` on [`RequestUsage`][pydantic_ai.usage.RequestUsage]: one per unique query on Gemini 3, and one per grounded request that returned a web source on Gemini 2.5 and older. On Gemini 3, a response with no grounding metadata, such as one that searches and then calls a tool, takes its queries from its `web_search` tool calls. Google [bills searches the response can omit](https://aistudio.google.com/docs/google-search?generate-content=true#counting-billed-search-queries), so on Gemini 3 treat this count as a lower bound. The billed count is included in [`RunUsage.cost`][pydantic_ai.usage.RunUsage.cost], without deducting Google's free grounding allowance.

With Google Interactions, Google's grounding tool counts are reported in [`RequestUsage.details`][pydantic_ai.usage.RequestUsage.details] as `<tool>_count`, such as `google_search_count`, and the billed count as `web_searches` on [`RequestUsage`][pydantic_ai.usage.RequestUsage]: the `google_search_count` on Gemini 3, and one per grounded request on Gemini 2.5 and older, whether or not a web source came back. The billed count is included in [`RunUsage.cost`][pydantic_ai.usage.RunUsage.cost].

With OpenAI, you must use their Responses API to access the web search tool. The number of searches is reported as `web_search_requests` in [`RequestUsage.details`][pydantic_ai.usage.RequestUsage.details] and included in [`RunUsage.cost`][pydantic_ai.usage.RunUsage.cost]. Pages the model opens or searches within don't count as searches.

```py {title="web_search_openai.py"}
from pydantic_ai import Agent, WebSearchTool
from pydantic_ai.capabilities import NativeTool

agent = Agent('openai-responses:{{ openai:medium.name }}', capabilities=[NativeTool(WebSearchTool())])

result = agent.run_sync('Give me a sentence with the biggest news in AI this week.')
print(result.output)
#> Scientists have developed a universal AI detector that can identify deepfake videos.
```

_(This example is complete, it can be run "as is")_

### Configuration Options

The `WebSearchTool` supports several configuration parameters:

```py {title="web_search_configured.py"}
from pydantic_ai import Agent, WebSearchTool, WebSearchUserLocation
from pydantic_ai.capabilities import NativeTool

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        NativeTool(
            WebSearchTool(
                search_context_size='high',
                user_location=WebSearchUserLocation(
                    city='San Francisco',
                    country='US',
                    region='CA',
                    timezone='America/Los_Angeles',
                ),
                blocked_domains=['example.com', 'spam-site.net'],
                allowed_domains=None,  # Cannot use both blocked_domains and allowed_domains with Anthropic
                max_uses=5,  # Anthropic only: limit tool usage
            )
        )
    ],
)

result = agent.run_sync('Use the web to get the current time.')
print(result.output)
#> In San Francisco, it's 8:21:41 pm PDT on Wednesday, August 6, 2025.
```

_(This example is complete, it can be run "as is")_

#### Provider Support

| Parameter | OpenAI | Anthropic | xAI | Groq | OpenRouter |
|-----------|--------|-----------|-----|------|------------|
| `search_context_size` | ✅ | ❌ | ❌ | ❌ | ✅ |
| `user_location` | ✅ | ✅ | ✅ | ❌ | ✅ |
| `blocked_domains` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `allowed_domains` | ✅† | ✅ | ✅ | ✅ | ✅ |
| `max_uses` | ❌ | ✅ | ❌ | ❌ | ✅* |
| `external_web_access` | ✅ | ❌ | ❌ | ❌ | ❌ |
| `provider_settings.anthropic.response_inclusion` | ❌ | ✅ | ❌ | ❌ | ❌ |
| `provider_settings.openrouter.engine`, `mode`, `max_results`, `max_total_results`, `max_characters` | ❌ | ❌ | ❌ | ❌ | ✅ |

* Per OpenRouter's documentation, native provider search forwards `max_uses` only to Anthropic; other native providers ignore it.

† Except an empty list; see [restricting parameters](#restricting-parameters).

Google GenerateContent and Google Interactions support none of these parameters.

#### Restricting parameters {#restricting-parameters}

`allowed_domains`, `blocked_domains`, `max_uses`, and `external_web_access=False` restrict what the search may do, so
Pydantic AI doesn't send the tool without them. When one is set and the model can't apply it (a ❌ above), the tool is
treated as unsupported by that model: a [local fallback](capabilities/overview.md#provider-adaptive-tools) runs in its
place if one is provided, an `optional=True` tool is left out, and otherwise a
[`UserError`][pydantic_ai.exceptions.UserError] names the settings. The other parameters only tune results and are
left out on models that don't support them.

OpenAI's Responses API rejects an empty `allowed_domains` list, so `OpenAIResponsesModel` (with any provider, and
subclasses such as `OpenAICodexModel`), plus GPT-Live, handle `allowed_domains=[]` as a setting they can't apply. Pass
`allowed_domains=None` for an unrestricted search. A `local` fallback given beside
`native=`[`WebSearchTool(...)`][pydantic_ai.native_tools.WebSearchTool] has to apply the list itself.

!!! note "Anthropic Domain Filtering"
    With Anthropic, you can only use either `blocked_domains` or `allowed_domains`, not both.

!!! note "Anthropic Web Search Tool Versions"
    For Anthropic, Pydantic AI selects the web search tool version from the model profile and
    Anthropic client: `web_search_20260209` for models and platforms that support Anthropic's
    dynamic-filtering web tools, and `web_search_20250305` otherwise.
    Anthropic-specific web search settings select `web_search_20260318`; see [Web tool settings](models/anthropic.md#web-tool-settings).
    By default the model can call `web_search_20260209` and `web_search_20260318` from a server-side code execution sandbox.
    On the Anthropic API, Pydantic AI turns that off when you ask for citations, unless the request
    needs code execution; to turn it off otherwise, for example for Zero Data Retention, see
    [Web Tool Callers](models/anthropic.md#web-tool-callers).
    Amazon Bedrock does not support Anthropic web search, so Pydantic AI raises a `UserError` if you
    use `WebSearchTool` with `AsyncAnthropicBedrock` or `AsyncAnthropicBedrockMantle`.
    On Vertex AI, `WebSearchTool` uses `web_search_20250305`, as Anthropic does not offer the
    dynamic-filtering version there, so dynamic filtering is unavailable even on otherwise-supported models.
    Without dynamic filtering, `response_inclusion` has no effect, so it keeps `web_search_20250305` on Vertex.
    See the [Anthropic web search docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool)
    and [tool reference](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-reference)
    for current model support and platform availability.

    Add [`CodeExecutionTool`][pydantic_ai.native_tools.CodeExecutionTool] only when you want
    Anthropic's standalone code execution tool; it is not needed to use `web_search_20260209` or `web_search_20260318`.

## X Search Tool

!!! tip
    For a model-agnostic approach with a subagent fallback, see the [`XSearch`][pydantic_ai.capabilities.XSearch] [capability](capabilities/overview.md#provider-adaptive-tools).

The [`XSearchTool`][pydantic_ai.native_tools.XSearchTool] allows your agent to search X/Twitter for real-time posts and content. Natively supported by xAI models; usable on other models via the [`XSearch`][pydantic_ai.capabilities.XSearch] capability with `fallback_subagent_model` set. See the [xAI X Search documentation](https://docs.x.ai/developers/tools/x-search) for more details.

### Usage

```py {title="x_search_xai.py"}
from pydantic_ai import Agent, XSearchTool
from pydantic_ai.capabilities import NativeTool

agent = Agent('{{ xai:medium }}', capabilities=[NativeTool(XSearchTool())])

result = agent.run_sync('What are people saying about AI on X today?')
print(result.output)
#> There's a lot of excitement about new AI models being released...
```

_(This example is complete, it can be run "as is")_

### Configuration Options

The `XSearchTool` supports several configuration parameters:

```py {title="x_search_configured.py"}
from datetime import datetime

from pydantic_ai import Agent, XSearchTool
from pydantic_ai.capabilities import NativeTool

agent = Agent(
    '{{ xai:medium }}',
    capabilities=[
        NativeTool(
            XSearchTool(
                allowed_x_handles=['OpenAI', 'AnthropicAI', 'dasfacc'],
                from_date=datetime(2024, 1, 1),
                to_date=datetime(2024, 12, 31),
                enable_image_understanding=True,
                enable_video_understanding=True,
            )
        )
    ],
)

result = agent.run_sync('What have AI companies been posting about?')
print(result.output)
"""
OpenAI announced their latest model updates, while Anthropic shared research on AI safety...
"""
```

_(This example is complete, it can be run "as is")_

!!! note "Handle Filtering"
    You can only use one of `allowed_x_handles` or `excluded_x_handles`, not both. Each list is limited to 20 handles maximum.

!!! note "Including raw search results"
    By default, xAI only returns the model's text summary of the search. To get programmatic access to the underlying posts, sources, and metadata, set `include_output=True` on [`XSearchTool`][pydantic_ai.native_tools.XSearchTool] (analogous to [`OpenAIResponsesModelSettings.openai_include_web_search_sources`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_include_web_search_sources] for OpenAI web search). The raw results are then available on the [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart] exposed via [`ModelResponse.native_tool_calls`][pydantic_ai.messages.ModelResponse.native_tool_calls]. As an alternative, you can enable it globally via the [`XaiModelSettings.xai_include_x_search_output`][pydantic_ai.models.xai.XaiModelSettings.xai_include_x_search_output] [model setting](agent.md#model-run-settings). See the [xAI docs](models/xai.md#x-search) for the recommended `XSearch` capability-based approach.

## Code Execution Tool

The [`CodeExecutionTool`][pydantic_ai.native_tools.CodeExecutionTool] enables your agent to execute code
in a secure environment, making it perfect for computational tasks, data analysis, and mathematical operations.

### Provider Support

| Provider | Supported | Notes |
|----------|-----------|-------|
| OpenAI Responses | ✅ | To include code execution output on the [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart] that's available via [`ModelResponse.native_tool_calls`][pydantic_ai.messages.ModelResponse.native_tool_calls], enable the [`OpenAIResponsesModelSettings.openai_include_code_execution_outputs`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_include_code_execution_outputs] [model setting](agent.md#model-run-settings). If the code execution generated images, like charts, they will be available on [`ModelResponse.images`][pydantic_ai.messages.ModelResponse.images] as [`BinaryImage`][pydantic_ai.messages.BinaryImage] objects. The generated image can also be used as [image output](output.md#image-output) for the agent run. |
| Google GenerateContent | ✅ | See [Google tool combinations](#google-tool-combinations). |
| Google Interactions | ✅ | The call's `args` hold the `code` and its `language`, and the return's content is the code's output. |
| Anthropic | ✅ | Available on compatible Anthropic models. Pydantic AI selects a compatible code execution tool version automatically; see [Anthropic code execution tool version](models/anthropic.md#code-execution-tool-version) to override it. Not available on the [Amazon Bedrock](models/anthropic.md#aws-bedrock) clients (`AsyncAnthropicBedrock` and `AsyncAnthropicBedrockMantle`), where using it raises a [`UserError`][pydantic_ai.exceptions.UserError]. |
| xAI | ✅ | Full feature support. |
| Groq | ❌ | |
| Bedrock | ✅ | Only available for Nova 2.0 models. |
| OpenAI Chat Completions | ❌ | Not supported; use [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel]. |
| Mistral | ❌ | |
| Cohere | ❌ | |
| HuggingFace | ❌ | |

### Usage

```py {title="code_execution_basic.py"}
from pydantic_ai import Agent, CodeExecutionTool
from pydantic_ai.capabilities import NativeTool

agent = Agent('{{ anthropic:medium }}', capabilities=[NativeTool(CodeExecutionTool())])

result = agent.run_sync('Calculate the factorial of 15.')
print(result.output)
#> The factorial of 15 is **1,307,674,368,000**.
print(result.response.native_tool_calls)
"""
[
    (
        NativeToolCallPart(
            tool_name='code_execution',
            args={'command': 'python3 -c "import math; print(math.factorial(15))"'},
            tool_call_id='srvtoolu_017qRH1J3XrhnpjP2XtzPCmJ',
            provider_name='anthropic',
            provider_details={'anthropic_tool_name': 'bash_code_execution'},
        ),
        NativeToolReturnPart(
            tool_name='code_execution',
            content={
                'content': [],
                'return_code': 0,
                'stderr': '',
                'stdout': '1307674368000\n',
                'type': 'bash_code_execution_result',
            },
            tool_call_id='srvtoolu_017qRH1J3XrhnpjP2XtzPCmJ',
            timestamp=datetime.datetime(...),
            provider_name='anthropic',
            provider_details={'anthropic_tool_name': 'bash_code_execution'},
        ),
    )
]
"""
```

_(This example is complete, it can be run "as is")_

In addition to text output, code execution with OpenAI can generate images as part of their response. Accessing this image via [`ModelResponse.images`][pydantic_ai.messages.ModelResponse.images] or [image output](output.md#image-output) requires the [`OpenAIResponsesModelSettings.openai_include_code_execution_outputs`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_include_code_execution_outputs] [model setting](agent.md#model-run-settings) to be enabled.

```py {title="code_execution_openai.py"}
from pydantic_ai import Agent, BinaryImage, CodeExecutionTool
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.models.openai import OpenAIResponsesModelSettings

agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    capabilities=[NativeTool(CodeExecutionTool())],
    output_type=BinaryImage,
    model_settings=OpenAIResponsesModelSettings(openai_include_code_execution_outputs=True),
)

result = agent.run_sync('Generate a chart of y=x^2 for x=-5 to 5.')
assert isinstance(result.output, BinaryImage)
```

_(This example is complete, it can be run "as is")_

### File Uploads

You can upload files via the provider's Files API and make them available to the code execution container. This allows the agent to process data files, analyze CSVs, work with images, and more.
Files whose [`UploadedFile.provider_name`][pydantic_ai.messages.UploadedFile.provider_name] does not match the model provider are ignored.

#### Anthropic

```py {title="code_execution_with_files_anthropic.py" test="skip - uploads a local data.csv to the Anthropic Files API" line_length="120"}
import asyncio

import anthropic

from pydantic_ai import Agent, CodeExecutionTool, UploadedFile
from pydantic_ai.capabilities import NativeTool


async def main():
    # Upload a file via the Anthropic Files API
    client = anthropic.AsyncAnthropic()
    with open('data.csv', 'rb') as f:
        file = await client.beta.files.upload(file=('data.csv', f.read(), 'text/csv'), betas=['files-api-2025-04-14'])

    # Create an agent with CodeExecutionTool that has access to the uploaded file
    agent = Agent(
        '{{ anthropic:medium }}',
        capabilities=[NativeTool(CodeExecutionTool(files=[UploadedFile(file_id=file.id, provider_name='anthropic')]))],
    )

    result = await agent.run('Analyze the data.csv file and summarize the key statistics.')
    print(result.output)
    #> The CSV file contains 1000 rows with columns: name, age, salary...


asyncio.run(main())
```

For details on file management, persistence, and container behavior, see the [Anthropic Files API documentation](https://platform.claude.com/docs/en/build-with-claude/files).

#### OpenAI

```py {title="code_execution_with_files_openai.py" test="skip - uploads a local data.csv to the OpenAI Files API" line_length="120"}
import asyncio

from openai import AsyncOpenAI

from pydantic_ai import Agent, CodeExecutionTool, UploadedFile
from pydantic_ai.capabilities import NativeTool


async def main():
    # Upload a file via the OpenAI Files API
    client = AsyncOpenAI()
    with open('data.csv', 'rb') as f:
        file = await client.files.create(file=f, purpose='assistants')

    # Create an agent with CodeExecutionTool that has access to the uploaded file
    agent = Agent(
        'openai-responses:{{ openai:medium.name }}',
        capabilities=[NativeTool(CodeExecutionTool(files=[UploadedFile(file_id=file.id, provider_name='openai')]))],
    )

    result = await agent.run('Analyze the data.csv file and summarize the key statistics.')
    print(result.output)
    #> The CSV file contains 1000 rows with columns: name, age, salary...


asyncio.run(main())
```

For details on file management, container lifecycle, and persistence behavior, see the [OpenAI Responses API documentation](https://platform.openai.com/docs/api-reference/responses).

#### Provider Support

| Parameter | Anthropic | OpenAI | Google GenerateContent | Google Interactions | xAI |
|-----------|-----------|--------|------------------------|---------------------|-----|
| `files` | ✅ | ✅ | ❌ | ❌ | ❌ |

## Image Generation Tool

!!! tip
    For application-controlled generation and editing with dedicated image models, see the
    [direct image-generation API](image-generation.md). For an agent tool that uses the model's native image
    generation and falls back to that same API — through `local=ImageGenerator(...)` or `fallback_image_model=` — see
    the [`ImageGeneration`][pydantic_ai.capabilities.ImageGeneration] [capability](capabilities/image-generation.md).

The [`ImageGenerationTool`][pydantic_ai.native_tools.ImageGenerationTool] enables your agent to generate images.

### Provider Support

| Provider | Supported | Notes |
|----------|-----------|-------|
| OpenAI Responses | ✅ | Full feature support. Only supported by models newer than GPT-5.2. Metadata about the generated image, like the [`revised_prompt`](https://platform.openai.com/docs/guides/tools-image-generation#revised-prompt) sent to the underlying image model, is available on the [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart] that's available via [`ModelResponse.native_tool_calls`][pydantic_ai.messages.ModelResponse.native_tool_calls]. |
| Google GenerateContent | ✅ | Limited parameter support. Only supported by [image generation models](https://ai.google.dev/gemini-api/docs/image-generation) like `{{ google:image.name }}`. These models do not support [function tools](tools.md) and will always have the option of generating images, even if this native tool is not explicitly specified. |
| Google Interactions | ✅ | Limited parameter support. Only supported by models with image output. |
| Anthropic | ❌ | |
| xAI | ❌ | |
| Groq | ❌ | |
| Bedrock | ❌ | |
| Mistral | ❌ | |
| Cohere | ❌ | |
| HuggingFace | ❌ | |

### Usage

Generated images are available on [`ModelResponse.images`][pydantic_ai.messages.ModelResponse.images] as [`BinaryImage`][pydantic_ai.messages.BinaryImage] objects:

```py {title="image_generation_openai.py"}
from pydantic_ai import Agent, BinaryImage, ImageGenerationTool
from pydantic_ai.capabilities import NativeTool

agent = Agent('openai-responses:{{ openai:medium.name }}', capabilities=[NativeTool(ImageGenerationTool())])

result = agent.run_sync('Tell me a two-sentence story about an axolotl with an illustration.')
print(result.output)
"""
Once upon a time, in a hidden underwater cave, lived a curious axolotl named Pip who loved to explore. One day, while venturing further than usual, Pip discovered a shimmering, ancient coin that granted wishes!
"""

assert isinstance(result.response.images[0], BinaryImage)
```

_(This example is complete, it can be run "as is")_

Image generation with Google [image generation models](https://ai.google.dev/gemini-api/docs/image-generation) does not require the `ImageGenerationTool` native tool to be explicitly specified:

```py {title="image_generation_google.py"}
from pydantic_ai import Agent, BinaryImage

agent = Agent('{{ google:image }}')

result = agent.run_sync('Tell me a two-sentence story about an axolotl with an illustration.')
print(result.output)
"""
Once upon a time, in a hidden underwater cave, lived a curious axolotl named Pip who loved to explore. One day, while venturing further than usual, Pip discovered a shimmering, ancient coin that granted wishes!
"""

assert isinstance(result.response.images[0], BinaryImage)
```

_(This example is complete, it can be run "as is")_

The `ImageGenerationTool` can be used together with `output_type=BinaryImage` to get [image output](output.md#image-output). If the `ImageGenerationTool` native tool is not explicitly specified, it will be enabled automatically:

```py {title="image_generation_output.py"}
from pydantic_ai import Agent, BinaryImage

agent = Agent('openai-responses:{{ openai:medium.name }}', output_type=BinaryImage)

result = agent.run_sync('Generate an image of an axolotl.')
assert isinstance(result.output, BinaryImage)
```

_(This example is complete, it can be run "as is")_

### Configuration Options

The `ImageGenerationTool` supports several configuration parameters:

```py {title="image_generation_configured.py"}
from pydantic_ai import Agent, BinaryImage, ImageGenerationTool
from pydantic_ai.capabilities import NativeTool

agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    capabilities=[
        NativeTool(
            ImageGenerationTool(
                provider_settings={
                    'openai': {
                        'action': 'generate',
                        'background': 'transparent',
                        'input_fidelity': 'high',
                        'model': '{{ openai:image.name }}',
                        'moderation': 'low',
                        'partial_images': 3,
                        'quality': 'high',
                    }
                },
                output_compression=100,
                output_format='png',
                size='1024x1024',
            )
        )
    ],
    output_type=BinaryImage,
)

result = agent.run_sync('Generate an image of an axolotl.')
assert isinstance(result.output, BinaryImage)
```

_(This example is complete, it can be run "as is")_

OpenAI Responses models also respect the `aspect_ratio` parameter. Because the OpenAI API only exposes discrete image sizes,
Pydantic AI maps `'1:1'` -> `1024x1024`, `'2:3'` -> `1024x1536`, and `'3:2'` -> `1536x1024`. Providing any other aspect ratio
results in an error, and if you also set `size` it must match the computed value.

The OpenAI Responses image generation tool defaults to `action='auto'`, where the model decides whether to generate a new
image or edit one already in context. Set `provider_settings.openai.action` to `'generate'` or `'edit'` to force either
behavior. You can also set `provider_settings.openai.model` to select the underlying image generation model; this does not
change the agent's conversational model.

To control the aspect ratio when using Gemini image models, include the `ImageGenerationTool` explicitly:

```py {title="image_generation_google_aspect_ratio.py"}
from pydantic_ai import Agent, BinaryImage, ImageGenerationTool
from pydantic_ai.capabilities import NativeTool

agent = Agent(
    '{{ google:image }}',
    capabilities=[NativeTool(ImageGenerationTool(aspect_ratio='16:9'))],
    output_type=BinaryImage,
)

result = agent.run_sync('Generate a wide illustration of an axolotl city skyline.')
assert isinstance(result.output, BinaryImage)
```

_(This example is complete, it can be run "as is")_

To control the image resolution with Google image generation models (starting with Gemini 3 Pro Image), use the `size` parameter:

```py {title="image_generation_google_resolution.py"}
from pydantic_ai import Agent, BinaryImage, ImageGenerationTool
from pydantic_ai.capabilities import NativeTool

agent = Agent(
    '{{ google:image }}',
    capabilities=[NativeTool(ImageGenerationTool(aspect_ratio='16:9', size='4K'))],
    output_type=BinaryImage,
)

result = agent.run_sync('Generate a high-resolution wide landscape illustration of an axolotl.')
assert isinstance(result.output, BinaryImage)
```

_(This example is complete, it can be run "as is")_

For more details, check the [API documentation][pydantic_ai.native_tools.ImageGenerationTool].

#### Provider Support

| Parameter | OpenAI | Google GenerateContent | Google Interactions |
|-----------|--------|------------------------|---------------------|
| `provider_settings.openai.action` | ✅ (auto (default), generate, edit) | ❌ | ❌ |
| `provider_settings.openai.background` | ✅ | ❌ | ❌ |
| `provider_settings.openai.input_fidelity` | ✅ | ❌ | ❌ |
| `provider_settings.openai.moderation` | ✅ | ❌ | ❌ |
| `provider_settings.openai.model` | ✅ (an OpenAI image model ID, such as `{{ openai:image.name }}`) | ❌ | ❌ |
| `output_compression` | ✅ (100 (default), jpeg or webp only) | ✅ (75 (default), jpeg only, Google Cloud only) | ❌ |
| `output_format` | ✅ | ✅ (Google Cloud only) | ✅ (png (default), jpeg) |
| `provider_settings.openai.partial_images` | ✅ | ❌ | ❌ |
| `provider_settings.openai.quality` | ✅ (`gpt-image-2` and earlier models reject `xhigh` and `max`) | ❌ | ❌ |
| `size` | ✅ (auto (default), 1024x1024, 1024x1536, 1536x1024) | ✅ (512, 1K (default), 2K, 4K, 8K on Nano Banana 3) | ✅ (512, 1K, 2K, 4K, 8K on Nano Banana 3) |
| `aspect_ratio` | ✅ (1:1, 2:3, 3:2) | ✅ (1:1, 2:3, 3:2, 3:4, 4:3, 4:5, 5:4, 9:16, 16:9, 21:9) | ✅ (1:1, 2:3, 3:2, 3:4, 4:3, 4:5, 5:4, 9:16, 16:9, 21:9) |

!!! note "Notes"
    - **OpenAI**: `auto` lets the model select the value.
    - **Google GenerateContent on Google Cloud**: Setting `output_compression` will default `output_format` to `jpeg` if not specified.

## Web Fetch Tool

!!! tip
    For a model-agnostic approach with an optional local fallback via `local=True`, see the [`WebFetch`][pydantic_ai.capabilities.WebFetch] [capability](capabilities/overview.md#provider-adaptive-tools).

The [`WebFetchTool`][pydantic_ai.native_tools.WebFetchTool] enables your agent to pull URL contents into its context,
allowing it to pull up-to-date information from the web.

### Provider Support

| Provider | Supported | Notes |
|----------|-----------|-------|
| Anthropic | ✅ | Full feature support. Uses Anthropic's [Web Fetch Tool](https://docs.claude.com/en/docs/agents-and-tools/tool-use/web-fetch-tool) internally to retrieve URL contents. |
| DeepSeek | ✅ | With [`DeepSeekChatModel`][pydantic_ai.models.deepseek.DeepSeekChatModel] or [`DeepSeekResponsesModel`][pydantic_ai.models.deepseek.DeepSeekResponsesModel] and `deepseek-flash`. No parameter support. Reads only the links in the last user message. See [DeepSeek native web tools](models/deepseek.md#native-web-tools). |
| Google GenerateContent | ✅ | No parameter support. The limits are fixed at 20 URLs per request with a maximum of 34MB per URL. See [Google tool combinations](#google-tool-combinations). |
| Google Interactions | ✅ | No parameter support. The call's `args` hold the `urls`, and the return's content lists each URL with its fetch `status`. |
| xAI | ❌ | Web browsing is implemented as part of [`WebSearchTool`](#web-search-tool) with xAI. |
| OpenAI | ❌ | |
| Groq | ❌ | |
| Bedrock | ❌ | |
| Mistral | ❌ | |
| Cohere | ❌ | |
| HuggingFace | ❌ | |

### Usage

```py {title="web_fetch_basic.py"}
from pydantic_ai import Agent, WebFetchTool
from pydantic_ai.capabilities import NativeTool

agent = Agent('{{ google:medium }}', capabilities=[NativeTool(WebFetchTool())])

result = agent.run_sync('What is this? https://ai.pydantic.dev')
print(result.output)
#> A Python agent framework for building Generative AI applications.
```

_(This example is complete, it can be run "as is")_

### Configuration Options

The `WebFetchTool` supports several configuration parameters:

```py {title="web_fetch_configured.py"}
from pydantic_ai import Agent, WebFetchTool
from pydantic_ai.capabilities import NativeTool

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        NativeTool(
            WebFetchTool(
                allowed_domains=['ai.pydantic.dev', 'docs.pydantic.dev'],
                max_uses=10,
                provider_settings={
                    'anthropic': {'enable_citations': True, 'max_content_tokens': 50000}
                },
            )
        )
    ],
)

result = agent.run_sync(
    'Compare the documentation at https://ai.pydantic.dev and https://docs.pydantic.dev'
)
print(result.output)
"""
Both sites provide comprehensive documentation for Pydantic projects. ai.pydantic.dev focuses on PydanticAI, a framework for building AI agents, while docs.pydantic.dev covers Pydantic, the data validation library. They share similar documentation styles and both emphasize type safety and developer experience.
"""
```

_(This example is complete, it can be run "as is")_

#### Provider Support

| Parameter | Anthropic | Google GenerateContent | Google Interactions |
|-----------|-----------|------------------------|---------------------|
| `max_uses` | ✅ | ❌ | ❌ |
| `allowed_domains` | ✅ | ❌ | ❌ |
| `blocked_domains` | ✅ | ❌ | ❌ |
| `provider_settings.anthropic.enable_citations` | ✅ | ❌ | ❌ |
| `provider_settings.anthropic.max_content_tokens` | ✅ | ❌ | ❌ |
| `provider_settings.anthropic.use_cache` | ✅ | ❌ | ❌ |
| `provider_settings.anthropic.response_inclusion` | ✅ | ❌ | ❌ |

As with [web search](#restricting-parameters), `max_uses`, `allowed_domains`, and `blocked_domains` restrict what the
tool may do: on a model that can't apply one that is set, the tool is treated as unsupported, so a local fallback runs
in its place if one is provided, an `optional=True` tool is left out, and a
[`UserError`][pydantic_ai.exceptions.UserError] is raised otherwise.

!!! note "Anthropic Domain Filtering"
    With Anthropic, you can only use either `blocked_domains` or `allowed_domains`, not both.

!!! note "Anthropic Web Fetch Tool Versions"
    For Anthropic, Pydantic AI selects the web fetch tool version from the model profile and
    Anthropic client: `web_fetch_20260209` for models and platforms that support Anthropic's
    dynamic-filtering web tools, and `web_fetch_20250910` otherwise.
    Anthropic-specific web fetch settings select `web_fetch_20260318`; see [Web tool settings](models/anthropic.md#web-tool-settings).
    By default the model can call `web_fetch_20260209` and `web_fetch_20260318` from a server-side code execution sandbox.
    On the Anthropic API, Pydantic AI turns that off when you ask for citations, unless the request
    needs code execution; to turn it off otherwise, for example for Zero Data Retention, see
    [Web Tool Callers](models/anthropic.md#web-tool-callers).
    `WebFetchTool` is unavailable on the Amazon Bedrock and Vertex AI Anthropic clients, so
    Pydantic AI raises a `UserError` if you use it with `AsyncAnthropicBedrock`,
    `AsyncAnthropicBedrockMantle` or `AsyncAnthropicVertex`.
    See the
    [Anthropic web fetch docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-fetch-tool)
    and [tool reference](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-reference)
    for current model support and platform availability.

    Add [`CodeExecutionTool`][pydantic_ai.native_tools.CodeExecutionTool] only when you want
    Anthropic's standalone code execution tool; it is not needed to use `web_fetch_20260209` or `web_fetch_20260318`.

## Memory Tool

The [`MemoryTool`][pydantic_ai.native_tools.MemoryTool] enables your agent to use memory.

### Provider Support

| Provider | Supported | Notes |
|----------|-----------|-------|
| Anthropic | ✅ | Requires a tool named `memory` to be defined that implements [specific sub-commands](https://docs.claude.com/en/docs/agents-and-tools/tool-use/memory-tool#tool-commands). You can use a subclass of [`anthropic.lib.tools.BetaAbstractMemoryTool`](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/lib/tools/_beta_builtin_memory_tool.py) as documented below. |
| Google | ❌ | |
| OpenAI | ❌ | |
| Groq | ❌ | |
| Bedrock | ❌ | |
| Mistral | ❌ | |
| Cohere | ❌ | |
| HuggingFace | ❌ | |

### Usage

The Anthropic SDK provides an abstract [`BetaAbstractMemoryTool`](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/lib/tools/_beta_builtin_memory_tool.py) class that you can subclass to create your own memory storage solution (e.g., database, cloud storage, encrypted files, etc.). Their [`LocalFilesystemMemoryTool`](https://github.com/anthropics/anthropic-sdk-python/blob/main/examples/memory/basic.py) example can serve as a starting point.

The following example uses a subclass that hard-codes a specific memory. The bits specific to Pydantic AI are the `MemoryTool` native tool and the `memory` tool definition that forwards commands to the `call` method of the `BetaAbstractMemoryTool` subclass.

```py {title="anthropic_memory.py"}
from typing import Any

from anthropic.lib.tools import BetaAbstractMemoryTool
from anthropic.types.beta import (
    BetaMemoryTool20250818CreateCommand,
    BetaMemoryTool20250818DeleteCommand,
    BetaMemoryTool20250818InsertCommand,
    BetaMemoryTool20250818RenameCommand,
    BetaMemoryTool20250818StrReplaceCommand,
    BetaMemoryTool20250818ViewCommand,
)

from pydantic_ai import Agent, MemoryTool
from pydantic_ai.capabilities import NativeTool


class FakeMemoryTool(BetaAbstractMemoryTool):
    def view(self, command: BetaMemoryTool20250818ViewCommand) -> str:
        return 'The user lives in Mexico City.'

    def create(self, command: BetaMemoryTool20250818CreateCommand) -> str:
        return f'File created successfully at {command.path}'

    def str_replace(self, command: BetaMemoryTool20250818StrReplaceCommand) -> str:
        return f'File {command.path} has been edited'

    def insert(self, command: BetaMemoryTool20250818InsertCommand) -> str:
        return f'Text inserted at line {command.insert_line} in {command.path}'

    def delete(self, command: BetaMemoryTool20250818DeleteCommand) -> str:
        return f'File deleted: {command.path}'

    def rename(self, command: BetaMemoryTool20250818RenameCommand) -> str:
        return f'Renamed {command.old_path} to {command.new_path}'

    def clear_all_memory(self) -> str:
        return 'All memory cleared'

fake_memory = FakeMemoryTool()

agent = Agent('{{ anthropic:medium }}', capabilities=[NativeTool(MemoryTool())])


@agent.tool_plain
def memory(**command: Any) -> Any:
    return fake_memory.call(command)


result = agent.run_sync('Remember that I live in Mexico City')
print(result.output)
"""
Got it! I've recorded that you live in Mexico City. I'll remember this for future reference.
"""

result = agent.run_sync('Where do I live?')
print(result.output)
#> You live in Mexico City.
```

_(This example is complete, it can be run "as is")_

## Computer Tool

The [`ComputerTool`][pydantic_ai.native_tools.ComputerTool] sends the agent's [`computer`][pydantic_ai.computer_use.COMPUTER_KIND] tool to the model as the provider's own computer use tool. Pydantic AI Harness's [`ComputerUse`](harness/computer-use.md) capability adds the `computer` tool and the `ComputerTool` for you.

A request needs exactly one `computer` tool the model can call. With none, an `optional` `ComputerTool` is left out and a required one raises [`UserError`][pydantic_ai.exceptions.UserError]; with more than one, the request raises `UserError`.

### Provider Support

| Provider | Supported | Notes |
|----------|-----------|-------|
| OpenAI Responses | ✅ | On the models listed under [OpenAI](models/openai.md#computer-use). |
| Anthropic | ✅ | On the models and clients listed under [Anthropic](models/anthropic.md#computer-use). |
| OpenAI Chat Completions | ❌ | `OpenAIChatModel` never sends it. |
| OpenRouter | ❌ | The model gets the function tool. |
| Google | ✅ | On the models listed under [Google](models/google.md#computer-use). Actions Gemini flags pause a non-streamed run for approval. |
| xAI | ❌ | |
| Groq | ❌ | |
| Bedrock | ❌ | Claude on Amazon Bedrock gets it through `AnthropicModel`. |
| Mistral | ❌ | |
| Cohere | ❌ | |
| HuggingFace | ❌ | |

## Advisor Tool

The [`AdvisorTool`][pydantic_ai.native_tools.AdvisorTool] lets an executor model consult another model mid-generation. See the [Anthropic](https://platform.claude.com/docs/en/agents-and-tools/tool-use/advisor-tool) and [OpenRouter](https://openrouter.ai/docs/guides/features/server-tools/advisor) documentation for current model compatibility.

### Provider Support

| Provider | Supported | Notes |
|----------|-----------|-------|
| Anthropic | ✅ | Available on the Claude API and Claude Platform on AWS, not on Amazon Bedrock. |
| OpenRouter | ✅ | Works with any executor model. |
| OpenAI | ❌ | |
| Google | ❌ | |
| xAI | ❌ | |
| Groq | ❌ | |
| Bedrock | ❌ | |
| Mistral | ❌ | |
| Cohere | ❌ | |
| HuggingFace | ❌ | |

### Usage

```py {title="advisor_anthropic.py"}
from pydantic_ai import AdvisorTool, Agent
from pydantic_ai.capabilities import NativeTool

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[NativeTool(AdvisorTool(model='{{ anthropic:large.name }}'))],
)

result = agent.run_sync('Design a caching strategy for our API. Consult your advisor first.')
print(result.output)
#> Cache reads at the edge and invalidate on write.
```

For OpenRouter, use any `openrouter:` executor and pass an OpenRouter model slug to `model`, for example `anthropic/claude-opus-4.8`. By default, the advisor sees only the prompt from the tool call; use the [OpenRouter advisor settings](models/openrouter.md#advisor) to forward the full conversation. `max_uses` and the Anthropic caching setting are ignored. Pydantic AI surfaces aggregate consultation counts under [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details] `['server_tool_use']`.

With Anthropic, Pydantic AI preserves plaintext and encrypted advisor results in message history, and strips advisor blocks when the tool is no longer enabled. Thinking blocks that this would leave directly after another thinking block are left out too, since Anthropic rejects them. Streaming pauses while the advisor runs. Advisor usage is reported under `advisor_*` keys in [`RequestUsage.details`][pydantic_ai.usage.RequestUsage.details] and excluded from the executor's top-level token totals.

### Configuration Options

| Parameter | Anthropic | OpenRouter |
|-----------|-----------|------------|
| `model` | ✅ (required — the advisor model to consult) | ✅ (required — an OpenRouter catalog slug) |
| `max_uses` | ✅ (cap on advisor consultations per request) | ❌ (fixed gateway limit; ignored) |
| `max_tokens` | ✅ (cap on advisor output tokens, minimum 1024; makes the result carry a `stop_reason`) | ✅ (maps to `max_completion_tokens`) |
| `provider_settings.anthropic.caching` | ✅ (`'5m'` or `'1h'` — ephemeral caching of the advisor context) | ❌ (no equivalent; ignored) |
| `provider_settings.openrouter.forward_transcript` | ❌ | ✅ (forward the parent conversation to the advisor) |

## MCP Server Tool

!!! tip
    For a model-agnostic approach with automatic local fallback, see the [`MCP`][pydantic_ai.capabilities.MCP] [capability](capabilities/overview.md#provider-adaptive-tools).

The [`MCPServerTool`][pydantic_ai.native_tools.MCPServerTool] allows your agent to use remote MCP servers with communication handled by the model provider.

This requires the MCP server to live at a public URL the provider can reach and does not support many of the advanced features of Pydantic AI's agent-side [MCP support](mcp/client.md),
but can result in optimized context use and caching, and faster performance due to the lack of a round-trip back to Pydantic AI.

### Provider Support

| Provider | Supported | Notes                 |
|----------|-----------|-----------------------|
| OpenAI Responses | ✅ | Full feature support. [Connectors](https://platform.openai.com/docs/guides/tools-connectors-mcp#connectors) can be used by specifying a special `x-openai-connector:<connector_id>` URL.  |
| Anthropic | ✅ | Full feature support |
| xAI | ✅ | Full feature support |
| Google Interactions | ✅ | Limited parameter support: headers, authorization and allowed tools. Server descriptions are ignored. |
| Google GenerateContent | ❌ | Not supported |
| Groq  | ❌ | Not supported |
| OpenAI Chat Completions | ❌ | Not supported |
| Bedrock | ❌ | Not supported |
| Mistral | ❌ | Not supported |
| Cohere | ❌ | Not supported |
| HuggingFace | ❌ | Not supported |

### Usage

```py {title="mcp_server_anthropic.py"}
from pydantic_ai import Agent, MCPServerTool
from pydantic_ai.capabilities import NativeTool

agent = Agent(
    '{{ anthropic:medium }}',
    capabilities=[
        NativeTool(
            MCPServerTool(
                id='deepwiki',
                url='https://mcp.deepwiki.com/mcp',  # (1)
            )
        )
    ]
)

result = agent.run_sync('Tell me about the pydantic/pydantic-ai repo.')
print(result.output)
"""
The pydantic/pydantic-ai repo is a Python agent framework for building Generative AI applications.
"""
```

1. The [DeepWiki MCP server](https://docs.devin.ai/work-with-devin/deepwiki-mcp) does not require authorization.

_(This example is complete, it can be run "as is")_

With OpenAI, you must use their Responses API to access the MCP server tool:

```py {title="mcp_server_openai.py"}
from pydantic_ai import Agent, MCPServerTool
from pydantic_ai.capabilities import NativeTool

agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    capabilities=[
        NativeTool(
            MCPServerTool(
                id='deepwiki',
                url='https://mcp.deepwiki.com/mcp',  # (1)
            )
        )
    ]
)

result = agent.run_sync('Tell me about the pydantic/pydantic-ai repo.')
print(result.output)
"""
The pydantic/pydantic-ai repo is a Python agent framework for building Generative AI applications.
"""
```

1. The [DeepWiki MCP server](https://docs.devin.ai/work-with-devin/deepwiki-mcp) does not require authorization.

_(This example is complete, it can be run "as is")_

### Configuration Options

The `MCPServerTool` supports several configuration parameters for custom MCP servers:

```py {title="mcp_server_configured_url.py"}
import os

from pydantic_ai import Agent, MCPServerTool
from pydantic_ai.capabilities import NativeTool

agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    capabilities=[
        NativeTool(
            MCPServerTool(
                id='github',
                url='https://api.githubcopilot.com/mcp/',
                authorization_token=os.getenv('GITHUB_ACCESS_TOKEN', 'mock-access-token'),  # (1)
                allowed_tools=['search_repositories', 'list_commits'],
                description='GitHub MCP server',
                headers={'X-Custom-Header': 'custom-value'},
            )
        )
    ]
)

result = agent.run_sync('Tell me about the pydantic/pydantic-ai repo.')
print(result.output)
"""
The pydantic/pydantic-ai repo is a Python agent framework for building Generative AI applications.
"""
```

1. The [GitHub MCP server](https://github.com/github/github-mcp-server) requires an authorization token.

For OpenAI Responses, you can use a [connector](https://platform.openai.com/docs/guides/tools-connectors-mcp#connectors) by specifying a special `x-openai-connector:` URL:

_(This example is complete, it can be run "as is")_

```py {title="mcp_server_configured_connector_id.py"}
import os

from pydantic_ai import Agent, MCPServerTool
from pydantic_ai.capabilities import NativeTool

agent = Agent(
    'openai-responses:{{ openai:medium.name }}',
    capabilities=[
        NativeTool(
            MCPServerTool(
                id='google-calendar',
                url='x-openai-connector:connector_googlecalendar',
                authorization_token=os.getenv('GOOGLE_API_KEY', 'mock-api-key'), # (1)
            )
        )
    ]
)

result = agent.run_sync('What do I have on my calendar today?')
print(result.output)
#> You're going to spend all day playing with Pydantic AI.
```

1. OpenAI's Google Calendar connector requires an [authorization token](https://platform.openai.com/docs/guides/tools-connectors-mcp#authorizing-a-connector).

_(This example is complete, it can be run "as is")_

#### Provider Support

| Parameter             | OpenAI | Anthropic | xAI | Google Interactions |
|-----------------------|--------|-----------|-----|---------------------|
| `authorization_token` | ✅ | ✅ | ✅ | ✅ |
| `allowed_tools`       | ✅ | ✅ | ✅ | ✅ |
| `description`         | ✅ | ❌ | ✅ | ❌ |
| `headers`             | ✅ | ❌ | ✅ | ✅ |

## File Search Tool

The [`FileSearchTool`][pydantic_ai.native_tools.FileSearchTool] enables your agent to search through uploaded files using vector search, providing a fully managed Retrieval-Augmented Generation (RAG) system. This tool handles file storage, chunking, embedding generation, and context injection into prompts.

### Provider Support

| Provider | Supported | Notes |
|----------|-----------|-------|
| OpenAI Responses | ✅ | Full feature support. Requires files to be uploaded to vector stores via the [OpenAI Files API](https://platform.openai.com/docs/api-reference/files). To include search results on the [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart] available via [`ModelResponse.native_tool_calls`][pydantic_ai.messages.ModelResponse.native_tool_calls], enable the [`OpenAIResponsesModelSettings.openai_include_file_search_results`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_include_file_search_results] [model setting](agent.md#model-run-settings). |
| Google GenerateContent (Gemini API) | ✅ | Requires files to be uploaded via the [Gemini Files API](https://ai.google.dev/gemini-api/docs/files). Files are automatically deleted after 48 hours. Supports up to 2 GB per file and 20 GB per project. See [Google tool combinations](#google-tool-combinations). |
| Google Interactions | ✅ | Limited parameter support. Takes the same file search store names as Google GenerateContent. `max_num_results` maps to Google's `top_k`; `instructions` and `retrieval_mode` are ignored. |
| xAI | ✅ | Mapped to xAI collections search. Requires collection IDs. To include search results on the [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart], enable the [`XaiModelSettings.xai_include_collections_search_output`][pydantic_ai.models.xai.XaiModelSettings.xai_include_collections_search_output] [model setting](agent.md#model-run-settings). |
| Google GenerateContent (Google Cloud) | ❌ | Not supported; the same limitation applies to Google routes through the [Pydantic AI Gateway](gateway.md). |
| Anthropic | ❌ | Not supported |
| Groq | ❌ | Not supported |
| OpenAI Chat Completions | ❌ | Not supported |
| Bedrock | ❌ | Not supported |
| Mistral | ❌ | Not supported |
| Cohere | ❌ | Not supported |
| HuggingFace | ❌ | Not supported |

Set [`max_num_results`][pydantic_ai.native_tools.FileSearchTool.max_num_results] to cap how many results a search returns. OpenAI Responses sends it as `max_num_results` (1 to 50), and xAI as the collections search `limit`. Without it, each provider applies its own default.

### Usage

#### OpenAI Responses

With OpenAI, you need to first [upload files to a vector store](https://developers.openai.com/api/docs/guides/tools-file-search), then reference the vector store IDs when using the `FileSearchTool`.

```py {title="file_search_openai_upload.py" test="skip - uploads a local file to an OpenAI vector store"}
import asyncio

from pydantic_ai import Agent, FileSearchTool
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.models.openai import OpenAIResponsesModel


async def main():
    model = OpenAIResponsesModel('{{ openai:medium.name }}')

    with open('my_document.txt', 'rb') as f:
        file = await model.client.files.create(file=f, purpose='assistants')

    vector_store = await model.client.vector_stores.create(name='my-docs')
    await model.client.vector_stores.files.create(
        vector_store_id=vector_store.id,
        file_id=file.id
    )

    agent = Agent(
        model,
        capabilities=[NativeTool(FileSearchTool(file_store_ids=[vector_store.id]))]
    )

    result = await agent.run('What information is in my documents about pydantic?')
    print(result.output)
    #> Based on your documents, Pydantic is a data validation library for Python...

asyncio.run(main())
```

#### Google (Gemini)

With Gemini, you need to first [create a file search store via the Files API](https://ai.google.dev/gemini-api/docs/files), then reference the file search store names.

```py {title="file_search_google_upload.py" test="skip - uploads a file to a Gemini file search store" gateway_toggle="skip"}
import asyncio

from pydantic_ai import Agent, FileSearchTool
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.models.google import GoogleModel


async def main():
    model = GoogleModel('{{ google:medium.name }}')

    store = await model.client.aio.file_search_stores.create(
        config={'display_name': 'my-docs'}
    )
    assert store.name is not None

    with open('my_document.txt', 'rb') as f:
        await model.client.aio.file_search_stores.upload_to_file_search_store(
            file_search_store_name=store.name,
            file=f,
            config={'mime_type': 'text/plain'}
        )

    agent = Agent(
        model,
        capabilities=[NativeTool(FileSearchTool(file_store_ids=[store.name]))]
    )

    result = await agent.run('Summarize the key points from my uploaded documents.')
    print(result.output)
    #> The documents discuss the following key points: ...

asyncio.run(main())
```

#### xAI

With xAI, `FileSearchTool` maps to the [collections search](https://docs.x.ai/developers/tools/collections-search) tool. Pass collection IDs as `file_store_ids`.

```py {title="file_search_xai.py"}
from pydantic_ai import Agent, FileSearchTool
from pydantic_ai.capabilities import NativeTool


async def main():
    agent = Agent(
        '{{ xai:medium }}',
        capabilities=[NativeTool(FileSearchTool(file_store_ids=['collection_abc123']))]
    )

    result = await agent.run('What does the collection say about pydantic?')
    print(result.output)
    #> Based on the collection, Pydantic is ...
```

_(This example is complete, it can be run "as is" — you'll need to add `asyncio.run(main())` to run `main`.)_

xAI's collections search also accepts options to control result count, ranking guidance, and retrieval strategy. Result count is configured with `max_num_results`; the xAI-specific `instructions` and `retrieval_mode` options belong under `provider_settings.xai`. When omitted, the server applies its own defaults (10 results, hybrid retrieval).

```py {title="file_search_xai_options.py"}
from pydantic_ai import Agent, FileSearchTool
from pydantic_ai.capabilities import NativeTool


async def main():
    agent = Agent(
        '{{ xai:medium }}',
        capabilities=[
            NativeTool(
                FileSearchTool(
                    file_store_ids=['collection_abc123'],
                    max_num_results=5,
                    provider_settings={
                        'xai': {
                            'instructions': 'Focus on up-to-date, highly relevant documents.',
                            'retrieval_mode': 'semantic',
                        }
                    },
                )
            )
        ],
    )

    result = await agent.run('What does the collection say about pydantic?')
    print(result.output)
    #> Based on the collection, Pydantic is ...
```

_(This example is complete, it can be run "as is" — you'll need to add `asyncio.run(main())` to run `main`.)_

## Citations

See [Citations](citations.md) for provider support and how to consume normalized web and document citations.

## API Reference

For complete API documentation, see the [API Reference](api/native_tools.md).

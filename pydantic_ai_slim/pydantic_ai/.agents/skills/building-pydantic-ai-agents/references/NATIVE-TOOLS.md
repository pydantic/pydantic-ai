# Native Tools

Read this file when the user wants provider-native tools such as web search, web fetch, code execution, memory, or file search.

Prefer provider-adaptive capabilities like `WebSearch()`, `WebFetch()`, `MCP()`, or `ImageGeneration()` when the user wants a provider-agnostic solution. Use native tools directly when they explicitly want provider-native behavior or provider-specific configuration.

## Give My Agent Web Search or Code Execution

Native tools are wrapped in [`NativeTool`][pydantic_ai.capabilities.NativeTool] and passed via `capabilities=[...]`.

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.native_tools import WebSearchTool

agent = Agent('openai-responses:gpt-5.2', name='web_search_agent', capabilities=[NativeTool(WebSearchTool())])
result = agent.run_sync('Give me a sentence with the biggest news in AI this week.')
print(result.output)
```

For OpenAI web search, use the Responses API model prefix (`openai-responses:`), not `openai:`.
Set `external_web_access=False` on `WebSearch` or `WebSearchTool` to restrict OpenAI Responses web search to cached
or indexed content.

For DeepSeek native web search and fetch, use `DeepSeekChatModel` or `DeepSeekResponsesModel` with `deepseek-flash`, not the `deepseek:` prefix, and pass the complete history back to reuse signed page context. Beside function tools, DeepSeek can skip the search or the read; use a local fallback with `native=False` there.

Restricting settings (`allowed_domains`, `blocked_domains`, `max_uses`, and `external_web_access=False` on web search;
the first three on web fetch) are not dropped silently. On a model whose native tool can't apply one that is set
(Gemini and DeepSeek's `deepseek-flash` web tools apply none), the tool counts as unsupported: a local fallback runs in its place if one is configured, an
`optional=True` tool is left out, and `UserError` is raised otherwise. `OpenAIResponsesModel` (with any provider, and subclasses
such as `OpenAICodexModel`), plus GPT-Live, can't apply an empty `allowed_domains`, so it counts the same way. Domain filters set on `WebFetch` itself leave only
the bundled `local=True` tool as a fallback, because a `local` tool of your own doesn't receive them. With `native=False`, they
raise `UserError` at construction beside your own tool. To fall back to your own tool, set the filters on the native tool
only, `WebFetch(native=WebFetchTool(allowed_domains=[...]), local=my_fetch)`, and apply them in `my_fetch` yourself.

When you set a restriction on the capability, set it to the same value on a tool you pass as `native=` or return from a `native=`
function. Otherwise the capability raises `UserError`. This covers the settings above, `XSearch`'s `allowed_x_handles` and
`excluded_x_handles`, and `MCP`'s `allowed_tools`. To set a restriction once, keep `native=True`: it builds the native tool from
the capability's fields. See
[Restrictions and `native=`](https://pydantic.dev/docs/ai/capabilities/overview/#restrictions-and-native).

## Native Tool Defaults

Reach for these when the provider supports them:

- `WebSearchTool`
- `WebFetchTool`
- `CodeExecutionTool`
- `ImageGenerationTool`
- `MemoryTool`
- `MCPServerTool`
- `FileSearchTool`
- `AdvisorTool` (Anthropic, OpenRouter; lets a faster executor model consult a stronger advisor model mid-generation)

## Provider-Specific Settings

Put settings shared by providers directly on the native tool. For provider-only options, pass the
provider's typed settings dictionary in `provider_settings`, keyed by the model class that reads it: `OpenRouterModel`
reads `openrouter`, even for Claude, and `OpenAIChatModel` with an OpenRouter provider doesn't read it. Like model settings, unknown keys are
ignored, so use the typed dictionaries to catch typos:

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.native_tools import OpenRouterWebSearchToolSettings, WebSearchTool

agent = Agent(
    'openrouter:openai/gpt-5.2',
    capabilities=[
        NativeTool(
            WebSearchTool(
                provider_settings={
                    'openrouter': OpenRouterWebSearchToolSettings(engine='exa')
                }
            )
        )
    ],
)
```

The outer `TypedDict` lists the known keys. Each key maps to its own
tool-specific `TypedDict`, so autocomplete and type checking apply at both levels. A model adapter
reads only the options it knows from its own entry, so settings for several models can coexist on one tool.

Anthropic has `response_inclusion` on `WebSearchTool` and `WebFetchTool` (`AnthropicWebSearchToolSettings`,
`AnthropicWebFetchToolSettings`) and `use_cache` on `WebFetchTool`. `use_cache` selects the `20260318` web fetch
version; `response_inclusion` selects the `20260318` versions only when code execution may call the tool, since it
has no effect on direct calls.

Some provider-only options used to be top-level fields and now live in `provider_settings`. The top-level fields
still work but emit a deprecation warning, so write new code with `provider_settings`, and read the value back from
there too:

- `WebFetchTool`: `enable_citations` and `max_content_tokens` under `anthropic` (`AnthropicWebFetchToolSettings`)
- `ImageGenerationTool`: `action`, `background`, `input_fidelity`, `moderation`, `model`, `partial_images` and
  `quality` under `openai` (`OpenAIImageGenerationToolSettings`)
- `FileSearchTool`: `instructions` and `retrieval_mode` under `xai` (`XaiFileSearchToolSettings`)
- `AdvisorTool`: `caching` under `anthropic` (`AnthropicAdvisorToolSettings`)

For example, write `ImageGenerationTool(provider_settings={'openai': {'quality': 'high'}})`, not
`ImageGenerationTool(quality='high')`. The capabilities' own arguments, such as `ImageGeneration(quality='high')`,
are not deprecated.

## Dynamic Native Tool Configuration

Prepare native tools from `RunContext` when configuration depends on the current user or request. Wrap the prepare function in `NativeTool(...)`.

```python
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import NativeTool
from pydantic_ai.native_tools import WebSearchTool


async def prepared_web_search(ctx: RunContext[dict]) -> WebSearchTool | None:
    if not ctx.deps.get('location'):
        return None
    return WebSearchTool(user_location={'city': ctx.deps['location']})


agent = Agent(
    'openai-responses:gpt-5.2',
    name='dynamic_web_search_agent',
    capabilities=[NativeTool(prepared_web_search)],
    deps_type=dict,
)
```

Returning `None` omits the tool for that step. `XSearch` and `ImageGeneration` are the exception when
`fallback_subagent_model` is set: they route unsupported models to a subagent rather than a local tool, and their
`native=` factory is resolved a second time when that subagent runs. Once `fallback_subagent_model` is set, returning
`None` no longer omits anything — the subagent tool stays offered and calling it raises `UserError`.
Return a configured tool instance, or drop `fallback_subagent_model`.

## When to Use Native Tools vs Provider-Adaptive Capabilities

Use provider-adaptive capabilities — `WebSearch()`, `WebFetch()`, `MCP()`, `ImageGeneration()` — when:

- the code should work across providers
- you want local fallback when native support is missing
- the user has not committed to a provider yet

```python
from pydantic_ai import Agent
from pydantic_ai.capabilities import WebSearch

agent = Agent('anthropic:claude-sonnet-4-6', name='adaptive_web_search_agent', capabilities=[WebSearch()])
```

Use native tools (`NativeTool(WebSearchTool(...))`) when:

- the user explicitly wants provider-native behavior
- provider-specific configuration matters (e.g. `WebSearchTool(user_location=...)`)
- the user already picked a provider that supports the tool

## Continuing a Conversation on Another Provider

A history with native tool calls can be sent to any model. Where the model can't send another provider's native
tool call back as it is (Claude's web search on an OpenAI model, say), Pydantic AI sends it as a call to a function
tool of the native tool's name (`web_search`) and its result as that tool's return, with only the readable fields,
announced once. A name one of the request's tools or native tools, or an earlier tool call, has gets the provider's
name in front (`anthropic_web_search`), and a request where both names are taken raises `UserError`. Adding such a
tool later renames the earlier calls, which changes the cached prefix once. On Bedrock, a request without
tools declares a stub for each tool its history calls. Nothing needs to be done for it, and the stored
history isn't changed. See [Native tool calls from another provider](https://pydantic.dev/docs/ai/core-concepts/message-history/#native-tool-calls-from-another-provider).

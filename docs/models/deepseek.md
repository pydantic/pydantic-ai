---
description: "Use DeepSeek V4 models with Pydantic AI through the Chat Completions or Responses API, with thinking, structured output and the deepseek: prefix."
---

# DeepSeek

Use DeepSeek through its Chat Completions or Responses API. The `deepseek:` prefix selects Chat Completions; use [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel] explicitly for Responses.

Use `deepseek-flash` for the current Flash model. DeepSeek also accepts the legacy `deepseek-v4-flash` name and [serves it with the current Flash model](https://api-docs.deepseek.com/quick_start/pricing/).

To choose between DeepSeek's models, compare their prices and benchmark scores in the [Pydantic AI Model Registry](https://pydantic.dev/models/list/?family=deepseek). See [Choosing a model](overview.md#choosing-a-model) for why not to let your coding agent choose.

## Install

Install Pydantic AI with the OpenAI SDK used by this integration:

```bash
pip/uv-add "pydantic-ai-slim[openai]"
```

## Configuration

To use the [DeepSeek](https://deepseek.com) provider, first create an API key by following the [Quick Start guide](https://api-docs.deepseek.com/).

You can then set the `DEEPSEEK_API_KEY` environment variable and use [`DeepSeekProvider`][pydantic_ai.providers.deepseek.DeepSeekProvider] by name:

```python
from pydantic_ai import Agent

agent = Agent('deepseek:deepseek-flash')
...
```

Or initialise the model and provider directly:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.deepseek import DeepSeekProvider

model = OpenAIChatModel(
    'deepseek-flash',
    provider=DeepSeekProvider(api_key='your-deepseek-api-key'),
)
agent = Agent(model)
...
```

You can customize the HTTP client:

```python
from httpx2 import AsyncClient

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.deepseek import DeepSeekProvider

custom_http_client = AsyncClient(timeout=30)
model = OpenAIChatModel(
    'deepseek-flash',
    provider=DeepSeekProvider(
        api_key='your-deepseek-api-key', http_client=custom_http_client
    ),
)
agent = Agent(model)
...
```

OpenAI-compatible providers also accept a legacy `httpx.AsyncClient` during Pydantic AI v2, but emit a deprecation warning. Use `httpx2.AsyncClient` for new code; legacy HTTPX client support will be removed in Pydantic AI v3.

DeepSeek only enforces [strict tool definitions](../tools-advanced.md#strict-mode) on its beta base URL, and accepts but ignores `strict` on the default one. To use strict mode, pass a client for that URL: `DeepSeekProvider(openai_client=AsyncOpenAI(base_url='https://api.deepseek.com/beta', api_key=...))`.

## Structured output and thinking

`deepseek-flash` and DeepSeek's V4 models think by default, and DeepSeek rejects a forced tool choice while thinking is on, answering `Thinking mode does not support this tool_choice`. Pydantic AI therefore sends `tool_choice='auto'` on those requests, which leaves the model free to answer in prose instead of calling the output tool — on `deepseek-v4-pro` that costs a retry often enough to exhaust the retry budget. Turn thinking off when you need [structured output](../output.md) to be reliable, and forcing is used again:

```python
from pydantic import BaseModel

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings


class Answer(BaseModel):
    text: str


agent = Agent(
    OpenAIChatModel('deepseek-v4-pro', provider='deepseek'),
    output_type=Answer,
    model_settings=OpenAIChatModelSettings(thinking=False),
)
...
```

Passing `tool_choice='required'` explicitly while thinking is on raises a [`UserError`][pydantic_ai.exceptions.UserError] rather than failing at the API.

DeepSeek also rejects a thinking request when a tool-calling assistant turn after the last user message lacks `reasoning_content`, such as one served by another model or with thinking off. Whenever the request thinks, [`DeepSeekProvider`][pydantic_ai.providers.deepseek.DeepSeekProvider] sends the field empty on every tool-calling turn that lacks it. Set [`OpenAIModelProfile.openai_chat_thinking_requires_field_on_tool_calls`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_chat_thinking_requires_field_on_tool_calls] on your own profile, alongside `openai_chat_send_back_thinking_parts='field'` and `openai_chat_thinking_field='reasoning_content'`, if you serve DeepSeek's Chat Completions shape from another endpoint.

## Responses API

As an alternative to the Chat Completions API shown above, DeepSeek also serves an OpenAI-compatible [Responses API](openai.md#responses-api-features) for [both V4 models](https://api-docs.deepseek.com/guides/responses_api). Use it by pairing [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel] with [`DeepSeekProvider`][pydantic_ai.providers.deepseek.DeepSeekProvider]:

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.deepseek import DeepSeekProvider

model = OpenAIResponsesModel(
    'deepseek-flash',
    provider=DeepSeekProvider(api_key='your-deepseek-api-key'),
)
agent = Agent(model)
...
```

DeepSeek [documents](https://api-docs.deepseek.com/guides/responses_api) which parts of the Responses API it implements, and unsupported fields are silently ignored rather than rejected, so it's worth knowing what does nothing:

- The API is stateless, so [`openai_conversation_id`](openai.md#using-durable-conversations), [background mode](openai.md#background-mode) and [message compaction](openai.md#message-compaction) are unavailable. Pass [message history](../message-history.md) back on each run instead.
- Leave [`openai_previous_response_id`](openai.md#referencing-earlier-responses) unset. Setting it makes Pydantic AI drop the earlier turns it assumes the server already holds, and DeepSeek stores nothing, so the model silently loses the conversation instead of erroring.
- With `OpenAIResponsesModel`, [`WebSearchTool`][pydantic_ai.native_tools.WebSearchTool] works with `deepseek-v4-pro` and is ignored with `deepseek-flash`. DeepSeek ignores the other [native tools](../native-tools.md) instead of reporting an error. For search and URL reading with `deepseek-flash`, use [`DeepSeekResponsesModel`][pydantic_ai.models.deepseek.DeepSeekResponsesModel], as [Native web tools](#native-web-tools) describes.
- Image and document inputs are replaced with placeholder text rather than rejected.
- Reasoning is configured with `openai_reasoning_effort` (or the unified [`thinking`](../capabilities/thinking.md) setting); `openai_reasoning_summary` is accepted but produces no summary.
- [`NativeOutput`][pydantic_ai.output.NativeOutput] is available here but not on Chat Completions: DeepSeek honors a strict JSON Schema on the Responses API, while its Chat Completions endpoint rejects one with `This response_format type is unavailable now`.

The one difference Pydantic AI handles for you: DeepSeek merges each function call into its adjacent assistant message. Replaying a turn that interleaves calls with thinking or text would therefore create separate messages with unanswered calls, which DeepSeek rejects with `No tool output found for tool call ...`. Pydantic AI moves the calls after the other items when building the request. This reorders only the request; your [message history](../message-history.md) is unchanged.

Reordering applies only when every function call has a result and the turn contains no provider-owned native tool or compaction items. DeepSeek rejects unresolved calls in any order, while provider-owned items are left unchanged. Set [`OpenAIModelProfile.openai_responses_supports_interleaved_function_calls`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_responses_supports_interleaved_function_calls] on your own profile if you serve DeepSeek's Responses shape from another endpoint, or to turn the reordering off.

## Native web tools

DeepSeek runs two server-side [web tools](https://api-docs.deepseek.com/guides/web_tools/) on `deepseek-flash`. Use [`DeepSeekChatModel`][pydantic_ai.models.deepseek.DeepSeekChatModel] over Chat Completions or [`DeepSeekResponsesModel`][pydantic_ai.models.deepseek.DeepSeekResponsesModel] over the Responses API, where [`WebSearch()`][pydantic_ai.capabilities.WebSearch] declares `deepseek_web_search` and [`WebFetch()`][pydantic_ai.capabilities.WebFetch] declares `deepseek_read_url`. With other models they behave like [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel] and [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel]. The `deepseek:` prefix keeps selecting `OpenAIChatModel`, which doesn't send these tools.

The model chooses when to search or read a link. URL reading only considers [links in the last user message](https://api-docs.deepseek.com/guides/web_tools/#read-links). With thinking enabled, web search runs as [deep thinking search](https://api-docs.deepseek.com/guides/web_tools/#search-while-thinking), opening and searching pages over several steps, and a request that also declares URL reading doesn't read links separately.

The tools take no domain filters or use limits, so a [restricting parameter](../native-tools.md#restricting-parameters) makes the tool unsupported. Keep the complete message history: DeepSeek signs each page it reads, and sending the signature back restores the page in later turns, including turns with the web tools off. Use either of the two classes for those turns too; a conversation can switch from one to the other. The streams of the [UI adapters](../ui/overview.md) don't carry the signature to the client, so there [keep the history on the server](../ui/overview.md#keeping-the-history-on-the-server).

DeepSeek rejects any response format but text alongside these tools, so use plain text or [`ToolOutput`][pydantic_ai.output.ToolOutput] output, and leave `openai_top_logprobs` unset. When the agent also has function tools or uses `ToolOutput`, `WebSearch()` needs [thinking](#structured-output-and-thinking) on, which is the default: with thinking off, DeepSeek rejects the request with a 400 error. `WebFetch()` doesn't have this limit.

DeepSeek [designed these tools for conversations](https://api-docs.deepseek.com/guides/web_tools/) rather than agents. Beside function tools, it can answer without searching or reading the link, with no error. For an agent with function tools, use local ones instead, such as `WebSearch(native=False, local='duckduckgo')` and `WebFetch(native=False, local=True)`.

On Chat Completions, DeepSeek also rejects [strict tool definitions](../tools-advanced.md#strict-mode) and `openai_logprobs` alongside these tools. `DeepSeekChatModel` sends your tools without `strict`; leave `openai_logprobs` unset. A [`tool_choice`](../tools-advanced.md#tool-choice) that names one function tool is sent as `required` with only that tool declared, as DeepSeek rejects a named choice there too.

[`RequestUsage.details`][pydantic_ai.usage.RequestUsage.details] holds DeepSeek's non-zero `tool_search`, `tool_fetch` and `tool_image_search` counts. DeepSeek [doesn't bill](https://api-docs.deepseek.com/quick_start/pricing/) these calls, so `web_searches` stays unset.

```python {title="deepseek_web_fetch.py" gateway_toggle="skip"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import WebFetch
from pydantic_ai.models.deepseek import DeepSeekChatModel

model = DeepSeekChatModel('deepseek-flash')
agent = Agent(model, capabilities=[WebFetch()])
result = agent.run_sync('Read https://example.com and summarize the page.')
print(result.output)
#> The page is the example domain, reserved for documentation.
```

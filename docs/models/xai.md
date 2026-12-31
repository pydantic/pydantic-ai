---
description: "Use xAI Grok models with Pydantic AI: configure the provider and use image generation, X search, file attachments, reasoning effort and multi-agent models."
---

# xAI

To choose between xAI's Grok models, compare their prices and benchmark scores in the [Pydantic AI Model Registry](https://pydantic.dev/models/list/?family=xai). See [Choosing a model](overview.md#choosing-a-model) for why not to let your coding agent choose.

## Install

To use [`XaiModel`][pydantic_ai.models.xai.XaiModel], you need to either install `pydantic-ai`, or install `pydantic-ai-slim` with the `xai` optional group:

```bash
pip/uv-add "pydantic-ai-slim[xai]"
```

## Configuration

To use xAI models from [xAI](https://x.ai/api) through their API, go to [console.x.ai](https://console.x.ai/team/default/api-keys) to create an API key.

[docs.x.ai](https://docs.x.ai/developers/models) contains a list of available xAI models.

## Environment variable

Once you have the API key, you can set it as an environment variable:

```bash
export XAI_API_KEY='your-api-key'
```

You can then use [`XaiModel`][pydantic_ai.models.xai.XaiModel] by name:

```python
from pydantic_ai import Agent

agent = Agent('{{ xai:medium }}')
...
```

!!! tip
    For voice agents, use Grok Voice with a [realtime session](../realtime/xai.md) instead.

Or initialise the model directly:

```python
from pydantic_ai import Agent
from pydantic_ai.models.xai import XaiModel

# Uses XAI_API_KEY environment variable
model = XaiModel('{{ xai:medium.name }}')
agent = Agent(model)
...
```

You can also customize the [`XaiModel`][pydantic_ai.models.xai.XaiModel] with a custom provider:

```python
from pydantic_ai import Agent
from pydantic_ai.models.xai import XaiModel
from pydantic_ai.providers.xai import XaiProvider

# Custom API key
provider = XaiProvider(api_key='your-api-key')
model = XaiModel('{{ xai:medium.name }}', provider=provider)
agent = Agent(model)
...
```

For gateway, regional, or proxy deployments you can also point the provider at a custom host and set a client-level default timeout, both of which are forwarded to the underlying `xai_sdk.AsyncClient`:

```python
from pydantic_ai import Agent
from pydantic_ai.models.xai import XaiModel
from pydantic_ai.providers.xai import XaiProvider

provider = XaiProvider(
    api_key='your-api-key',
    api_host='gateway.example.com',
    timeout=30,
)
model = XaiModel('{{ xai:medium.name }}', provider=provider)
agent = Agent(model)
...
```

`api_host` is the hostname of the xAI API server (the SDK connects over gRPC), and `timeout` is the default timeout in seconds applied to every request the client makes; a request that exceeds it raises [`ModelTimeoutError`][pydantic_ai.exceptions.ModelTimeoutError]. Unlike other providers, the xAI SDK does not support per-request timeouts, so [`ModelSettings.timeout`][pydantic_ai.settings.ModelSettings.timeout] is not supported and has no effect. Both options are omitted when left unset, so the SDK's own defaults apply.

Or with a custom `xai_sdk.AsyncClient`:

```python
from xai_sdk import AsyncClient

from pydantic_ai import Agent
from pydantic_ai.models.xai import XaiModel
from pydantic_ai.providers.xai import XaiProvider


async def main():
    async with AsyncClient(api_key='your-api-key') as xai_client:
        model = XaiModel('{{ xai:medium.name }}', provider=XaiProvider(xai_client=xai_client))
        agent = Agent(model)
        result = await agent.run('What is the capital of France?')
        print(result.output)
        #> The capital of France is Paris.
```

A client you pass as `xai_client` is yours to close, for example with `async with`; Pydantic AI never closes it. Its gRPC channel binds to the event loop it was created in, so create the client inside the event loop that uses it, as above.

## Cache sticky routing {#cache-sticky-routing}

You can attach gRPC `metadata` to every request the provider's client makes. The canonical use is xAI prompt-cache sticky routing, which pins a conversation to a cache node via an `x-grok-conv-id` so repeated prefixes are served from cache instead of reprocessed:

```python
from pydantic_ai import Agent
from pydantic_ai.models.xai import XaiModel
from pydantic_ai.providers.xai import XaiProvider

provider = XaiProvider(
    api_key='your-api-key',
    metadata=(('x-grok-conv-id', 'my-conversation-id'),),
)
model = XaiModel('{{ xai:medium.name }}', provider=provider)
agent = Agent(model)
...
```

`metadata` is a sequence of `(key, value)` string tuples forwarded verbatim to the underlying `xai_sdk.AsyncClient`, so the xAI SDK's own documentation on [maximizing cache hits](https://docs.x.ai/developers/advanced-api-usage/prompt-caching/maximizing-cache-hits) applies. Because it is client-scoped, it applies to *every* request made through the provider — a provider configured with a fixed `x-grok-conv-id` must not be shared between unrelated conversations, or those conversations will collide on the same cache node. Use a separate provider per conversation when the metadata is conversation-specific. Like `api_host` and `timeout`, it is omitted when left unset and ignored when a custom `xai_sdk.AsyncClient` is passed.

## Stored conversations {#stored-conversations}

With [`xai_store_messages=True`][pydantic_ai.models.xai.XaiModelSettings.xai_store_messages], xAI stores each response with the messages it was created from, and a later request can continue from it by setting [`xai_previous_response_id`][pydantic_ai.models.xai.XaiModelSettings.xai_previous_response_id] to its [`provider_response_id`][pydantic_ai.messages.ModelResponse.provider_response_id]:

```python
from pydantic_ai import Agent
from pydantic_ai.models.xai import XaiModelSettings

agent = Agent(
    '{{ xai:medium }}',
    instructions='Be concise.',
    model_settings=XaiModelSettings(xai_store_messages=True),
)


async def main():
    first = await agent.run('What is the capital of France?')
    if response_id := first.response.provider_response_id:
        await agent.run(
            'And of Germany?',
            message_history=first.all_messages(),
            model_settings=XaiModelSettings(xai_previous_response_id=response_id),
        )
```

When the stored response is in the `message_history`, only the messages after it are sent, without the instructions: the stored response already holds them. If the instructions or the history before it have changed since, the request starts over and sends everything without continuing from the response, since xAI would otherwise carry on from its own copy. Without the response in the `message_history`, the request sends what it's given, the instructions included, so the model may see the instructions twice.

A conversation started from an id with no stored response in the history, such as one begun elsewhere, should keep passing that id on later turns: the response it produced isn't signed (it doesn't cover what xAI holds for the id), so naming it instead starts over and drops the earlier context.

!!! warning "Redacting stored history"
    Each stored response records a digest of its parts and the history it was created from as [`history_digest`][pydantic_ai.messages.ModelResponse.history_digest], which is how the next request knows it can continue. The digest is a plain SHA-256 by default, so anyone holding the stored history can use it to test guesses at content redacted from that history after it was sent, such as a PIN or an account number. If you redact history after the fact, pass a secret as the `history_digest_key` argument to [`XaiModel`][pydantic_ai.models.xai.XaiModel] to make it an HMAC.

    Clearing `history_digest` also works: a response without one isn't continued from, and the full history is sent instead.

With history a client holds, also pass a `history_digest_key`: without one, the client can compute a matching digest itself (see [loading untrusted history](../message-history.md#loading-untrusted-history)).

The digest is only checked when the matching response is in the `message_history`. A client can leave it out, and the ID is then sent as given, so with history a client holds, omit `xai_previous_response_id` when the response it names isn't in the sanitized history, or when your application has invalidated the provider's stored context.

Every model continuing the same conversations needs the same `history_digest_key`, including workers under [durable execution](../durable_execution/overview.md); a response recorded with a different key, or none, is resent rather than continued from.

## SDK retries {#sdk-retries}

The `xai_sdk.AsyncClient` turns on gRPC's own retries: a request that fails with `UNAVAILABLE` is attempted up to 5 times, with a backoff between 0.1 and 1 second. gRPC also transparently retries an attempt that never reached the server. These retries happen inside the gRPC channel, so Pydantic AI can't see or count them. To keep the retry policy in your own code, pass a client with gRPC retries disabled:

```python
from xai_sdk import AsyncClient

from pydantic_ai import Agent
from pydantic_ai.models.xai import XaiModel
from pydantic_ai.providers.xai import XaiProvider


async def main():
    async with AsyncClient(api_key='your-api-key', channel_options=[('grpc.enable_retries', 0)]) as xai_client:
        model = XaiModel('{{ xai:medium.name }}', provider=XaiProvider(xai_client=xai_client))
        agent = Agent(model)
        result = await agent.run('What is the capital of France?')
        print(result.output)
        #> The capital of France is Paris.
```

The retry policy belongs to the channel and can't change per request, so [`ModelSettings['max_retries']`](../retries.md#setting-the-sdk-retry-count-per-request) has no effect on xAI. See [Provider SDK retries](../retries.md#provider-sdk-retries) for where this layer sits.

## Image generation

Use [`ImageGenerator`][pydantic_ai.images.ImageGenerator] with an `xai:` image model for direct generation and
reference-image editing through the official xAI SDK:

```python {title="xai_image_generation.py"}
from pydantic_ai import ImageGenerator
from pydantic_ai.images.xai import XaiImageGenerationSettings

generator = ImageGenerator(
    'xai:grok-imagine-image',
    settings=XaiImageGenerationSettings(aspect_ratio='16:9', xai_resolution='1k'),
)
```

xAI accepts inline or remote reference images and xAI Files API IDs represented as
[`UploadedFile`][pydantic_ai.messages.UploadedFile]. Mixed reference inputs must not require the SDK to reorder the
sequence. See the [image-generation guide](../image-generation.md) for the common API and geometry behavior.

### Moderated images

xAI moderates silently: when it flags an image, the request still succeeds and the flagged slot comes back empty rather
than as an error. Pydantic AI returns the images that were not flagged, so one flagged image doesn't discard the rest of
a batch you were charged for, and reports the flagged positions in `provider_details['moderated_image_indices']`.

That key holds the zero-based positions in the batch that xAI flagged, and is only present when at least one image was
flagged, so `len(result.images)` plus the number of flagged positions equals the `xai_n` you requested. A
[`ContentFilterError`][pydantic_ai.exceptions.ContentFilterError] is raised only when every image was flagged, since
then there is no result to return.

## X Search

xAI models support searching X (formerly Twitter) for real-time posts and content. The recommended way to enable it is with the [`XSearch`][pydantic_ai.capabilities.XSearch] capability — see the [capability documentation](../capabilities/overview.md#provider-adaptive-tools) for more details, including cross-provider usage. For the full list of supported options, see the [xAI X Search documentation](https://docs.x.ai/developers/tools/x-search).

```py {title="xai_x_search.py"}
from datetime import datetime

from pydantic_ai import Agent
from pydantic_ai.capabilities import XSearch

agent = Agent(
    '{{ xai:medium }}',
    capabilities=[
        XSearch(
            allowed_x_handles=['OpenAI', 'AnthropicAI', 'dasfacc'],
            from_date=datetime(2024, 1, 1),
            to_date=datetime(2024, 12, 31),
            enable_image_understanding=True,
            enable_video_understanding=True,
            include_output=True,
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

The `XSearch` capability accepts:

- **`allowed_x_handles`** / **`excluded_x_handles`**: filter results to (or away from) up to 20 X handles. These are mutually exclusive.
- **`from_date`** / **`to_date`**: restrict results to posts created within the given datetime range (naive datetimes are interpreted as UTC).
- **`enable_image_understanding`** (default: `False`): analyze images attached to posts.
- **`enable_video_understanding`** (default: `False`): analyze video content attached to posts.
- **`include_output`** (default: `False`): include the raw X search results on the [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart] available via [`ModelResponse.native_tool_calls`][pydantic_ai.messages.ModelResponse.native_tool_calls]. Without this, the model uses the search results internally but only returns its text summary; enabling it gives programmatic access to the searched posts, sources, and metadata.

As an alternative to the capability, you can pass the lower-level [`XSearchTool`][pydantic_ai.native_tools.XSearchTool] directly via `capabilities=[NativeTool(XSearchTool(...))]` — see the [X Search Tool documentation](../native-tools.md#x-search-tool) — or enable raw output globally via the [`XaiModelSettings.xai_include_x_search_output`][pydantic_ai.models.xai.XaiModelSettings.xai_include_x_search_output] [model setting](../agent.md#model-run-settings).

## Image input {#image-input}

Grok reads JPEG, PNG, WebP and ICO images. xAI rejects GIF, on its own API and through OpenRouter's `x-ai/` models, so a GIF a tool returns is [sent as a note naming it](../tools-advanced.md#tool-return-file-provenance).

## File attachments

When you include a document in a user prompt, xAI automatically makes its `attachment_search` tool available on [supported agentic models](https://docs.x.ai/developers/files). If the model uses the tool, Pydantic AI exposes its lifecycle alongside the model's response. xAI limits each file to [48 MB](https://docs.x.ai/developers/files#limitations). See [document input](../input.md#document-input) for supported input forms.

A document sent as [`BinaryContent`][pydantic_ai.messages.BinaryContent] or [`DocumentUrl`][pydantic_ai.messages.DocumentUrl] is uploaded to the xAI Files API once per [`XaiModel`][pydantic_ai.models.xai.XaiModel] instance, and later requests that replay it reuse the file ID. A `DocumentUrl` is still downloaded on every request, so its `force_download` setting applies each time; only the upload is skipped when the bytes match an earlier one, and the reused file keeps the name it was first uploaded with. If xAI deletes the file or it expires, later requests keep referencing it until you create a new model instance ([#13131](https://github.com/pydantic/pydantic-ai/issues/13131)).

The [`NativeToolCallPart`][pydantic_ai.messages.NativeToolCallPart] and [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart] have a `tool_name` of `'attachment_search'`, and the call's `provider_details['function_name']` holds xAI's own name for the operation it ran (for example `'pdf_browse'`). Set [`XaiModelSettings.xai_include_attachment_search_output`][pydantic_ai.models.xai.XaiModelSettings.xai_include_attachment_search_output] to `True` to ask xAI to include the browsed content on the [`NativeToolReturnPart`][pydantic_ai.messages.NativeToolReturnPart]. It defaults to `False`, so the option is not sent unless you enable it.

Attachment search applies to files attached directly to a conversation. To search persistent xAI collections instead, use [`FileSearchTool`][pydantic_ai.native_tools.FileSearchTool].

## Reasoning effort

Grok 4.3 supports `reasoning_effort` values of `'none'`, `'low'`, `'medium'`, and `'high'`. You can configure it directly with [`XaiModelSettings.xai_reasoning_effort`][pydantic_ai.models.xai.XaiModelSettings.xai_reasoning_effort], or use the cross-provider [`ModelSettings.thinking`][pydantic_ai.settings.ModelSettings.thinking] setting:

```py {title="xai_reasoning_effort.py"}
from pydantic_ai import Agent
from pydantic_ai.models.xai import XaiModelSettings

agent = Agent(
    'xai:grok-4.3',
    model_settings=XaiModelSettings(xai_reasoning_effort='medium'),
)
```

Set `xai_reasoning_effort='none'` or `thinking=False` to disable reasoning on Grok 4.3. xAI redirects several retired text model slugs to `grok-4.3`; choose `grok-4.3` and an explicit reasoning effort when you need predictable behavior and cost. See the [xAI May 15 retirement guide](https://docs.x.ai/developers/migration/may-15-retirement) for details.

Grok 3 Mini (`grok-3-mini` and `grok-3-mini-fast`) also accepts `'none'`, so `thinking=False` disables reasoning there too; `thinking=True` and the other levels map onto its `'low'` and `'high'`.

Grok 4.5 and 4.6 support `'low'`, `'medium'`, and `'high'` but not `'none'`, so they always reason: `thinking=False` sends the lowest effort, `'low'`, and `thinking=True` maps to `'medium'`. Grok 4.7 supports the same values but not `'none'`; `thinking=False` also sends `'low'`, while `thinking=True` omits `reasoning_effort` so xAI applies its documented `'high'` default. xAI accepts `'xhigh'`, but Pydantic AI currently maps it (and unified `'max'`) to `'high'`; see [issue #9744](https://github.com/pydantic/pydantic-ai/issues/9744) for dedicated support.

## Agentic turns

When a request uses xAI's server-side [native tools](../native-tools.md) (e.g. web search, code execution, X search), xAI runs its own loop — calling those tools and processing their results — before returning a final response. You can cap how many turns that server-side loop may take with [`XaiModelSettings.xai_max_turns`][pydantic_ai.models.xai.XaiModelSettings.xai_max_turns]:

```py {title="xai_max_turns.py"}
from pydantic_ai import Agent
from pydantic_ai.models.xai import XaiModelSettings

agent = Agent(
    '{{ xai:medium }}',
    model_settings=XaiModelSettings(xai_max_turns=5),
)
```

`xai_max_turns` only governs xAI's server-side native-tool loop. It has no effect on ordinary client-side tools or on Pydantic AI's own agent loop — to bound those, use [`UsageLimits`][pydantic_ai.usage.UsageLimits].

Note that when parallel tool calls are enabled, multiple tool calls can occur within a single turn, so `xai_max_turns` does not necessarily equal the total number of tool calls made.

## Multi-agent models

xAI's [multi-agent models](https://docs.x.ai/developers/model-capabilities/text/multi-agent) (e.g. `grok-4.20-multi-agent`) research a question with several agents in parallel before answering. You can choose how many agents they use with [`XaiModelSettings.xai_agent_count`][pydantic_ai.models.xai.XaiModelSettings.xai_agent_count], which accepts `4` or `16`:

```py {title="xai_agent_count.py"}
from pydantic_ai import Agent
from pydantic_ai.models.xai import XaiModelSettings

agent = Agent(
    'xai:grok-4.20-multi-agent',
    model_settings=XaiModelSettings(xai_agent_count=16),
)
```

More agents means deeper research, at the cost of more tokens and higher latency. Other xAI models ignore the setting.

## Service tier

xAI offers [priority processing](https://docs.x.ai/developers/advanced-api-usage/priority-processing), which schedules a request ahead of standard traffic when priority capacity is available, at a premium per-token price. Set the unified [`service_tier`][pydantic_ai.settings.ModelSettings.service_tier] field to `'priority'` to opt in, or to `'default'` to request standard processing explicitly:

```py {title="xai_service_tier.py"}
from pydantic_ai import Agent
from pydantic_ai.settings import ModelSettings

agent = Agent(
    '{{ xai:medium }}',
    model_settings=ModelSettings(service_tier='priority'),
)
```

xAI has no auto or flex tier, so `'auto'` and `'flex'` are omitted from the request and xAI's standard processing applies.

A priority request can be served at the default tier, and xAI bills the priority rate only when the response confirms `'priority'`. When xAI reports the tier that served a response, it's stored in [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details] `['service_tier']`.

## Tracing {#tracing}

The `xai-sdk` package creates OpenTelemetry spans of its own, and turns this on by default. Once your process has a global tracer provider, for example after [`logfire.configure()`][logfire.configure], each request [`XaiModel`][pydantic_ai.models.xai.XaiModel] sends produces two spans: the `chat <model>` span from [Pydantic AI's instrumentation](../logfire.md), and inside it a `chat.sample <model>` or `chat.stream <model>` span from the SDK. The SDK's span repeats the token usage, and records the messages and the response.

!!! warning "`include_content=False` doesn't apply to the SDK's spans"
    [`include_content=False`](../logfire.md#excluding-prompts-and-completions) keeps content out of the spans Pydantic AI creates. The prompts and responses still reach your traces through the SDK's spans until you turn those off, or turn off their content.

If you instrument Pydantic AI, turn the SDK's spans off:

```bash
export XAI_SDK_DISABLE_TRACING=1
```

The SDK reads this variable when `xai_sdk` is imported, so set it before your program imports [`XaiModel`][pydantic_ai.models.xai.XaiModel]. Setting it later has no effect and raises no error.

To keep the SDK's spans without the messages and responses, set `XAI_SDK_DISABLE_SENSITIVE_TELEMETRY_ATTRIBUTES=1` instead. See the xAI SDK's [telemetry documentation](https://github.com/xai-org/xai-sdk-python#telemetry--observability).

## Streaming cancellation

!!! note "Transport cancellation"
    [`cancel()`][pydantic_ai.result.StreamedRunResult.cancel] safely interrupts an active local stream pull, including one running in another task. Current `xai-sdk` releases use that cancellation to cancel an active gRPC read, but the SDK exposes no documented per-stream RPC handle. It therefore does not guarantee when remote generation or billing stops after the local iterator closes. See [xai-org/xai-sdk-python#142](https://github.com/xai-org/xai-sdk-python/issues/142).

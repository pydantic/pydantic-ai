---
description: "Use Amazon Bedrock models like Claude, Nova and GPT-OSS with Pydantic AI via the Converse or Mantle API, with guardrails, prompt caching and inference profiles."
---

# AWS Bedrock

[Amazon Bedrock](https://aws.amazon.com/bedrock/) exposes foundation models from many providers, and Pydantic AI reaches it through two separate AWS APIs. Pick the route by model prefix:

- **[Bedrock Converse](#bedrock-converse)** (`bedrock:`) — the broadest catalog, including Anthropic, Amazon, Cohere, Meta, Mistral, DeepSeek, Qwen, selected OpenAI models, and [many more][pydantic_ai.models.bedrock.BedrockModelName], through the Bedrock Runtime Converse API. This is the route for almost every Bedrock model.
- **[Bedrock Mantle](#bedrock-mantle)** (`bedrock-mantle:`) — OpenAI GPT-5.x, GPT-6, and GPT-OSS models through [Mantle](https://docs.aws.amazon.com/bedrock/latest/userguide/bedrock-mantle.html)'s OpenAI-compatible API.

Both routes authenticate with the same AWS credentials. The `bedrock:` prefix always uses Converse; requesting an OpenAI model it doesn't serve raises an error pointing you to `bedrock-mantle:`.

AWS [recommends the `bedrock-runtime` endpoint for new applications](https://docs.aws.amazon.com/bedrock/latest/userguide/endpoints.html). Pydantic AI's `bedrock:` route uses Converse on that endpoint. Choose `bedrock-mantle:` when you need its OpenAI-compatible API or a model available only on Mantle.

| Route | Prefix | Models | Optional group | Model class |
| --- | --- | --- | --- | --- |
| [Converse](#bedrock-converse) | `bedrock:` | Anthropic, Amazon, Cohere, Meta, Mistral, selected OpenAI models, and [more][pydantic_ai.models.bedrock.BedrockModelName] | `bedrock` | [`BedrockConverseModel`][pydantic_ai.models.bedrock.BedrockConverseModel] |
| [Mantle](#bedrock-mantle) | `bedrock-mantle:` | OpenAI GPT-5.x, GPT-6, and GPT-OSS | `bedrock-mantle` | [`BedrockMantleResponsesModel`][pydantic_ai.models.bedrock_mantle.BedrockMantleResponsesModel], [`BedrockMantleChatModel`][pydantic_ai.models.bedrock_mantle.BedrockMantleChatModel] |

To choose between the models Bedrock serves, compare their prices and benchmark scores in the [Pydantic AI Model Registry](https://pydantic.dev/models/list/?provider=aws). See [Choosing a model](overview.md#choosing-a-model) for why not to let your coding agent choose.

## OpenAI model routes {#bedrock-openai-model-routes}

GPT-OSS, GPT-5.6 Sol/Luna/Terra, GPT-6 Sol/Luna/Astra, GPT-6.1 Sol/Terra, GPT-6.2 Sol/Astra, and GPT-6.3 Astra are available through both routes. GPT-5.4, GPT-5.5, and GPT-5.6 Cyber are available only through Mantle.

On Converse, GPT-5.6 requires a cross-region inference-profile model ID. Sol supports `us.openai.gpt-5.6-sol` and `global.openai.gpt-5.6-sol`. Luna and Terra support `us.`, `in.`, and `global.` IDs. GPT-6 Sol, Luna, Astra, GPT-6.1 Sol/Terra, GPT-6.2 Sol/Astra, and GPT-6.3 Astra support `us.` and `global.` IDs, such as `global.openai.gpt-6-sol`. See the AWS model cards for [GPT-5.6 Sol](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-56-sol.html), [GPT-5.6 Luna](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-56-luna.html), [GPT-5.6 Terra](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-56-terra.html), [GPT-6 Sol](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-sol.html), [GPT-6 Luna](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-luna.html), [GPT-6 Astra](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-astra.html), [GPT-6.1 Sol](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-sol.html), [GPT-6.1 Terra](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-1-terra.html), [GPT-6.2 Sol](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-2-sol.html), [GPT-6.2 Astra](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-2-astra.html), and [GPT-6.3 Astra](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-3-astra.html) for current endpoint and regional availability.

The model cards also say Converse rejects documents for these models, and images inside a tool result. So on Converse, an image a tool returns is sent after the tool result instead, and a document a tool returns is replaced by a note saying the model can't read it. A document in the prompt is still sent, and Converse rejects the request. For documents, the cards point to the Responses API, which [Mantle](#bedrock-mantle) uses for these models, and [`FileUnderstanding`](../capabilities/file-understanding.md) can describe them on Converse.

## Bedrock Converse

[`BedrockConverseModel`][pydantic_ai.models.bedrock.BedrockConverseModel] talks to the [Bedrock Runtime Converse API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html), which serves the broadest set of Bedrock models.

### Install

To use `BedrockConverseModel`, you need to either install `pydantic-ai`, or install `pydantic-ai-slim` with the `bedrock` optional group:

```bash
pip/uv-add "pydantic-ai-slim[bedrock]"
```

### Configuration

To use [AWS Bedrock](https://aws.amazon.com/bedrock/), you'll need an AWS account with Bedrock enabled and appropriate credentials. You can use either AWS credentials directly or a pre-configured boto3 client.

If the ECS container or EC2 instance metadata endpoint doesn't answer, or a `credential_process` command exits with an error, when botocore refreshes expired temporary credentials for a request, the request raises a [`ModelConnectionError`][pydantic_ai.exceptions.ModelConnectionError], so a configured [fallback model](overview.md#fallback-model) takes over by default. Missing credentials, and an AWS SSO profile whose login is missing or expired, raise the botocore error instead.

[`BedrockModelName`][pydantic_ai.models.bedrock.BedrockModelName] lists the latest Bedrock models for autocomplete, one id per model, including models from Anthropic, Amazon, Meta, Mistral and OpenAI. Any other model id Bedrock accepts works too.

### Data retention

Claude Fable 5, 5.1 and 5.2 require the account's data retention mode in the selected Region to be `aws_review` (or the legacy `provider_data_share`). Otherwise, every request fails with a 400 [`ModelHTTPError`][pydantic_ai.exceptions.ModelHTTPError] saying that the data retention mode is not available for the model. This is an account setting, not a request setting; configure it through the Bedrock control plane as described in the [AWS data retention documentation](https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html).

### Environment variables

You can set your AWS credentials as environment variables ([among other options](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/configuration.html#using-environment-variables)):

```bash
export AWS_BEARER_TOKEN_BEDROCK='your-api-key'
# or:
export AWS_ACCESS_KEY_ID='your-access-key'
export AWS_SECRET_ACCESS_KEY='your-secret-key'
export AWS_DEFAULT_REGION='us-east-1'  # or your preferred region
```

You can then use `BedrockConverseModel` by name:

```python
from pydantic_ai import Agent

agent = Agent('{{ bedrock:medium }}')
...
```

Or initialize the model directly with just the model name:

```python
from pydantic_ai import Agent
from pydantic_ai.models.bedrock import BedrockConverseModel

model = BedrockConverseModel('{{ bedrock:medium.name }}')
agent = Agent(model)
...
```

### Customizing Bedrock Runtime API

You can customize the Bedrock Runtime API calls by adding additional parameters, such as [guardrail
configurations](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html) and [performance settings](https://docs.aws.amazon.com/bedrock/latest/userguide/latency-optimized-inference.html). For a complete list of configurable parameters, refer to the
documentation for [`BedrockModelSettings`][pydantic_ai.models.bedrock.BedrockModelSettings].

```python {title="customize_bedrock_model_settings.py"}
from pydantic_ai import Agent
from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelSettings

# Define Bedrock model settings with guardrail and performance configurations
bedrock_model_settings = BedrockModelSettings(
    bedrock_guardrail_config={
        'guardrailIdentifier': 'v1',
        'guardrailVersion': 'v1',
        'trace': 'enabled'
    },
    bedrock_performance_configuration={
        'latency': 'optimized'
    }
)


model = BedrockConverseModel(model_name='us.amazon.nova-pro-v1:0')

agent = Agent(model=model, model_settings=bedrock_model_settings)
```

When `trace` is set to `'enabled'` in the guardrail configuration (as in the example above), the guardrail assessment returned by Bedrock is stored verbatim under the `'trace'` key of [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details], e.g. `result.all_messages()[-1].provider_details['trace']`.

Fields requested with [`bedrock_additional_model_response_fields_paths`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_additional_model_response_fields_paths] are stored the same way, as received, under `'additional_model_response_fields'` — for example, requesting `/stop_sequence` makes the stop sequence that fired available as `provider_details['additional_model_response_fields']['stop_sequence']` on both streamed and non-streamed runs. The Pydantic AI Gateway's own cost blocks in that dict are not included.

### Video input

The Converse API takes video only on Amazon Nova. On every other family, including models that read video on other platforms (Qwen3-VL, Kimi and Nemotron Nano VL reject it on Bedrock, as do Claude, Llama 4 and Pixtral), video in the prompt raises an error, and video a tool returns is replaced by a note saying the model can't read it. A model ID the provider doesn't recognize keeps the default and is sent video.

### Output token limit

When you don't set [`max_tokens`][pydantic_ai.settings.ModelSettings.max_tokens], Pydantic AI sends Claude's maximum output, like 64,000 on Claude Sonnet 4.5 or 128,000 on Claude Opus 5.5, as it does on [Anthropic](anthropic.md), so responses are only cut off at the model's own limit. Bedrock's own default can be much lower (4,096 on Claude Opus 5.5), and thinking counts toward it. A `max_tokens` you set above Claude's known maximum is lowered to it, since Bedrock rejects it. An inference profile or foundation model ARN counts as the model it names. Models older than Claude Sonnet 4.5, models other than Claude, and models named by an application inference profile ARN get Bedrock's default, so set `max_tokens` yourself for those, or pass the application inference profile ARN as [`bedrock_inference_profile`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_inference_profile] with the base model name.

Such a request is streamed behind the scenes, since a response that long can take longer than the client's read timeout (`aws_read_timeout` on [`BedrockProvider`][pydantic_ai.providers.bedrock.BedrockProvider], 300 seconds by default), which then limits the wait between streamed chunks rather than the whole response. That wait includes the time the model spends thinking, which can arrive as a single chunk. Streaming needs the `bedrock:InvokeModelWithResponseStream` IAM permission, which streamed runs already needed, and tool call `args` in the response are the streamed JSON string rather than a dict, as on streamed runs; [`args_as_dict()`][pydantic_ai.messages.BaseToolCallPart.args_as_dict] gives the same value.

Bedrock reserves `maxTokens` against your tokens-per-minute quota when a request starts, so an account with a small Claude quota can see more `ThrottlingException`s. Set `max_tokens` close to the output you expect to reserve less and send a non-streaming `Converse` request.

### Sampling settings on Claude

As on [Anthropic](anthropic.md#sampling-settings), a Claude request that thinks drops `temperature` other than `1`, `top_p` below `0.95` and `top_k`, and Claude Haiku 4.5, Sonnet 4.5 and 4.6, and Opus 4.5 and 4.6 drop `top_p` when it's set together with `temperature`, silently, since Bedrock rejects them.

### Stop sequences

Converse rejects [`stop_sequences`][pydantic_ai.settings.ModelSettings.stop_sequences] with a 400 for the OpenAI (GPT and gpt-oss), xAI Grok, Qwen, Google Gemma, Z.AI GLM, Moonshot AI Kimi, MiniMax and NVIDIA Nemotron models, DeepSeek V3.2, Writer Palmyra Vision, and Mistral's Devstral, Magistral, Ministral 3, Mistral Large 3 and Voxtral. On those models, Pydantic AI drops the setting with an [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] instead of sending it, so the response isn't cut off at a stop sequence. Claude, Amazon Nova, Meta Llama, DeepSeek R1 and the older Mistral models take it.

### Thinking and structured output

Claude answers a forced tool choice without thinking, and manual extended thinking
(`bedrock_additional_model_requests_fields={'thinking': {'type': 'enabled', ...}}`) rejects one outright. So while a
Claude request thinks, whether because of a thinking setting or because the model thinks by default (Claude Opus 5 and
later, Claude Sonnet 5, Claude Haiku 5.5, Claude Fable 5), Pydantic AI doesn't force the output tool:

- A bare structured `output_type` uses [`NativeOutput`][pydantic_ai.output.NativeOutput] where Bedrock supports it for
  the model. Otherwise it keeps tool output, with the output tool offered under `toolChoice={'auto': {}}` and a text
  response retried. Extended thinking falls back to [`PromptedOutput`][pydantic_ai.output.PromptedOutput] instead.
- An explicit [`ToolOutput`][pydantic_ai.output.ToolOutput] offers the output tool under `toolChoice={'auto': {}}`.

To keep forced tool output, turn thinking off with `thinking=False` where the model allows it.
See AWS's [adaptive thinking documentation](https://docs.aws.amazon.com/bedrock/latest/userguide/claude-messages-adaptive-thinking.html)
and [forced tool use restrictions](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages-tool-use.html#model-parameters-anthropic-claude-forced-tool-use).

For Claude, Bedrock compiles strict schemas with Anthropic's
[schema complexity limits](anthropic.md#schema-complexity-limits), which Pydantic AI checks the same way: a bare
structured `output_type` whose schema is over them keeps tool output, and explicitly strict schemas over them raise a
[`ModelRequestRejectedError`][pydantic_ai.exceptions.ModelRequestRejectedError] before the request is sent.

[Amazon Ergo 1.0](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html)
supports [`NativeOutput`][pydantic_ai.output.NativeOutput] on Converse. The global and US cross-region inference
profiles are `bedrock:global.amazon.ergo-1.0` and `bedrock:us.amazon.ergo-1.0`.

Native Output is sent as Converse's `outputConfig`, which a `botocore` released before Bedrock added it rejects before
sending. That can happen on AWS Lambda, where the runtime's bundled `botocore` can shadow a newer one. With such a
`botocore`, Pydantic AI treats Native Output as unsupported: a bare structured `output_type` uses the output mode it
would use for a model without Native Output, and an explicit [`NativeOutput`][pydantic_ai.output.NativeOutput] raises
a [`UserError`][pydantic_ai.exceptions.UserError] asking you to upgrade `boto3` and `botocore`.

The output mode is chosen on the run's first request and kept for the rest of the run (except behind a
[`FallbackModel`][pydantic_ai.models.fallback.FallbackModel], where each model chooses on every request), so a thinking
setting that changes from step to step doesn't add or remove the output tool between requests and
[invalidate the prompt cache](../capabilities/caching.md#what-invalidates-a-cache). A Claude run that starts with tool
output keeps it once thinking turns on, with the output tool offered under `toolChoice={'auto': {}}`. OpenAI GPT-5.6,
GPT-6, GPT-6.1, GPT-6.2 and GPT-6.3 accept output tools while they think, so they keep tool output, with the same `toolChoice`
as without thinking (see [OpenAI GPT tool choice](#openai-gpt-tool-choice)). Models other than Claude, xAI Grok, and
OpenAI GPT-5.6, GPT-6, GPT-6.1, GPT-6.2 and GPT-6.3 don't accept output tools alongside thinking, so there a request that thinks switches
to [`NativeOutput`][pydantic_ai.output.NativeOutput] or [`PromptedOutput`][pydantic_ai.output.PromptedOutput].

xAI Grok 4.6 and 4.7 (`us.xai.grok-4.6`, `global.xai.grok-4.6`, `us.xai.grok-4.7`, `global.xai.grok-4.7`) always
reason, and Pydantic AI keeps forcing tool choice with them, since Converse accepts a forced tool choice with Grok 4.6
while it reasons. A `thinking` setting does not change this: `tool_choice='required'`, a single forced tool, and
[`ToolOutput`][pydantic_ai.output.ToolOutput] keep working.

### OpenAI GPT tool choice

On Converse, Pydantic AI sends a `toolChoice` to GPT-5.6 Sol, GPT-6 Sol and Astra, GPT-6.1 Sol and Terra, GPT-6.2
Sol and Astra, and GPT-6.3 Astra, with or without thinking: `tool_choice='required'`, a single forced tool, and an output tool send a forced `toolChoice`, and
function tools in a run that can end with text are offered under `toolChoice={'auto': {}}`.

GPT-5.6 Terra, GPT-5.6 Luna and GPT-6 Luna accept a forced `toolChoice` too, but Pydantic AI doesn't send one to them:
in live runs, forcing made GPT-5.6 Terra (at `thinking='low'` and `'high'`) and GPT-6 Luna (at `thinking='low'`)
answer wrong more often, and GPT-5.6 Luna take extra requests to finish runs with both function tools and an output
tool. Their output tool is offered without a forced `toolChoice`, and `tool_choice='required'` or a single forced tool
raises a [`UserError`][pydantic_ai.exceptions.UserError] unless you set the profile opt-in, which forces tool use with
them as with the other seven:
`BedrockConverseModel('global.openai.gpt-6-luna', profile={'bedrock_supports_tool_choice': True})`.

### Claude thinking from other platforms

Claude's thinking signatures and redacted thinking are verified on every platform, so history from [`AnthropicModel`](anthropic.md#history-across-platforms), on the Anthropic API or any other client, continues on a Claude model here with its thinking, and the other way round: for Claude models, `BedrockConverseModel` has the `anthropic` [canonical system](../message-history.md#sending-history-to-another-provider). It recognizes them by the profile's `bedrock_thinking_variant`, which you can set to `'anthropic'` in `profile=` for a model the name doesn't identify, such as an [application inference profile](#using-aws-application-inference-profiles). Other models keep their reasoning to Bedrock. For an application inference profile that routes to GPT-5.6, GPT-6, GPT-6.1 or GPT-6.2, set it to `'openai_responses'`, so their encrypted reasoning isn't sent to Claude models on Bedrock.

### Thinking block binding

Claude Fable 5.1 and 5.2, Mythos 5.2, Opus 5.5 and 5.6, Sonnet 5.5 and 5.6, and Haiku 5.5 bind each thinking block to the conversation prefix that produced it, and reject a replay once that prefix changes, as when the framing announcement joins the system prompt on a retry. See [Thinking block binding](anthropic.md#thinking-block-binding) for which models and accounts enforce the check. When Bedrock rejects the request for that reason, `BedrockConverseModel` retries it once with `thinking.block_binding.prefix_mismatch_behavior='drop_block'` in `additionalModelRequestFields`, as `AnthropicModel` does, and emits an [`AnthropicStaleThinkingBlockWarning`][pydantic_ai.models.bedrock.AnthropicStaleThinkingBlockWarning]. The drop is reported on [`ModelResponse.provider_details`][pydantic_ai.messages.ModelResponse.provider_details] under `'input_transformations'`, and as a `bedrock.input_transformations` span event. Converse doesn't say which blocks `drop_block` dropped, so the report is also recorded on every later response to a request that asked for the drop up front and replayed a thinking block, whether or not Bedrock actually found a stale one. Pydantic AI marks the response in its reserved `__pydantic_ai__` metadata, so later requests of that conversation ask for it up front instead of being rejected first. Only that mark is read back, never `provider_details`, so [client-held history](../message-history.md) that went through [`sanitize_messages()`][pydantic_ai.messages.sanitize_messages] can't choose the recovery policy, and a conversation stored before the mark existed gets one rejected request, which retries as above, before it is marked. **The model no longer sees that turn's reasoning.** A `block_binding`, or a non-`adaptive` thinking type, in `bedrock_additional_model_requests_fields` opts out of the retry.

### Array constraints in structured output

For Claude, GLM, Qwen, and Gemma models that support structured output, Pydantic AI moves array `contains`
constraints into field descriptions when using [`NativeOutput`][pydantic_ai.output.NativeOutput] or explicitly strict tools. Bedrock rejects this
keyword for these models. The description preserves the constraint as a hint; Bedrock does not enforce it.
For Claude, this also applies to nullable arrays expressed as `type: ['array', 'null']`.
Non-strict tools keep the original constraint.

### Custom HTTP headers

Use [`ModelSettings.extra_headers`][pydantic_ai.settings.ModelSettings.extra_headers] to add HTTP headers to
`Converse`, `ConverseStream`, and `CountTokens` requests. This is useful for routing requests through an API gateway
or proxy that requires custom headers:

```python
from pydantic_ai import Agent
from pydantic_ai.models.bedrock import BedrockModelSettings

agent = Agent(
    'bedrock:us.amazon.nova-micro-v1:0',
    model_settings=BedrockModelSettings(
        extra_headers={'X-Tenant-ID': 'example-tenant'},
    ),
)
```

Do not use `extra_headers` to override headers managed by boto3, such as `Authorization`, `User-Agent`, `X-Amz-Date`,
`Host`, or `Content-Length`. These values may be ignored or cause the request to fail.

### Service tier

Bedrock supports controlling the [service tier](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles.html) to manage throughput and cost.
You can use the unified [`service_tier`][pydantic_ai.settings.ModelSettings.service_tier] field or the provider-specific [`bedrock_service_tier`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_service_tier] field. `bedrock_service_tier` takes precedence over the unified field when both are set.

The unified field maps as follows for Bedrock:

- `'auto'`: the `serviceTier` field is omitted from the request, so AWS applies its server-side default (Standard tier).
- `'default'`: explicitly sent as `{'type': 'default'}` — opts out of any future server-side auto-promotion to premium tiers.
- `'flex'`: sent as `{'type': 'flex'}`.
- `'priority'`: sent as `{'type': 'priority'}`.

To request Bedrock's `'reserved'` tier (which requires a pre-purchased capacity reservation), set [`bedrock_service_tier`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_service_tier] directly — it isn't reachable through the unified field.

### Prompt Caching

Bedrock supports [prompt caching](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html) on Anthropic, Nova and Amazon Ergo models so you can reuse expensive context across requests.

The provider-agnostic way to enable it is the unified [`ModelSettings.cache`][pydantic_ai.settings.ModelSettings.cache] setting (or the [`Caching`][pydantic_ai.capabilities.Caching] capability): on supporting Bedrock models, `cache=True` places cache points at the end of the tool definitions, the static instructions and the conversation, equivalent to `bedrock_cache_instructions`, `bedrock_cache_tool_definitions` and `bedrock_cache_messages` below. After a turn that adds more than about 20 content blocks, such as a dozen parallel tool calls and their results, the end of the previous request gets a cache point too, since Bedrock only looks back about 20 blocks for the previous request's cache entry. A requested `'1h'` retention is forwarded on the Claude models AWS grants the 1-hour TTL to, and snaps to the default 5 minutes on Nova and the other Claude models; on Ergo it snaps to the provider default with no `ttl` from `cache`. For Ergo, Pydantic AI currently enables only the explicit instruction cache point (at AWS's 30-minute default); tool-definition caching, message checkpoints and [`CachePoint`][pydantic_ai.messages.CachePoint] markers stay off. An explicit `'5m'` or `'1h'` on `bedrock_cache_instructions` sends the same cache point without a `ttl` — Bedrock rejects an explicit `ttl` on Ergo — so the provider's 30-minute default applies there too. Ergo may also cache implicitly without an explicit breakpoint, which AWS lists as supported for the model. See [Caching](../capabilities/caching.md) for the cost trade-off. The provider-specific `bedrock_cache_*` settings take precedence when any is set.

Beyond that, Pydantic AI provides four provider-specific ways to use prompt caching:

1. **Cache User Messages with [`CachePoint`][pydantic_ai.messages.CachePoint]**: Insert a `CachePoint` marker to cache everything before it in the current user message. A `CachePoint` at the start of a user prompt part has nothing before it in that message, so it caches everything up to the end of the previous user message instead. Pass `CachePoint(ttl='1h')` to opt into the extended cache duration.
2. **Cache System Instructions**: Set [`BedrockModelSettings.bedrock_cache_instructions`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_cache_instructions] to `True` (uses the provider's default TTL: 5 minutes for Claude and Nova, 30 minutes for Ergo) or specify `'5m'` / `'1h'` directly. When you have both static and dynamic [instructions](../agent.md#instructions), the cache point is placed after the last static instruction, so dynamic instructions can change without invalidating the static cache. Dynamic instructions with [`on_change='append'`](../agent.md#appending-instruction-changes) sort between the two, since their changes are appended to the history rather than rewriting the prefix, and get a second cache point after them. The first one is what a new conversation reads even when its append-mode instructions differ, such as per-user memory, and the second also covers append-mode instructions that are the same in every conversation, such as the catalogs Pydantic AI computes.
3. **Cache Tool Definitions**: Set [`BedrockModelSettings.bedrock_cache_tool_definitions`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_cache_tool_definitions] to `True` (uses 5m TTL by default) or specify `'5m'` / `'1h'` directly.
4. **Cache All Messages**: Set [`BedrockModelSettings.bedrock_cache_messages`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_cache_messages] to `True` (uses 5m TTL by default) or specify `'5m'` / `'1h'` directly to automatically cache the last user message.

Anthropic models reject a request where a one-hour cache point comes after a five-minute one (cache points are processed in tools, then system, then messages order), so when a one-hour cache point follows five-minute ones, those earlier cache points are raised to one hour.

!!! note "Minimum Token Threshold"
    AWS only serves cached content once a segment crosses the provider-specific minimum token thresholds (see the [Bedrock prompt caching docs](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html)). Short prompts or tool definitions below those limits will bypass the cache, so don't expect savings for tiny payloads.

#### Example 1: Automatic Message Caching

Use `bedrock_cache_messages` to automatically cache the last user message:

```python {test="skip - prints Bedrock's cache token counts, which a mocked model does not report"}
from pydantic_ai import Agent
from pydantic_ai.models.bedrock import BedrockModelSettings

handbook = '...'  # a long document, above the model's minimum cacheable length

agent = Agent(
    '{{ bedrock:medium }}',
    model_settings=BedrockModelSettings(
        bedrock_cache_messages=True,  # Automatically caches the last message
    ),
)

# The last message, including the handbook, is cached - no need for a manual CachePoint
result1 = agent.run_sync(
    f'Here is our employee handbook:\n\n{handbook}\n\nHow many vacation days do new employees get?'
)

# The follow-up continues the conversation, so it starts with the cached prefix
result2 = agent.run_sync('And after five years?', message_history=result1.all_messages())
print(f'Cache write: {result1.response.usage.cache_write_tokens}')
print(f'Cache read: {result2.response.usage.cache_read_tokens}')
```

#### Example 2: Comprehensive Caching Strategy

Combine multiple cache settings for maximum savings:

```python
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelSettings

model = BedrockConverseModel('{{ bedrock:medium.name }}')
agent = Agent(
    model,
    instructions='Detailed instructions...',
    model_settings=BedrockModelSettings(
        bedrock_cache_instructions=True,       # Cache system instructions
        bedrock_cache_tool_definitions='1h',   # Cache tool definitions with 1h TTL
        bedrock_cache_messages=True,           # Also cache the last message
    ),
)


@agent.tool
def search_docs(ctx: RunContext, query: str) -> str:
    """Search documentation."""
    return f'Results for {query}'


result = agent.run_sync('Search for Python best practices')
print(result.output)
#> Follow PEP 8, write tests and use type hints.
```

#### Example 3: Fine-Grained Control with CachePoint

Use manual `CachePoint` markers to control cache locations precisely:

```python
from pydantic_ai import Agent, CachePoint

agent = Agent(
    '{{ bedrock:medium }}',
    instructions='Instructions...',
)

# Manually control cache points for specific content blocks
result = agent.run_sync([
    'Long context from documentation...',
    CachePoint(),  # Cache everything up to this point
    'First question'
])
print(result.output)
#> The documentation answers it in its first section.
```

#### Accessing Cache Usage Statistics

Access cache usage statistics via [`RequestUsage`][pydantic_ai.usage.RequestUsage]:

```python {test="skip - prints Bedrock's cache token counts, which a mocked model does not report"}
from pydantic_ai import Agent, CachePoint

agent = Agent('{{ bedrock:medium }}')


async def main():
    result = await agent.run(
        [
            'Reference material...',
            CachePoint(),
            'What changed since last time?',
        ]
    )
    usage = result.usage
    print(f'Cache writes: {usage.cache_write_tokens}')
    print(f'Cache reads: {usage.cache_read_tokens}')
```

#### Cache Point Limits

Bedrock enforces a maximum of 4 cache points per request. Pydantic AI automatically manages this limit to ensure your requests always comply without errors.

##### How Cache Points Are Allocated

Cache points can be placed in three locations:

1. **System Prompt**: Via `bedrock_cache_instructions` setting (adds cache point after the last static system prompt block, and a second one after any `on_change='append'` instructions)
2. **Tool Definitions**: Via `bedrock_cache_tool_definitions` setting (adds cache point to last tool definition)
3. **Messages**: Via `CachePoint` markers or `bedrock_cache_messages` setting (adds cache points to message content)

Each setting uses **at most 1 cache point**, but you can combine them. The exceptions are `bedrock_cache_instructions` with append-mode instructions, and `bedrock_cache_messages`: after a turn that adds more than about 20 content blocks, it also marks the end of the previous request, since Bedrock only looks back about 20 blocks for the previous request's cache entry.

##### Automatic Cache Point Limiting

When cache points from all sources (settings + `CachePoint` markers) exceed 4, Pydantic AI automatically removes the cache point after the append-mode instructions first (when another one ends the static instructions or system prompt), then excess cache points from **older message content** (keeping the most recent ones).

```python
from pydantic_ai import Agent, CachePoint
from pydantic_ai.models.bedrock import BedrockModelSettings

agent = Agent(
    '{{ bedrock:medium }}',
    instructions='Instructions...',
    model_settings=BedrockModelSettings(
        bedrock_cache_instructions=True,      # 1 cache point
        bedrock_cache_tool_definitions=True,  # 1 cache point
    ),
)

@agent.tool_plain
def search() -> str:
    return 'data'


# Already using 2 cache points (instructions + tools)
# Can add 2 more CachePoint markers (4 total limit)
result = agent.run_sync([
    'Context 1', CachePoint(),  # Oldest - will be removed
    'Context 2', CachePoint(),  # Will be kept (3rd point)
    'Context 3', CachePoint(),  # Will be kept (4th point)
    'Question'
])
# Final cache points: instructions + tools + Context 2 + Context 3 = 4
print(result.output)
#> The answer draws on the three most recent contexts.
```

**Key Points**:

- Tool cache points and the cache point after the static instructions are **always preserved**
- When static instructions or a system prompt come before them, the cache point after `on_change='append'` instructions is dropped before any message cache point: within a conversation the message cache points already cover those instructions
- The cache point created by `bedrock_cache_messages` is **always preserved** (as it's the newest message cache point)
- Additional `CachePoint` markers in messages are removed from oldest to newest when the limit is exceeded
- This ensures critical caching (instructions/tools) is maintained while still benefiting from message-level caching

### `provider` argument

You can provide a custom `BedrockProvider` via the `provider` argument. This is useful when you want to specify credentials directly or use a custom boto3 client:

```python
from pydantic_ai import Agent
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.providers.bedrock import BedrockProvider

# Using AWS credentials directly
model = BedrockConverseModel(
    '{{ bedrock:medium.name }}',
    provider=BedrockProvider(
        region_name='us-east-1',
        aws_access_key_id='your-access-key',
        aws_secret_access_key='your-secret-key',
    ),
)
agent = Agent(model)
...
```

You can also pass a pre-configured boto3 client:

```python
import boto3

from pydantic_ai import Agent
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.providers.bedrock import BedrockProvider

# Using a pre-configured boto3 client
bedrock_client = boto3.client('bedrock-runtime', region_name='us-east-1')
model = BedrockConverseModel(
    '{{ bedrock:medium.name }}',
    provider=BedrockProvider(bedrock_client=bedrock_client),
)
agent = Agent(model)
...
```

### Using AWS Application Inference Profiles

AWS Bedrock supports [custom application inference profiles](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-create.html) for cost tracking and resource management. Set [`bedrock_inference_profile`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_inference_profile] to route requests through an inference profile while keeping the base model name for detecting model capabilities:

```python
from pydantic_ai import Agent
from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelSettings
from pydantic_ai.providers.bedrock import BedrockProvider

provider = BedrockProvider(region_name='us-east-2')

model = BedrockConverseModel(
    'us.anthropic.claude-opus-4-5-20251101-v1:0',
    provider=provider,
    settings=BedrockModelSettings(
        bedrock_inference_profile='arn:aws:bedrock:us-east-2:123456789012:application-inference-profile/my-profile',
    ),
)

agent = Agent(model)
```

You don't need this for a system-defined (cross-region) inference profile ARN or a foundation model ARN: since Pydantic AI v2.59.0, you can pass either directly as the model name, and Pydantic AI detects the capabilities of the model it names. An application inference profile ARN doesn't name its model, so it still needs `bedrock_inference_profile`.

### Configuring Retries

These boto3 retries are Bedrock's provider SDK retry layer — boto3 counts from the other side, so `Config(retries={'max_attempts': N})` allows `1 + N` total attempts — and there is no `httpx2` transport layer beneath boto3, so this is the only retry layer between the agent's retry budgets and the network. See [Retry multiplication](../retries.md#retry-multiplication) for how the layers stack.

Bedrock uses boto3's built-in retry mechanisms, which are configured per client, so [`ModelSettings['max_retries']`](../retries.md#setting-the-sdk-retry-count-per-request) has no effect on Bedrock. You can configure retry behavior by passing a custom boto3 client with retry settings:

```python
import boto3
from botocore.config import Config

from pydantic_ai import Agent
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.providers.bedrock import BedrockProvider

# Configure retry settings
config = Config(
    retries={
        'max_attempts': 5,
        'mode': 'adaptive'  # Recommended for rate limiting
    }
)

bedrock_client = boto3.client(
    'bedrock-runtime',
    region_name='us-east-1',
    config=config
)

model = BedrockConverseModel(
    'us.amazon.nova-micro-v1:0',
    provider=BedrockProvider(bedrock_client=bedrock_client),
)
agent = Agent(model)
```

Once Pydantic AI gives up on a model request, because it was cancelled or its [`request_timeout`](../timeouts.md#model-request-deadlines) passed, boto3 starts no further retry of it. The same holds for a token count that was cancelled, and for a [`BedrockEmbeddingModel`][pydantic_ai.embeddings.bedrock.BedrockEmbeddingModel] request that was cancelled, for example by an `asyncio.timeout` or `anyio.fail_after` deadline. An attempt boto3 already started still runs to its end in boto3's thread.

#### Retry Modes

- `'legacy'` (default): 5 attempts, basic retry behavior
- `'standard'`: 3 attempts, more comprehensive error coverage
- `'adaptive'`: 3 attempts with client-side rate limiting (recommended for handling `ThrottlingException`)

For more details on boto3 retry configuration, see the [AWS boto3 documentation](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/retries.html).

!!! note
    Unlike other providers that use httpx for HTTP requests, Bedrock uses boto3's native retry mechanisms. The retry strategies described in [Transport retries](../retries.md#transport-retries) do not apply to Bedrock.

### Concurrent requests

boto3 is synchronous, so `BedrockConverseModel` makes each Bedrock call, and reads each event of a streamed response, in a worker thread through [`anyio.to_thread.run_sync`][anyio.to_thread.run_sync]. These threads come from AnyIO's default thread limiter, which allows 40 at a time per event loop and is shared with everything else on that loop that runs sync code in AnyIO's worker threads, such as sync tools and other sync functions the agent runs for you, and Starlette's and FastAPI's sync endpoints. [`BedrockEmbeddingModel`](../embeddings.md#concurrency-settings) makes each of its requests in one of these threads too. A [thread executor](../tools-advanced.md#thread-executor-for-long-running-servers) moves the agent's sync functions off the limiter, but not Bedrock's own calls. A non-streamed request holds its thread until the response arrives, and a streamed one holds a thread while it waits for each event, which is most of its life.

Once all 40 are taken, a request waits for a free thread, both to be sent and to read each event of its stream. The wait counts toward [`request_timeout`](../timeouts.md#model-request-deadlines) and [`first_event_timeout`](../timeouts.md#waiting-for-the-first-event), so a healthy request can fail with [`ModelRequestTimeout`][pydantic_ai.exceptions.ModelRequestTimeout], and a [`FallbackModel`](overview.md#fallback-model) falls back on it. Raising `max_pool_connections` in the boto3 client's `Config` doesn't help: the requests are waiting for a thread, not a connection.

To allow more requests at once, raise the limit at startup, from inside the event loop:

```python {title="bedrock_thread_limit.py"}
import anyio.to_thread


async def main():
    anyio.to_thread.current_default_thread_limiter().total_tokens = 100  # (1)!
    ...
```

1. Each event loop has its own default limiter, so set it in the loop your agents run in, such as at the top of `main()` or in your server's lifespan handler, before the requests start. The limit is the number of worker threads that can run at once, so size it for the Bedrock requests and sync functions you expect in flight together.

## Bedrock Mantle

[Amazon Bedrock Mantle](https://docs.aws.amazon.com/bedrock/latest/userguide/bedrock-mantle.html) serves OpenAI GPT-5.x and GPT-OSS models through an OpenAI-compatible API. See [OpenAI model routes](#bedrock-openai-model-routes) for which models are also available through Converse. Use the `bedrock-mantle:` prefix:

```python
from pydantic_ai import Agent

agent = Agent('bedrock-mantle:openai.gpt-5.6-luna')
```

It requires the `bedrock-mantle` optional group:

```bash
pip/uv-add "pydantic-ai-slim[bedrock-mantle]"
```

The [`BedrockMantleProvider`][pydantic_ai.providers.bedrock_mantle.BedrockMantleProvider] authenticates with the same AWS credentials as the [Converse route](#environment-variables) — a bearer token via `AWS_BEARER_TOKEN_BEDROCK`, or AWS access keys / profile via SigV4 — and derives its endpoint from `region_name` (or the `AWS_DEFAULT_REGION` / `AWS_REGION` environment variables). With SigV4, a failed refresh of temporary credentials raises a [`ModelConnectionError`][pydantic_ai.exceptions.ModelConnectionError], as on the [Converse route](#configuration). Missing credentials, and an AWS SSO profile whose login is missing or expired, raise the OpenAI SDK's `OpenAIError` instead.

The model name determines the endpoint family:

| Model name | Interface |
|---|---|
| GPT-5.4+, e.g. `bedrock-mantle:openai.gpt-5.6-luna` | OpenAI Responses at `/openai/v1` |
| GPT-OSS, e.g. `bedrock-mantle:openai.gpt-oss-120b` | OpenAI Responses at `/v1` |
| GPT-OSS Safeguard, e.g. `bedrock-mantle:openai.gpt-oss-safeguard-20b` | OpenAI Chat Completions at `/v1` |

To use a custom Mantle origin (for example a proxy), pass a `base_url` to [`BedrockMantleProvider`][pydantic_ai.providers.bedrock_mantle.BedrockMantleProvider]; its origin (with any `/openai/v1` or `/v1` suffix stripped) is used to route between the two endpoint families per model, just like `region_name`:

```python
from pydantic_ai import Agent
from pydantic_ai.models.bedrock_mantle import BedrockMantleResponsesModel
from pydantic_ai.providers.bedrock_mantle import BedrockMantleProvider

provider = BedrockMantleProvider(base_url='https://bedrock-mantle.us-east-1.api.aws/openai/v1')
model = BedrockMantleResponsesModel('openai.gpt-5.6-luna', provider=provider)
agent = Agent(model)
```

### Feature support

Mantle models are served by Pydantic AI's OpenAI model classes — [`BedrockMantleResponsesModel`][pydantic_ai.models.bedrock_mantle.BedrockMantleResponsesModel] and [`BedrockMantleChatModel`][pydantic_ai.models.bedrock_mantle.BedrockMantleChatModel] — so they accept the same settings as the direct [OpenAI](openai.md) models ([`OpenAIResponsesModelSettings`][pydantic_ai.models.openai.OpenAIResponsesModelSettings] and [`OpenAIChatModelSettings`][pydantic_ai.models.openai.OpenAIChatModelSettings]).

The Converse-route features above — [prompt caching](#prompt-caching), [service tier](#service-tier), and [application inference profiles](#using-aws-application-inference-profiles) — are specific to the Converse API and don't apply to the Mantle route. In particular [`bedrock_service_tier`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_service_tier] is a Converse setting; the Mantle models do forward the unified [`service_tier`][pydantic_ai.settings.ModelSettings.service_tier] as the OpenAI parameter of the same name, since they are served by the OpenAI model classes.

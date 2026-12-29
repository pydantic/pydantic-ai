---
description: "Debug and monitor Pydantic AI agents with Pydantic Logfire or any OpenTelemetry backend, tracing the model requests, tool calls and token usage of every run."
---

# Pydantic Logfire Debugging and Monitoring

While you build an agent, and once it is in production, its traces are how you find out why a run gave a wrong answer, took too long or cost too much. Pydantic AI emits OpenTelemetry traces of every run, model request and tool call; this page sets up [Pydantic Logfire](#pydantic-logfire) to view them, and covers [any other OpenTelemetry backend](#otel-without-logfire) too.

Applications that use LLMs have some challenges that are well known and understood: LLMs are **slow**, **unreliable** and **expensive**.

These applications also have some challenges that most developers have encountered much less often: LLMs are **fickle** and **non-deterministic**. Subtle changes in a prompt can completely change a model's performance, and there's no `EXPLAIN` query you can run to understand why.

!!! danger "Warning"
    From a software engineers point of view, you can think of LLMs as the worst database you've ever heard of, but worse.

    If LLMs weren't so bloody useful, we'd never touch them.

To build successful applications with LLMs, we need new tools to understand both model performance, and the behavior of applications that rely on them.

LLM Observability tools that just let you understand how your model is performing are useless: making API calls to an LLM is easy, it's building that into an application that's hard.

## Pydantic Logfire

[Pydantic Logfire](https://pydantic.dev/logfire) is an AI engineering platform developed by the team who created and maintain Pydantic Validation and Pydantic AI. Logfire aims to let you understand your entire application: Gen AI, classic predictive AI, HTTP traffic, database queries and everything else a modern application needs, all using OpenTelemetry.

!!! tip "Pydantic Logfire is a commercial product"
    Logfire is a commercially supported, hosted platform with an extremely generous and perpetual [free tier](https://pydantic.dev/pricing/).
    You can sign up and start using Logfire in a couple of minutes. Logfire can also be self-hosted on the enterprise tier.

Pydantic AI has built-in (but optional) support for Logfire. That means if the `logfire` package is installed and configured and agent instrumentation is enabled then detailed information about agent runs is sent to Logfire. Otherwise there's virtually no overhead and nothing is sent.

Here's an example showing details of running the [Weather Agent](examples/weather-agent.md) in Logfire:

![Weather Agent Logfire](img/logfire-weather-agent.png)

A trace is generated for the agent run, and spans are emitted for each model request and tool call. When a model request ends with an error, streamed or not, its span records an exception event and its status is set to ERROR. A failure that an [`on_model_request_error`][pydantic_ai.capabilities.AbstractCapability.on_model_request_error] hook recovers from isn't recorded there, and neither is an error your own code raises while it consumes a stream.

## Using Logfire

The quickest way to start is the Logfire wizard. Run it from your project:

```bash
uvx logfire-cli wizard --task pydantic-ai
```

It signs you in (or creates a free account), picks or creates a project, and hands the instrumentation to your coding agent, which then checks that the first trace arrived. If a coding agent is already doing the setup, it can run `uvx logfire-cli --no-input --output json wizard --task pydantic-ai --print-prompt` and follow the instructions it returns.

To set it up by hand instead, you'll need a Logfire [account](https://logfire.pydantic.dev). The Logfire Python SDK is included with `pydantic-ai`:

```bash
pip/uv-add pydantic-ai
```

Or if you're using the slim package, you can install it with the `logfire` optional group:

```bash
pip/uv-add "pydantic-ai-slim[logfire]"
```

Then authenticate your local environment with Logfire:

```bash
uvx logfire-cli auth
```

And connect this directory to a project to send data to, new or existing:

```bash
uvx logfire-cli init
```

This will write to a `.logfire` directory in the current working directory, which the Logfire SDK will use for configuration at run time.

With that, you can start using Logfire to instrument Pydantic AI code:

```python {title="instrument_pydantic_ai.py" hl_lines="1 5 6"}
import logfire

from pydantic_ai import Agent

logfire.configure()  # (1)!
logfire.instrument_pydantic_ai()  # (2)!

agent = Agent('{{ openai:medium }}', name='hello_world_agent', instructions='Be concise, reply with one sentence.')  # (4)!
result = agent.run_sync('Where does "hello world" come from?')  # (3)!
print(result.output)
"""
The first known use of "hello, world" was in a 1974 textbook about the C programming language.
"""
```

1. [`logfire.configure()`][logfire.configure] configures the SDK, by default it will find the write token from the `.logfire` directory, but you can also pass a token directly.
2. [`logfire.instrument_pydantic_ai()`][logfire.Logfire.instrument_pydantic_ai] enables instrumentation of Pydantic AI.
3. Since we've enabled instrumentation, a trace will be generated for each run, with spans emitted for models calls and tool function execution
4. Passing `name` is optional but recommended: it labels the agent's run span in Logfire. When omitted, the name is inferred from the variable the agent is assigned to and falls back to `'agent'` when it can't be (e.g. agents kept in a list or dict). This matters most when several agents run in one app and you need to tell their traces apart.

_(This example is complete, it can be run "as is")_

Which will display in Logfire thus:

![Logfire Simple Agent Run](img/logfire-simple-agent.png)

The [Logfire documentation](https://logfire.pydantic.dev/docs/) has more details on how to use Logfire,
including how to instrument other libraries like [HTTPX](https://logfire.pydantic.dev/docs/integrations/http-clients/httpx/) and [FastAPI](https://logfire.pydantic.dev/docs/integrations/web-frameworks/fastapi/).

Since Logfire is built on [OpenTelemetry](https://opentelemetry.io/), you can use the Logfire Python SDK to send data to any OpenTelemetry collector, see [below](#using-opentelemetry).

### Use Logfire for local development, even if production uses something else {#local-development}

You can use Logfire while you develop, whatever your company runs in production. Logfire's [free tier](https://pydantic.dev/pricing/) needs only a GitHub login, and setup is the two commands and two lines of code above.

Pydantic AI's instrumentation is plain OpenTelemetry, so the same spans can go to your company's backend in production and to Logfire on your laptop. Tell Logfire to send only when it has a token:

```python {test="skip - sends to Logfire whenever the environment has a Logfire token"}
import logfire

logfire.configure(send_to_logfire='if-token-present')
logfire.instrument_pydantic_ai()
```

On your machine, `logfire.configure()` reads the token from the `.logfire` directory that `logfire-cli init` wrote, which is gitignored. A deployment without that directory or a `LOGFIRE_TOKEN` sends nothing to Logfire (`.gitignore` does not keep it out of a Docker build context, so exclude it there too), and the Logfire SDK still exports to the backend set in the standard `OTEL_EXPORTER_OTLP_ENDPOINT` environment variable, as shown [below](#otel). If your application sets up its own OpenTelemetry SDK in production instead, call `logfire.configure()` and `logfire.instrument_pydantic_ai()` only when developing locally, and use [`Agent.instrument_all()`][pydantic_ai.agent.Agent.instrument_all] in production: it uses the global OpenTelemetry providers your SDK set up.

### Debugging

To demonstrate how Logfire can let you visualise the flow of a Pydantic AI run, here's the view you get from Logfire while running the [chat app examples](examples/chat-app.md):

{{ video('a764aff5840534dc77eba7d028707bfa', 25) }}

[Realtime (speech-to-speech) sessions](realtime/observability.md) are instrumented by the same
`logfire.instrument_pydantic_ai()` call: a session appears as an agent run whose child spans mark
each model response, tool call, and turn boundary as the live conversation unfolds.

### Monitoring Performance

We can also query data with SQL in Logfire to monitor the performance of an application. Here's a real world example of using Logfire to monitor Pydantic AI runs inside Logfire itself:

![Logfire monitoring Pydantic AI](img/logfire-monitoring-pydanticai.png)

### Monitoring HTTP Requests

As per Hamel Husain's influential 2024 blog post ["Fuck You, Show Me The Prompt."](https://hamel.dev/blog/posts/prompt/)
(bear with the capitalization, the point is valid), it's often useful to be able to view the raw HTTP requests and responses made to model providers.

To observe raw HTTP requests made to model providers, you can use Logfire's [HTTPX instrumentation](https://logfire.pydantic.dev/docs/integrations/http-clients/httpx/). Provider SDKs use either `httpx` or [`httpx2`](https://httpx2.pydantic.dev/) internally, except for [Bedrock](models/bedrock.md), which uses boto3:


```py {title="with_logfire_instrument_httpx.py" hl_lines="7"}
import logfire

from pydantic_ai import Agent

logfire.configure()
logfire.instrument_pydantic_ai()
logfire.instrument_httpx(capture_all=True)  # (1)!

agent = Agent('{{ openai:medium }}')
result = agent.run_sync('What is the capital of France?')
print(result.output)
#> The capital of France is Paris.
```

1. See the [`logfire.instrument_httpx` docs][logfire.Logfire.instrument_httpx] for more details. `capture_all=True` means both headers and body are captured for both the request and response.

    `httpx2` instrumentation requires `opentelemetry-instrumentation-httpx>=0.65b0`, which the [`logfire` extra](install.md#slim-install) installs for you. If you pin OpenTelemetry yourself and end up below that version, `logfire.instrument_httpx()` reports the missing requirement and emits no `httpx2` spans.

![Logfire with HTTPX instrumentation](img/logfire-with-httpx.png)

## Using OpenTelemetry

Pydantic AI's instrumentation uses [OpenTelemetry](https://opentelemetry.io/) (OTel), which Logfire is based on.

This means you can debug and monitor Pydantic AI with any OpenTelemetry backend.

Pydantic AI follows the [OpenTelemetry Semantic Conventions for Generative AI systems](https://opentelemetry.io/docs/specs/semconv/gen-ai/), so while we think you'll have the best experience using the Logfire platform :wink:, you should be able to use any OTel service with GenAI support.

### Logfire with an alternative OTel backend {#otel}

You can use the Logfire SDK completely freely and send the data to any OpenTelemetry backend.

Here's an example of configuring the Logfire library to send data to the excellent [otel-tui](https://github.com/ymtdzzz/otel-tui) — an open source terminal based OTel backend and viewer (no association with Pydantic Validation).

Run `otel-tui` with docker (see [the otel-tui readme](https://github.com/ymtdzzz/otel-tui) for more instructions):

```txt title="Terminal"
docker run --rm -it -p 4318:4318 --name otel-tui ymtdzzz/otel-tui:latest
```

then run,

```python {title="otel_tui.py" hl_lines="7 8" test="skip - exports spans to an OTLP collector on localhost and sets process-wide instrumentation"}
import os

import logfire

from pydantic_ai import Agent

os.environ['OTEL_EXPORTER_OTLP_ENDPOINT'] = 'http://localhost:4318'  # (1)!
logfire.configure(send_to_logfire=False)  # (2)!
logfire.instrument_pydantic_ai()
logfire.instrument_httpx(capture_all=True)

agent = Agent('{{ openai:medium }}')
result = agent.run_sync('What is the capital of France?')
print(result.output)
#> Paris
```

1. Set the `OTEL_EXPORTER_OTLP_ENDPOINT` environment variable to the URL of your OpenTelemetry backend. If you're using a backend that requires authentication, you may need to set [other environment variables](https://opentelemetry.io/docs/languages/sdk-configuration/otlp-exporter/). Of course, these can also be set outside the process, e.g. with `export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318`.
2. We [configure][logfire.configure] Logfire to disable sending data to the Logfire OTel backend itself. If you removed `send_to_logfire=False`, data would be sent to both Logfire and your OpenTelemetry backend.

Running the above code will send tracing data to `otel-tui`, which will display like this:

![otel tui simple](img/otel-tui-simple.png)

Running the [weather agent](examples/weather-agent.md) example connected to `otel-tui` shows how it can be used to visualise a more complex trace:

![otel tui weather agent](img/otel-tui-weather.png)

For more information on using the Logfire SDK to send data to alternative backends, see
[the Logfire documentation](https://logfire.pydantic.dev/docs/how-to-guides/alternative-backends/).

### OTel without Logfire

You can also emit OpenTelemetry data from Pydantic AI without using Logfire at all.

To do this, you'll need to install and configure the OpenTelemetry packages you need. To run the following examples, use

```txt title="Terminal"
uv run \
  --with 'pydantic-ai-slim[openai]' \
  --with opentelemetry-sdk \
  --with opentelemetry-exporter-otlp \
  raw_otel.py
```

```python {title="raw_otel.py" test="skip - exports spans to an OTLP collector on localhost and sets process-wide instrumentation"}
import os

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import set_tracer_provider

from pydantic_ai import Agent

os.environ['OTEL_EXPORTER_OTLP_ENDPOINT'] = 'http://localhost:4318'
exporter = OTLPSpanExporter()
span_processor = BatchSpanProcessor(exporter)
tracer_provider = TracerProvider()
tracer_provider.add_span_processor(span_processor)

set_tracer_provider(tracer_provider)

Agent.instrument_all()
agent = Agent('{{ openai:medium }}')
result = agent.run_sync('What is the capital of France?')
print(result.output)
#> Paris
```

### Alternative Observability backends

Because Pydantic AI uses OpenTelemetry for observability, you can easily configure it to send data to any OpenTelemetry-compatible backend, not just [Pydantic Logfire](#pydantic-logfire).

## Advanced usage

### Prompt-cache health

Instrumented agent runs report prompt-cache health without additional configuration:

| Attribute | Description |
|-----------|-------------|
| `pydantic_ai.cache.hit_ratio` | Fraction of the request's input tokens read from the prompt cache: `cache_read_tokens / input_tokens`, where input tokens include cache reads and writes. |
| `pydantic_ai.cache.established_tokens` | The cached-prefix size later requests are judged against, for the conversation and the response's provider, endpoint (`provider_url`), and model. It grows as the prefix does, and drops to whatever the current request established after a collapse, so an intentional bust is reported once rather than against a stale high-water mark. |
| `pydantic_ai.cache.collapsed` | `true` when the request read back less of the established prefix than it could have: more than 5% and at least 2,000 tokens short, the thresholds Claude Code uses for a prompt-cache miss. Message history is append-only, so any real shortfall means the prefix moved or the cache expired, including a partial move deep in the history. |
| `pydantic_ai.cache.missed_tokens` | Previously established tokens that were not read after a collapse. |
| `pydantic_ai.cache.collapse_reason` | Collapse classification: `unexpected`, `ttl_expired`, `compacted`, `unknown`, or `unreported`. More values may be added. |
| `pydantic_ai.cache.not_enabled` | `true` when the request was long enough to cache on a model that needs caching configured, but none was configured (see below). |
| `pydantic_ai.cache.requested_breakpoints` | The cache breakpoints an Anthropic request asked for, as paths into the request: `system[i]`, `tools[i]` and `messages[i].content[j]`, plus `automatic` for the breakpoint [automatic caching](capabilities/caching.md#anthropic) places itself (see below). The indices are into the request as sent to Anthropic, after consecutive request parts are merged into one message, not into the message history: a [`CachePoint`][pydantic_ai.messages.CachePoint] is marked on the block before it rather than being an entry of its own. |
| `pydantic_ai.cache.applied_breakpoints` | The breakpoints that request was sent with, after dropping the ones over Anthropic's limit. |

These attributes are on model-request spans only. The agent-run span carries no cache ratio, since one aggregated across requests to different models isn't interpretable (the OpenTelemetry GenAI conventions dropped cache attributes from `invoke_agent` spans for the same reason); compute a run-level figure from its `gen_ai.aggregated_usage.*` token counts if you need one.

Only an `unexpected` collapse — one that happens while the provider's documented retention window should still have been active — emits a `pydantic_ai.cache.collapse` span event for alerting and investigation, carrying `established_tokens`, `cache_read_tokens` and `missed_tokens` along with the `provider_name` and `model_name` that served the request. Every other classification is recorded on the span but stays silent, so the event means "cache reuse fell when the cache should still have been warm" rather than "something about caching happened". The detector sees usage and timing, not request content, so it reports that a miss happened, not what caused it; the [Caching](capabilities/caching.md#monitoring-cache-efficiency) page has a debugging order:

| `collapse_reason` | Meaning | Emits the event |
|-------------------|---------|-----------------|
| `unexpected` | The retention window should still have been active, so the cached prefix most likely changed. Check for prefix changes and the provider's cache diagnostics. | Yes |
| `ttl_expired` | The gap since the last request exceeded the provider's retention window. | No |
| `compacted` | A [`CompactionPart`][pydantic_ai.messages.CompactionPart] (from provider-native compaction, or a summary the application or `SummarizingCompaction` wrote) replaced the history before it, which shrinks the prefix by design. A summary that replaces one with the same text and `metadata` can't be told apart from it, so give each summary you write distinct `metadata`, as `SummarizingCompaction` does. | No |
| `unknown` | The provider publishes no retention window, so the collapse can't be attributed. | No |
| `unreported` | The response reported no cache usage at all (see below). | No |

A sustained collapse, such as a prefix that moves on every request so the provider keeps writing a cache nothing reads back, is recorded on every request's span, but emits the event once: it only fires again after a healthy read-back has re-stabilized the cache.

A response reporting neither cache reads nor writes is ambiguous: on providers that report cache writes (Anthropic, Bedrock) it means the cache wasn't engaged for that request — caching disabled, or a prompt below the provider's minimum cacheable size — while on providers that only report reads (OpenAI's implicit caching) it is what a full cache miss looks like. The established prefix was re-sent uncached either way, so the collapse and its missed tokens are recorded as `unreported`, but the cause can't be determined from usage alone, so no event is emitted. Before anything has been cached, such responses are ignored entirely.

Models such as Anthropic's, Bedrock's Claude and Nova, and OpenRouter's Anthropic routes only cache what the request asks them to. When a request of at least 4,096 input tokens (above every supported model's minimum cacheable prompt) goes to such a model with no caching configured (neither the unified [`cache`][pydantic_ai.settings.ModelSettings.cache] setting nor a provider-specific one), no [`CachePoint`][pydantic_ai.messages.CachePoint] in its history, and no cache usage reported, its span gets `pydantic_ai.cache.not_enabled` and a `pydantic_ai.cache.not_enabled` event carrying `input_tokens` and the `provider_name` and `model_name` that served it, once per conversation and model. Enable caching with `cache=True` or the [`Caching`][pydantic_ai.capabilities.Caching] capability; setting `cache=False` says it was left off on purpose, which isn't reported.

Anthropic allows at most four cache breakpoints per request, and the breakpoint automatic caching places takes one of them, so explicit [`CachePoint`][pydantic_ai.messages.CachePoint]s that don't fit are dropped, in the order [Caching](capabilities/caching.md#provider-translation) describes. That's the best the request can do rather than a mistake, so it isn't a warning: instead, an [`AnthropicModel`][pydantic_ai.models.anthropic.AnthropicModel] request with any breakpoint records `pydantic_ai.cache.requested_breakpoints` and `pydantic_ai.cache.applied_breakpoints` on its span, and a path in the first list that's missing from the second is a breakpoint that was dropped. Only the request records them, not the token count that [`count_tokens_before_request`][pydantic_ai.usage.UsageLimits.count_tokens_before_request] makes before it.

A request that the provider paused and resumed, such as an Anthropic `pause_turn` continuation, is one model request whose usage sums every segment's, so it is judged by its final segment, whose prompt carries the whole prefix. A response whose cache reads may be summed over a native tool's internal model calls, such as web search, is still judged, but doesn't raise the established prefix or re-arm the event, since its total isn't a prefix the next request can read back.

The established prefix is tracked per [conversation](message-history.md#correlating-runs-with-run_id-and-conversation_id), not per run, so a run that continues a conversation via `message_history` (including history that was serialized and loaded back) is judged against what the previous run cached. That is where a moved prefix most often shows: the first request of the next turn re-sends the prefix the previous turn cached, and anything that rewrote history in between — a history processor that compacts or clears tool results, a memory or todo write — makes it miss. (Provider-native compaction is recognized by its `CompactionPart` and classified `compacted`.) The marks are kept in the process's memory: a conversation's are forgotten once it has been idle for longer than any provider keeps a cache (24 hours), or when more than 4,096 conversations have been active more recently.

Model switches never register as collapses: the established prefix is tracked per provider, endpoint, and model, so a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] failover starts a fresh mark, and switching back is judged against the original one.

The retention window is the one the request's settings ask for, such as the unified `cache` setting, `anthropic_cache='1h'` or [`openai_prompt_cache_retention='24h'`][pydantic_ai.models.openai.OpenAIChatModelSettings.openai_prompt_cache_retention] on models before GPT-5.6, as resolved by [`Model.resolve_cache_retention()`][pydantic_ai.models.Model.resolve_cache_retention], or else the provider's documented [`default_cache_retention`][pydantic_ai.profiles.ModelProfile.default_cache_retention]. Explicit [`CachePoint`][pydantic_ai.messages.CachePoint] TTLs extend it; when there is no known retention, collapses stay `unknown` even if cache points carry TTLs.

To surface the same collapses as Python warnings during development and in CI, use Pydantic AI Harness's [Warn On Cache Busts](harness/warn-on-cache-busts.md) capability: it shares this detector and classification, and warns on `unexpected` and `unknown` collapses.

### Emitted metrics

In addition to spans, the instrumentation records the following [OpenTelemetry metrics](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-metrics/), all histograms:

| Metric | Unit | Description |
|--------|------|-------------|
| `gen_ai.client.token.usage` | `{token}` | Number of tokens used per model or embedding request, split by the `gen_ai.token.type` attribute (`input` or `output`). Defined by the GenAI semantic conventions. |
| `operation.cost` | `{USD}` | Estimated monetary cost of each model or embedding request, recorded when a price is known for the model. |
| `gen_ai.client.operation.time_to_first_chunk` | `s` | Time from issuing a streaming request to the first chunk being surfaced to the consumer. Only recorded for streaming requests; the same value is also set as the `gen_ai.response.time_to_first_chunk` attribute on the model request span. The span also still carries it under the metric's name, `gen_ai.client.operation.time_to_first_chunk`, which is deprecated there and will be removed in a future major version. |

Each metric point carries the `gen_ai.provider.name` (and legacy `gen_ai.system`), `gen_ai.operation.name`, `gen_ai.request.model`, and `gen_ai.response.model` attributes, so histograms can be broken down by provider and model.

!!! note "Stability and histogram buckets"
    `gen_ai.client.operation.time_to_first_chunk` is currently at **Development** stability in the [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/registry/metrics/gen_ai.client.inference.time_to_first_chunk.md) (where the equivalent metric is named `gen_ai.client.inference.time_to_first_chunk`), so its name or shape may change before stabilization. Both `gen_ai.client.token.usage` and `gen_ai.client.operation.time_to_first_chunk` advise the explicit bucket boundaries specified by the conventions. These are only advisories: you can override them by configuring a [View](https://opentelemetry.io/docs/specs/otel/metrics/sdk/#view) on your `MeterProvider`, and SDKs configured for exponential histogram aggregation (such as Logfire) ignore them entirely.

### Approval decisions

An instrumented run records each [deferred tool call](deferred-tools.md)'s approval decision as a `pydantic_ai.approval.decision` event when the decision is applied, with `gen_ai.tool.call.id`, `gen_ai.tool.name` and `pydantic_ai.approval.approved` attributes:

- An approved call has the event on its `execute_tool` span.
- A denied call has no span of its own, so the event goes on the run span, or on the calling tool's span when the call goes through [`ToolManager`][pydantic_ai.tool_manager.ToolManager]'s `handle_call`.
- A call that [`end_strategy='early'`](output.md#parallel-output-tool-calls) skips gets no event, and neither does a denial in a [realtime session](realtime/observability.md#logfire-instrumentation).

### Aggregated usage attribute names

By default, model request spans use the standard `gen_ai.usage.input_tokens` and `gen_ai.usage.output_tokens` attributes, while agent run spans use `gen_ai.aggregated_usage.input_tokens`, `gen_ai.aggregated_usage.output_tokens`, and `gen_ai.aggregated_usage.details.*`.

This avoids double-counting in observability backends that aggregate usage attributes across parent and child spans, since an agent run span reports the sum of its own model request spans' usage.

The token counts under `gen_ai.usage.details.*` and `gen_ai.aggregated_usage.details.*`, such as `cache_read_tokens`, `reasoning_tokens`, or a provider's per-modality counts, break the input and output totals down and are already included in them. Some also overlap each other: `cache_audio_read_tokens` is part of both `cache_read_tokens` and `input_audio_tokens`. Don't add them to the totals or to each other. Providers can also report counts that aren't tokens there, such as `web_search_requests`.

An agent run span reports what that run spent. A run that [delegates to another agent](multi-agent-applications.md#agent-delegation) does not include the delegate's tokens, whether or not the delegate is instrumented: if it is, its own run span reports them. So the agent run spans in a trace can be added up as they are — the total matches the sum of the `gen_ai.usage.*` attributes on the model request spans underneath them.

To add up cost per conversation instead of per trace, sub-agents included, use the `pydantic_ai.root_conversation_id` attribute described in [Correlating runs with `run_id` and `conversation_id`](message-history.md#correlating-runs-with-run_id-and-conversation_id).

!!! note "Custom namespace"
    The `gen_ai.aggregated_usage.*` namespace is a custom extension not part of the [OpenTelemetry Semantic Conventions for GenAI](https://opentelemetry.io/docs/specs/semconv/gen-ai/). It was introduced to work around double-counting in observability backends. If OpenTelemetry introduces an official convention for aggregated usage in the future, this namespace may be updated or deprecated.

If you want agent run spans to use the standard `gen_ai.usage.*` attributes and handle double-counting in your backend, disable aggregated usage attribute names:

```python
from pydantic_ai import Agent
from pydantic_ai.models.instrumented import InstrumentationSettings

Agent.instrument_all(InstrumentationSettings(use_aggregated_usage_attribute_names=False))
```

### Spans and attributes {#spans-and-attributes}

With the default format (`version=5`), Pydantic AI emits these spans, all under the OpenTelemetry instrumentation scope `pydantic-ai`:

| Span name | Emitted for | Main attributes |
|---|---|---|
| `invoke_agent {agent_name}` | Each agent run | `gen_ai.agent.name`, `gen_ai.conversation.id`, `pydantic_ai.all_messages`, `final_result`, `gen_ai.aggregated_usage.*` |
| `chat {model}` | Each model request | `gen_ai.request.model`, `gen_ai.response.model`, `gen_ai.input.messages`, `gen_ai.output.messages`, `gen_ai.usage.*`, `operation.cost` (when a price is known) |
| `execute_tool {tool_name}` | Each tool or output function call | `gen_ai.tool.name`, `gen_ai.tool.call.id`, `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result` |
| `model request attempt {model}` | Each failed attempt during [retries](capabilities/retry-on-model-errors.md) or [fallback](capabilities/model-fallback.md) | `pydantic_ai.model_request.attempt` |
| `decide {model}` | Each request a [decision model](#decision-model-spans) sends, under the `chat` span | See [Decision model spans](#decision-model-spans) |
| `embeddings {model}` | Each embeddings request | `gen_ai.request.model`, `gen_ai.usage.*`, `operation.cost` (when a price is known) |
| `image_generation {model}` | Each image generation request | `gen_ai.request.model`, `gen_ai.usage.*`, `operation.cost` (when a price is known) |

Capabilities can add spans and attributes of their own, tagged with `pydantic_ai.capability.id`. See [Tracing what your capability does](capabilities/custom.md#tracing).

`pydantic_ai.all_messages`, `gen_ai.input.messages` and `gen_ai.output.messages` hold a JSON array of OpenTelemetry GenAI messages (`{"role": ..., "parts": [...]}`), not the format of [`all_messages_json()`][pydantic_ai.agent.AgentRunResult.all_messages_json]. In a `tool_call` part, `arguments` keeps [`ToolCallPart.args`][pydantic_ai.messages.ToolCallPart.args] as the provider returned it: a JSON object from some providers, such as Google, and a JSON string from others, such as OpenAI. Code that reads these attributes should handle both. `gen_ai.tool.call.arguments` on `execute_tool` spans is always a JSON string.

### Capabilities and toolsets

The agent run span records the run's [capabilities](capabilities/overview.md) in `pydantic_ai.capabilities` and the [toolsets](toolsets.md) its model requests used in `pydantic_ai.toolsets`, including what a [`DynamicCapability`][pydantic_ai.capabilities.DynamicCapability] or [`DynamicToolset`][pydantic_ai.toolsets.DynamicToolset] resolved to. Both are keyed by class, so a query can find the runs that used a class by key alone:

```json
{
  "pydantic_ai.capabilities.Instrumentation": [{"id": "instrumentation", "defer_loading": false, "active": true}],
  "pydantic_ai.capabilities.ToolSearch": [{"id": "tool_search", "defer_loading": false, "active": true}],
  "pydantic_ai.capabilities.Capability": [
    {"id": "billing", "defer_loading": true, "active": true},
    {"id": "support", "defer_loading": true, "active": false}
  ],
  "pydantic_ai.capabilities.AbstractCapability": [
    {"id": "<billing_guard:3f9a12>", "user_class": "my_app.capabilities.BillingGuard", "defer_loading": false, "active": true}
  ]
}
```

- The key is the Pydantic AI or [Pydantic AI Harness](harness/index.md) class the capability or toolset is or extends, under the path you import it from. A class of your own is listed under the class it extends, with its name in `user_class`.
- `active` says whether the capability was in force on any model request or loaded by the end of the run, so you can tell a [deferred capability](capabilities/on-demand.md) the model loaded from one it never did.
- A capability that holds others lists them in `members`, keyed the same way: a bundle such as Harness's [`Coder`](harness/coder.md) or your own [`CombinedCapability`][pydantic_ai.capabilities.CombinedCapability] subclass, a capability whose [`for_run`][pydantic_ai.capabilities.AbstractCapability.for_run] replaces it with others such as Harness's [`Skills`](harness/skills.md), and a deferred group. A plain `CombinedCapability` isn't listed, only what it holds.
- Left out: the framework's own bookkeeping, such as the toolsets holding the agent's own tools and output tools, and the unnamed private pieces Pydantic AI and Harness build a capability from. Such a piece counts toward the capability you configured, or toward nothing if added on its own. Capabilities the framework adds for you, such as `Instrumentation` and `ToolSearch`, are listed.
- Under [durable execution](durable_execution/overview.md), a `DynamicToolset` is listed as itself, not as what it resolved to.
- Identical toolset records are listed once, so the list's length isn't a toolset count.
- An `id` you chose is always recorded. `user_class`, an id the run assigned, and an id taken from run content, such as a [skill](harness/skills.md)'s name, are recorded only with [`include_content`](#excluding-prompts-and-completions). An id derived from an MCP server's URL is never recorded, since a URL can carry credentials.

Each model request span lists the capability ids active on that step in `pydantic_ai.active_capabilities`.

In `pydantic_ai.all_messages`, each text part also records where its part came from, so code that reads a trace back can rebuild the part as it was stored rather than as the user's own words. These keys are ids, names and flags, so they're recorded without `include_content` too, unless noted:

- A statement of [state](capabilities/custom.md#state) carries `capability_kind`, its kind (such as `pydantic_ai.state`, or a subclass's own kind), `capability_id`, the capability that stated it, `state_statement`: `baseline` for a full value, `delta` for a change, or `withdrawal`, `state_on_change` (`append` or `rewrite`), `state_withdrawn`, and `record_id`, the statement's [`record_id`][pydantic_ai.messages.CapabilityPart.record_id]. `state_key`, its [`key`][pydantic_ai.messages.StatePart.key], is recorded only with `include_content`, since a key can be a file path.
- A [data capability part](capabilities/custom.md#capability-parts) carries `capability_kind`, `capability_id`, and its [source](capabilities/custom.md#capability-parts): `source_kind` (such as `model` or `tool-result`), `source_authority`, and with `include_content` also `source_author`, the `author` of a [`ModelSource`][pydantic_ai.messages.ModelSource] or the `harness` of an [`ImportedSource`][pydantic_ai.messages.ImportedSource], since an author can be the name of a sub-agent the model created.
- A system prompt carries `scope: "request"` when it's [request-scoped](message-history.md#request-scoped-system-prompts), and its [`context_id`][pydantic_ai.messages.SystemPromptPart.context_id] when it has one.
- A [`CompactionPart`][pydantic_ai.messages.CompactionPart] in a request carries `compaction_kind` (`summary` or `truncation`), which also marks it as one, and with `include_content` also `compaction_metadata_keys`, the keys of its `metadata` without their values, since a client that sends history can set them.

A capability id follows the same rules as the ids above: an id you chose is always recorded, an id Pydantic AI assigned (starting with `:`, such as an `@agent.state` function's `:state:<key>`) or one taken from content only with `include_content`, and the id of a statement or data part from a capability the run no longer has is replaced with `[REDACTED]`, since it may have come from an MCP server's URL. Instruction capability parts are recorded as their content alone. A model request span's `gen_ai.input.messages` records what the model was sent, so state and other capability parts are there as rendered for the model, with the note saying who wrote them, and carry no kind or id. See [Reading a capability's trace](capabilities/custom.md#reading-a-capabilitys-trace).

### Configuring data format

Pydantic AI follows the [OpenTelemetry Semantic Conventions for Generative AI systems](https://opentelemetry.io/docs/specs/semconv/gen-ai/), specifically version 1.37.0 of the conventions. The instrumentation format can be configured using the `version` parameter of [`InstrumentationSettings`][pydantic_ai.models.instrumented.InstrumentationSettings].

**The default is `version=5`**.

Versions 2, 3, and 4 are deprecated compatibility formats. Passing one of these versions to [`InstrumentationSettings`][pydantic_ai.models.instrumented.InstrumentationSettings] emits a [`PydanticAIDeprecationWarning`][pydantic_ai.agent.PydanticAIDeprecationWarning]; use version 5 unless you are temporarily preserving an older telemetry pipeline.

Version 6 is opt-in: it changes the role of messages you already receive, so pass it explicitly once your telemetry consumer is ready for the new role.

Agent run spans carry the agent name under both `agent_name` and `gen_ai.agent.name` at every version, so a dashboard keyed on either name keeps working when you change versions.

Instructions are recorded under `gen_ai.system_instructions` as one text part per instruction, in the order the model sees them, when `include_content` is enabled. Join the parts' `content` with `\n\n` for the full instructions. `pydantic_ai.instructions` lists the same instructions, by index, with the identity of each: its `source` (`kind` of `agent`, `toolset`, `capability` or `run`, plus the `id` of a toolset or capability), its `name` and whether it is `dynamic`. An instruction gets a source only when it has an id: the agent's literal instructions, a named instruction function, or an instruction from a toolset or capability with an `id`. An unnamed instruction function, a toolset without an `id`, or instructions given directly to a model's `request` have a `null` source, as in `{"source": null, "name": null, "dynamic": true}` for an `@agent.instructions` function. It holds ids rather than text, so it is recorded whether or not `include_content` is enabled; the id of an MCP server derived from its URL is replaced with `[REDACTED]`, as in `model_request_parameters`. Agent run spans record the same two attributes as the model request spans.

```json
[
  {"source": {"kind": "agent"}, "name": null, "dynamic": false},
  {"source": {"kind": "capability", "id": "planning"}, "name": "plan", "dynamic": true}
]
```

An agent run span records the run's conversation under `pydantic_ai.all_messages`, and `pydantic_ai.new_message_index` marks where the run's own messages start in it: for a run that completes, `all_messages[new_message_index:]` is its [`new_messages()`][pydantic_ai.agent.AgentRunResult.new_messages] in the same format. The index counts `pydantic_ai.all_messages` entries, not [`ModelMessage`][pydantic_ai.messages.ModelMessage]s: a request becomes one entry per role, so a system prompt and a user prompt are two. The attribute is left out when the index would be 0. A run that fails records the last request it sent as `pydantic_ai.all_messages`, or the history it was given if it failed before its first request, and the index marks where the run's own messages start in it. For a run that fails, the index can miss where the run's own messages start when a [history processor](message-history.md#processing-message-history) both changes how many messages come before the run's own and drops or replaces some of the run's messages.

#### Version 2 (deprecated)

Uses the newer OpenTelemetry GenAI spec and stores messages in the following attributes:

- `gen_ai.system_instructions` for instructions passed to the agent, one text part per instruction
- `gen_ai.input.messages` and `gen_ai.output.messages` on model request spans
- `pydantic_ai.all_messages` on agent run spans

Some span and attribute names are not fully spec-compliant for compatibility reasons. Use version 5 for current telemetry.

#### Version 3 (deprecated)

Builds on version 2 with the following improvements:

- **Spec-compliant span names:**
    - `agent run` becomes `invoke_agent {gen_ai.agent.name}` (with the agent name filled in)
    - `running tool` becomes `execute_tool {gen_ai.tool.name}` (with the tool name filled in)
    - `running output function` becomes `execute_tool {gen_ai.tool.name}`, so output tools and output functions share the span name used for other tools
- **Spec-compliant attribute names:**
    - `tool_arguments` becomes `gen_ai.tool.call.arguments`
    - `tool_response` becomes `gen_ai.tool.call.result`

#### Version 4 (deprecated)

Builds on version 3 with improved multimodal content handling to better align with the [GenAI semantic conventions for multimodal inputs](https://opentelemetry.io/docs/specs/semconv/gen-ai/non-normative/examples-llm-calls/#multimodal-inputs-example):

**URL-based media (ImageUrl, AudioUrl, VideoUrl):**

- Old (v2-3): `{"type": "image-url", "url": "..."}`
- New (v4): `{"type": "uri", "modality": "image", "uri": "...", "mime_type": "..."}`

**Inline binary content (BinaryContent, FilePart):**

- Old (v2-3): `{"type": "binary", "media_type": "...", "content": "..."}`
- New (v4): `{"type": "blob", "modality": "image", "mime_type": "...", "content": "..."}`

Note: The `modality` field is only included for image, audio, and video content types as specified in the OTel spec. DocumentUrl and unsupported media types omit the `modality` field.

#### Version 5

Builds on version 4 with improved handling of deferred tool calls:

- [`CallDeferred`][pydantic_ai.exceptions.CallDeferred] and [`ApprovalRequired`][pydantic_ai.exceptions.ApprovalRequired] exceptions no longer record an exception event or set the span status to ERROR — the span is left as UNSET, since deferrals are control flow, not errors.

#### Version 6 (opt-in)

Builds on version 5 by giving tool results the message role the [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/model/gen-ai/gen-ai-input-messages.json) pair with the `tool_call_response` parts they carry:

- Old (v2-5): a tool result is a `tool_call_response` part inside a `{"role": "user"}` message
- New (v6): it moves to a `{"role": "tool"}` message

This applies to tool returns and to retries that answer a tool call. A request whose parts span both roles is emitted as consecutive messages in part order rather than one merged message.

Pydantic AI's own [retry feedback](retries.md#feedback-that-belongs-to-no-tool-call) — a [`RetryFeedbackPart`][pydantic_ai.messages.RetryFeedbackPart], the retry that answers no tool call — moves on the same version, for the same reason:

- Old (v2-5): a text part inside a `{"role": "user"}` message, whatever its `retry.cause`
- New (v6): it takes the voice the part reaches the model in — a `{"role": "system"}` message for a `'no_output'` cause, and the `{"role": "user"}` message it was already on for a `'validation_error'` or `'model_retry'`

That move shows up on `pydantic_ai.all_messages`, which records the stored message history. A model request span's `gen_ai.input.messages` records the history as sent, and by then the part has been translated into the prompt part its `retry.cause` calls for, so that attribute reads the same at every version. A history recorded before this part existed carries these parts too — a stored [`RetryPromptPart`][pydantic_ai.messages.RetryPromptPart] is [translated as it loads](retries.md#feedback-that-belongs-to-no-tool-call) — so only an instance your own code still holds records itself, and a tool-less one stays on `user`.

---

Note that the OpenTelemetry Semantic Conventions are still experimental and are likely to change.

### Setting OpenTelemetry SDK providers

By default, the global `TracerProvider` is used. This is set automatically by `logfire.configure()`. It can also be set by the `set_tracer_provider` function in the OpenTelemetry Python SDK. You can set custom providers with [`InstrumentationSettings`][pydantic_ai.models.instrumented.InstrumentationSettings].

```python {title="instrumentation_settings_providers.py"}
from opentelemetry.sdk.trace import TracerProvider

from pydantic_ai import Agent, InstrumentationSettings
from pydantic_ai.capabilities import Instrumentation

instrumentation_settings = InstrumentationSettings(
    tracer_provider=TracerProvider(),
)

agent = Agent('{{ openai:medium }}', capabilities=[Instrumentation(settings=instrumentation_settings)])
# or to instrument all agents:
Agent.instrument_all(instrumentation_settings)
```

### Excluding binary content

When `include_binary_content=False`, Pydantic AI excludes binary file data, including images, audio, and documents, from telemetry for user prompts, model responses, tool returns, the agent's output, output-function arguments, and run and tool deferral metadata. The media type remains recorded everywhere. When a value is recorded as a file rather than a message part, its vendor metadata and identifier are recorded too; Pydantic AI derives the identifier from the content when you do not set one.

An agent run that a capability runs on the run's behalf, such as a [`TrajectoryJudge`](harness/trajectory-judge.md) evaluation or an [`LLMReminder`](harness/system-reminders.md) generation, records no content at all when binary content is excluded: its prompt can carry the run's transcript as text, where binary data a tool returned inside a structure can't be told apart from the rest. For the same reason it records no content when the run uses an MCP server whose URL-derived identity its traces mask, or the run's messages name an MCP server, since the transcript holds those names as text. Where a [durable engine](durable_execution/overview.md) runs code on a restored run context, such as in a Temporal activity, the internal agent uses the worker agent's own instrumentation, including its `include_binary_content`, and records content only if the run allowed it. The MCP rule doesn't apply there, as that context doesn't have the run's capabilities and messages.

Media in what a tool or output function returns ([`BinaryContent`][pydantic_ai.messages.BinaryContent], media URLs and [`UploadedFile`][pydantic_ai.messages.UploadedFile]s) is recorded as the same `blob`, `uri` or `file` message part as in a user prompt, so a backend that renders media in messages renders it in tool results too. Like a prompt's, such a part keeps only its media type and modality when binary content is excluded. Media inside a tool return part is the exception: it keeps the part's own serialization.

Binary content is found inside dictionaries, lists, [`ToolReturn`][pydantic_ai.messages.ToolReturn]s and tool return parts, like the [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart]s [Code Mode](harness/code-mode.md) records for the tools its code called, but not inside your own types: a [`BinaryContent`][pydantic_ai.messages.BinaryContent] held as a field of a model or dataclass you define is still recorded in full.

```python {title="excluding_binary_content.py"}
from pydantic_ai import Agent, InstrumentationSettings
from pydantic_ai.capabilities import Instrumentation

instrumentation_settings = InstrumentationSettings(include_binary_content=False)

agent = Agent('{{ openai:medium }}', capabilities=[Instrumentation(settings=instrumentation_settings)])
# or to instrument all agents:
Agent.instrument_all(instrumentation_settings)
```

### Excluding prompts and completions

For privacy and security reasons, you may want to monitor your agent's behavior and performance without exposing sensitive user data or proprietary prompts in your observability platform. Pydantic AI allows you to exclude the actual content from telemetry while preserving the structural information needed for debugging and monitoring.

When `include_content=False` is set, Pydantic AI will exclude sensitive content from telemetry, including user prompts and model completions, tool call arguments and responses, the file paths and commands on [workspace spans](#workspace-spans), and any other message content. Exceptions recorded on agent run, model request, model request attempt and tool spans keep only their type, since their message and stack trace can quote that content. A failed model request's span, and the `model request attempt` span of each failed attempt a fallback or retry moved past, also records the provider's request ID as `pydantic_ai.provider.request_id` (from the `x-request-id` or `request-id` response header) with or without content: it's an opaque ID the provider's server assigned, not content, and you need it to cite a failure to the provider after the fact. Model request and agent run spans also record [`pydantic_ai.instructions`](#configuring-data-format) with or without content: it names where each instruction came from, such as an instruction function's name or a toolset or capability `id`, not its text. It also leaves out the class names and run-assigned ids of [capabilities and toolsets of your own](#capabilities-and-toolsets). [Online evaluation](evals/online-evaluation.md#excluding-content) of the run follows it too: evaluation events leave out evaluators' explanations and failure messages, and evaluator spans keep only an exception's type. The setting doesn't apply to [run metadata](agent.md#run-metadata), the [`pydantic_ai.approval.answered_by`](capabilities/handle-deferred-tool-calls.md) attribute that records who approved a resumed tool call (an identity, recorded as given), spans of your own, or request and response bodies captured by [`instrument_httpx(capture_all=True)`](#monitoring-http-requests).

It doesn't cover configuration either. Request settings such as extra headers and bodies, native-tool credentials, and identifiers derived from a URL (which can carry a credential in its user info, path or query) can reach traces, frontend events and durable activity names. Keep credentials out of them, for example by setting them on the HTTP client or provider you construct.

```python {title="excluding_sensitive_content.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.models.instrumented import InstrumentationSettings

instrumentation_settings = InstrumentationSettings(include_content=False)

agent = Agent('{{ openai:medium }}', capabilities=[Instrumentation(settings=instrumentation_settings)])
# or to instrument all agents:
Agent.instrument_all(instrumentation_settings)
```

This setting is particularly useful in production environments where compliance requirements or data sensitivity concerns make it necessary to limit what content is sent to your observability platform.

### Tool call arguments on spans

With [`include_content`](#excluding-prompts-and-completions) enabled, a tool call's `execute_tool` span records the arguments the model sent in `gen_ai.tool.call.arguments` (`tool_arguments` on version 2), in the model's own JSON, on every instrumentation version.

A [capability hook](capabilities/custom.md) can change what the tool receives. When a `before_tool_validate`, `wrap_tool_validate`, `after_tool_validate`, `on_tool_validate_error`, `before_tool_execute` or `wrap_tool_execute` hook changes or removes an argument, a value that differs from the model's, including one edited in place inside a dict, list, tuple, set, pydantic model or dataclass, is shown as `[REDACTED]`, and a key the hook added is left out. A value that validation converts, such as `"5"` for an int, an alias, or an ignored key, is not a change on its own. An in-place edit to any other object is detected only when it changes how the object serializes. A change inside a list is found by position, so when the validated items don't line up with the model's, as for a `set` or a list that validation sorts or converts, the whole list is shown as `[REDACTED]`. When a hook changes a value inside a mapping, including a tool's only parameter when that is a model, the model's keys that validation did not map, such as an aliased or ignored sibling, are marked too, and so is a value beside it that validation converted or moved. The tool's own parameters aren't checked this way, so one case stays open: parameters whose values validation moves between them, such as when one parameter's alias is another's name. A hook that rewrites the tool call part's own arguments changes what the span records as the model's arguments.

- A validation hook's change is on the span from its start.
- An approval's [`ToolApproved.override_args`][pydantic_ai.tools.ToolApproved.override_args] replace the model's arguments, so the span records them as given, in place of the model's.
- With a capability whose `before_tool_execute` or `wrap_tool_execute` can change them, the span carries no arguments while the call runs and gets them when the call ends, also when a later `before_tool_execute` hook raises. A pending span in the Logfire live view therefore shows no arguments. A capability of yours that overrides either hook counts, also one that hands the arguments on unchanged. Hooks that only pass the arguments on in Pydantic AI's own capabilities, such as a durable execution capability's, and in the harness's, such as `ToolBudgets`' or `Permissions`', don't. The harness's `ToolGuardrail` counts, because its `guard` can replace arguments, and so does `Permissions` with `review` set, whose callback can edit them. Pax's session permissions, whose callback only reads them, don't. A hook is looked for on a class the first time it is used in an instrumented call, so one assigned on the class after that isn't seen, nor is one assigned on a capability class that declares its hooks pass-through.
- A call stopped or moved to the background by a `wrap_tool_execute` before those hooks run keeps the model's arguments. So can a call that raises after a wrapping capability, or an earlier `wrap_tool_execute`, handed changed arguments down.
- A tool that calls other tools, such as `run_code`, records its own arguments on its span, including any it passes on to them. A call whose arguments `on_tool_validate_error` supplied shows `[REDACTED]` for the whole attribute.
- The model's call also stays on the chat spans and in `all_messages`, in the run span's `final_result` for a deferred or approval-required call, and on the `invalid tool call` span of a call whose arguments fail validation when no `before_tool_validate` hook changed them.

### Run metadata on model and tool spans

[Run metadata](agent.md#run-metadata) is recorded on the agent run span only, so finding the model requests and tool calls of, say, one tenant means joining on the run. Name the metadata keys to record on the run span and its model request and tool execution spans with `span_metadata_keys`: each is set as a `pydantic_ai.run.metadata.<key>` attribute when one of those spans starts, so it is there even while the run is still going or paused. Only top-level metadata keys are read, a key the run's metadata doesn't have or has as `None` is left out, and values that aren't strings, numbers or booleans are recorded as JSON. Other spans of the run, such as a model request's `model request attempt` spans, don't get them: group those by their parent span.

You choose the keys, so pick ones that are safe to record on these spans: they are recorded regardless of [`include_content`](#excluding-prompts-and-completions). A sub-agent run records its own metadata under its own instrumentation settings.

```python {title="span_metadata_keys.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.models.instrumented import InstrumentationSettings

instrumentation_settings = InstrumentationSettings(span_metadata_keys=['tenant'])

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[Instrumentation(settings=instrumentation_settings)],
    metadata={'tenant': 'tenant-123'},
)
```

### Excluding model request parameters

By default, each model request span carries a `model_request_parameters` attribute that serializes the full [`ModelRequestParameters`][pydantic_ai.models.ModelRequestParameters], including the output configuration and every tool definition. Tools that carry large output schemas (some MCP toolsets, for example) can make this attribute big enough to strain span export and inflate memory use. Set `include_model_request_parameters=False` to omit it entirely:

```python {title="excluding_model_request_parameters.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.models.instrumented import InstrumentationSettings

instrumentation_settings = InstrumentationSettings(include_model_request_parameters=False)

agent = Agent('{{ openai:medium }}', capabilities=[Instrumentation(settings=instrumentation_settings)])
# or to instrument all agents:
Agent.instrument_all(instrumentation_settings)
```

The `gen_ai.tool.definitions` attribute (tool name, description, and parameters) is emitted regardless of this setting, so observability platforms that read the available tools from it are unaffected.

### Excluding message history from model request spans

By default, each model request span's `gen_ai.input.messages` holds the whole message history, so a long conversation repeats it on every span. Set `include_message_history=False` to record only the current request, the messages sent since the previous response. The agent run span's `pydantic_ai.all_messages` still holds the run's stored history, but when history processors or capabilities rewrite earlier messages before sending them, the history as sent is no longer recorded; keep the default when you need to see exactly what the model received:

```python {title="excluding_message_history.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.models.instrumented import InstrumentationSettings

instrumentation_settings = InstrumentationSettings(include_message_history=False)

agent = Agent('{{ openai:medium }}', capabilities=[Instrumentation(settings=instrumentation_settings)])
# or to instrument all agents:
Agent.instrument_all(instrumentation_settings)
```

### Decision model spans

A [decision model][pydantic_ai.models.decision.DecisionModel], such as [TypeSafe's Jev](models/typesafe.md), answers typed questions about the conversation instead of generating text. With more than one route on offer, such as a union `output_type` or tools, one request asks which route the text calls for, and asks the fields of every route it can fill beside it. When those questions would cost more than a second request, the route is picked first and its fields are filled in a second request instead. The model request span shows the agent-level request and response, so each request gets a `decide {model}` span of its own underneath it, recording exactly what was asked and answered.

A `decide` span is only emitted inside an instrumented model request, and only for a request that is actually sent: when there is one route left and nothing to fill in, the model takes it without asking, and there is no span. Under [durable execution](durable_execution/overview.md), it sits inside the engine's step, task or activity span for the model request. With Temporal, that takes the [`LogfirePlugin`](harness/temporal.md#observability-with-logfire) to carry the trace into the activity, and the agent's own instrumentation (`Agent.instrument_all()`, or an `Instrumentation` capability on the agent) to say how to record it.

| Attribute | Value |
|-----------|-------|
| `gen_ai.operation.name` | `decide` |
| `gen_ai.provider.name`, `gen_ai.request.model`, `server.address`, ... | The same model attributes as the model request span |
| `gen_ai.response.model` | The model that answered |
| `gen_ai.response.id` | The provider's ID for the request, when it returns one |
| `pydantic_ai.decision.thresholds` | The thresholds applied: `{"boolean": ...}` for `decision_boolean_threshold`, plus `"route"` for `decision_route_threshold` when it's set |
| `pydantic_ai.decision.usage.input_tokens`, `pydantic_ai.decision.usage.output_tokens` | This request's usage |
| `pydantic_ai.decision.questions` | The questions as sent: `{name: {"type": ..., "instructions": ..., "criteria": ...}}`, where `type` is `noul` (yes/no), `choice` or `score` |
| `pydantic_ai.decision.state` | The state built for the backend: the text being judged, or a JSON object that adds the conversation's `history`. A backend that takes the conversation natively, such as [OpenAI Decisions](models/openai.md#decisions-api), is sent the messages instead, which the model request span records |
| `pydantic_ai.decision.answers` | The answers as received: `{"type": "noul", "noul": ...}` for a yes/no, whose `noul` is the probability of yes, `{"type": "choice", "choice": ..., "confidence": ..., "probabilities": {...}}` for a pick, and `{"type": "score", "score": ..., "confidence": ..., "probabilities": {...}, "legend": {...}}` for a rubric |
| `pydantic_ai.decision.route` | When the request fills a route picked by an earlier request, or the one route left, that route's label |
| `pydantic_ai.decision.confidence` | When the request asks field questions and their answers are used, each question's confidence as Pydantic AI derived it after applying `decision_boolean_threshold`, keyed like the questions and answers. Each option of a `list` or mapping gets its own entry under `field.option`, where `provider_details['confidence']` on the response gives the field the least sure of its options. A `float` field that asks for a probability has no entry, since the probability is the answer |
| `pydantic_ai.decision.route_question` | When the request asks which route to take, the key of that question: `route` |
| `pydantic_ai.decision.route_options` | When the request asks which route to take, the labels of the routes offered, in order, as a JSON array |
| `pydantic_ai.decision.route_questions` | When the request asks routes' fields beside the route question, the keys of each route's questions, by the route's label: `{"Refund": ["Refund.reason", "Refund.full_refund"], ...}` |

Questions and answers share their keys, so an answer can be matched to the question it answers. A field's question is keyed by the field's name, a nested model's fields as `outer.inner`, and each option of a `list` or of a mapping from options to `bool` as `field.option`, since the model is asked about each option separately. A field asked beside the route question is keyed under its route's label, as `Refund.reason`. The question that picks between routes is keyed by `pydantic_ai.decision.route_question`, and its options are the labels in `pydantic_ai.decision.route_options`. A label and a nested field's name can both contain dots, so use `pydantic_ai.decision.route_questions` to tell which route a question belongs to, rather than splitting its key.

Every route attribute names a route by its [label](models/decision.md#routes-which-thing-to-do), the name the route question offered it under: an output type's class name such as `Refund`, `None` for the `None` member of a union, or a tool's or output function's name. These are the names `provider_details['route']` uses on the response, whose `choice` and `offered` match the route question's answer and `pydantic_ai.decision.route_options`.

The route the model picks is the route the step takes, unless the step can't take it. A pick less likely than `decision_route_threshold` raises [`UnsureRoute`][pydantic_ai.models.decision.UnsureRoute], and a picked route whose fields the model can't fill raises [`UnfillableRoute`][pydantic_ai.models.decision.UnfillableRoute], both before any request to fill it. Both are [`DecisionHandOff`][pydantic_ai.models.decision.DecisionHandOff]s. Either is recorded on the `decide` span that asked the route question, as an error with an `exception` event that carries the picked route's label as `pydantic_ai.decision.route`. With a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] behind the decision model, the model behind it takes the step, and the model request span ends without an error, so the `decide` span is where the hand-off shows. Without one, the model request span records the same error.

The fields asked beside the route question are asked before it's known which route will be picked. Only the picked route's answers are used: `pydantic_ai.decision.confidence` covers only its questions, and the other routes' answers were discarded. A route picked in one request and filled in the next gets a second `decide` span beside the first, whose `route` is the first span's pick.

With [`include_content=False`](#excluding-prompts-and-completions), strings are left out and numbers are kept:

- `pydantic_ai.decision.state` is left out.
- `pydantic_ai.decision.questions` keeps only each question's `type`, since the instructions and criteria are your own words.
- `pydantic_ai.decision.answers` keeps only each answer's `type` and its numbers: a yes/no's `noul`, a pick's `confidence`, and a rubric's `score`, `confidence` and `probabilities`, which are keyed by level number. A pick's `choice` and its `probabilities`, keyed by option, and a rubric's `legend` are left out, since options and level descriptions can quote the text being judged. The answer to the route question keeps its `choice` and `probabilities` too, since its options are route labels, but only under the labels the request offered: anything else the backend answered is left out.

Question keys, route labels, and the option names a question key carries for one option of a `list` or mapping are identifiers from your schema, the names of your fields, output types, tools and options, so they're always recorded, in the keys of `pydantic_ai.decision.questions`, `pydantic_ai.decision.answers` and `pydantic_ai.decision.confidence`, and in the route attributes. That includes the options of a [`Choices`][pydantic_ai.output.Choices] set built at run time, which reach the model in the schema just as a `Literal` does.

Usage is recorded under `pydantic_ai.decision.usage.*` rather than `gen_ai.usage.*`, and no metrics are recorded for `decide` spans: the model request span above them already reports the total of its `decide` spans' usage, and a backend that adds up usage across spans would count it twice.

### Workspace spans

An instrumented run records each call a tool or hook makes on its [workspace](workspace.md) as one `workspace {operation}` span: `run`, `read_bytes`, `write_bytes`, `stat`, `list_dir`, `make_dir`, `remove`, `exists`, `realpath`, `move` or `copy`. Text helpers such as `read_text` show as the call they make. The span records the call the tool or hook made, so calls made inside it add no spans: those of a wrapper that overrides an operation (such as `ReadOnlyWorkspace`, or a sandbox that checks the `cwd` and rewrites the command before running it), a `move`'s checks, and the shell commands behind a file call on a backend that only runs commands. A call a wrapper refuses is a span too.

The span goes on the run that made the call, even when several runs share one workspace. Calls outside a run, such as on [`result.workspace`][pydantic_ai.run.AgentRunResult.workspace] or before `wrap_run` starts the run, are not traced. Under [Temporal](harness/temporal.md), a call is traced in the activity that runs it, and a workflow replay doesn't trace it again.

| Attribute | Value |
|-----------|-------|
| `pydantic_ai.workspace.provider`, `pydantic_ai.workspace.id` | The workspace the call reached, as on the agent run span. Recorded with `include_content=False` too |
| `process.command_args` | On `workspace run` given a list: the list, as the tool or hook gave it. Never the command's `env`, nor the command a wrapper such as a sandbox runs in its place, which can carry `env` values as arguments: when the span can't tell the two apart, it records neither. Only with `include_content=True` |
| `process.command_line` | On `workspace run` given a string, as with `shell=True`: the string, as given, under the same rules as `process.command_args`. Only with `include_content=True` |
| `process.exit.code` | On `workspace run`. A non-zero exit leaves the status unset |
| `file.path` | On file calls, the source for `move` and `copy`: the full path the backend was asked for. Unset when the call never reached the backend, or sent it more than one path. Only with `include_content=True` |
| `file.size` | On `read_bytes` and `write_bytes` |

An exception sets `error.type` and an error status, and with content on its message, as the backend wrote it. A `FileNotFoundError` sets only `error.type`: a missing file is usually the answer to a check, not a failure.

The [harness](harness/index.md) sandboxes also record the slow step before a workspace's first call: `workspace create` when the backend creates its sandbox, container or VM because the run gave it no `ref`, and `workspace attach` when it reconnects to, or starts, the one a `ref` names. The span sits under the `workspace {operation}` span of the call that needed the sandbox, and covers all of the backend's startup: building its client, the provider calls that create or reconnect, and making `working_dir`. Its duration is what startup cost, and the rest of the call's span is the operation itself:

```text
execute_tool read_file                  5.1s
└── workspace read_bytes                5.0s
    └── workspace create                1.0s
```

The span carries `pydantic_ai.workspace.provider` and `pydantic_ai.workspace.id`, and if startup fails, it records the error. To see how long calls take without startup, leave out the calls that have a startup span under them:

```sql
WITH startup AS (
  SELECT trace_id, parent_span_id, sum(duration) AS seconds
  FROM records
  WHERE kind = 'span' AND span_name IN ('workspace create', 'workspace attach')
  GROUP BY trace_id, parent_span_id
)
SELECT call.span_name, approx_percentile_cont(call.duration, 0.95) AS p95_seconds
FROM records AS call
LEFT JOIN startup ON startup.trace_id = call.trace_id AND startup.parent_span_id = call.span_id
WHERE call.kind = 'span'
  AND call.span_name LIKE 'workspace %'
  AND call.span_name NOT IN ('workspace create', 'workspace attach')
  AND startup.seconds IS NULL
GROUP BY call.span_name
```

To keep those calls instead and only take startup out of them, drop `AND startup.seconds IS NULL` and use `call.duration - coalesce(startup.seconds, 0)`. A call that started while another call was already starting the sandbox waits for it without a startup span of its own, so its duration still includes that wait.

Some startup work isn't in the span. The Kubernetes and Bedrock AgentCore sandboxes make `working_dir` in the first command they run, so that time is in the call's span. Waking a cold Sprite on its first command, E2B's keep-alive, Modal opening its connection for commands, and the desktop setup of a Docker container with `desktop=True` are too. When something other than a workspace call needs the sandbox first, the startup span sits under whatever span is current then. The [`Shell`](harness/shell.md) and [`FileSystem`](harness/filesystem.md) capabilities name the working directory in their instructions, so the sandbox usually starts under the agent run span, before the first model request, and the calls after it carry no startup at all. A tool calling the backend's own `get_sandbox()` starts it under that tool's span. Under [durable execution](workspace.md#durable-execution), the sandbox is created in the run's `ensure` unit before any tool runs, so `workspace create` sits there, with no call span above it; under [Temporal](harness/temporal.md), an activity that has to reconnect to the sandbox records its own `workspace attach` under its first call. Destroying a sandbox isn't traced: `destroy(ref)` is called by application code, usually after the run has ended.

### Adding Custom Metadata

Use the agent's `metadata` parameter to attach additional data to the agent's span.
When instrumentation is enabled, the computed metadata is recorded on the agent span under the `metadata` attribute.
See the [usage and metadata example in the agents guide](agent.md#run-metadata) for details and usage.

### The first-run banner

Until instrumentation is configured, the first agent run in a process prints a short banner to `stderr` describing the run and pointing here. It's shown only where someone is there to read it: when `stderr` is a terminal, or when a coding agent is running the process and reads back what it writes. It's never shown when instrumentation is configured, under `pytest`, or when `CI` is set to any value. It's also not shown for a run that an installed package (code in `site-packages`) starts by calling the agent itself, so a library or platform built on Pydantic AI doesn't show it to its own users. The next run your own code starts still gets it, as does a run that a [UI adapter](ui/overview.md) streams to your web app. The banner also announces, and from the next banner on performs, a daily [version check](network-requests.md#the-version-check) for newer releases. To turn the banner off entirely, set `PYDANTIC_AI_NO_BANNER` to any value in the environment, or set `pydantic_ai.BANNER_ENABLED = False` before the first agent run.

Coding agents are recognized by the environment variables they set for the purpose. That list is best-effort and will always be behind, so a harness it doesn't recognize — including one built on Pydantic AI — can set `AI_AGENT` (or `AGENT`) to be treated the same way, naming itself in the value.

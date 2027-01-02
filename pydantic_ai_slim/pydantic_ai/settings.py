from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeAlias

from typing_extensions import TypedDict

from ._http import httpx_module

if TYPE_CHECKING:
    # TODO(v3): type `timeout` as `float | httpx2.Timeout`. Without legacy `httpx`, type checkers resolve this
    # import to `Any`, so `ModelSettings['timeout']` accepts any value (#16378). Before v3, a fix would break code
    # that passes or reads an `httpx.Timeout`, or make `httpx` a required dependency again.
    from httpx import Timeout
else:
    # Without `httpx` installed no `Timeout` instance can reach `ModelSettings`, so the union member
    # collapses onto the numeric one it already allows.
    Timeout = httpx_module.Timeout if httpx_module is not None else float

ThinkingEffort: TypeAlias = Literal['minimal', 'low', 'medium', 'high', 'xhigh', 'max']
"""The string effort levels for thinking/reasoning configuration."""

ThinkingLevel: TypeAlias = bool | ThinkingEffort
"""Type alias for thinking/reasoning configuration values.

- `True`: Enable thinking with the provider's default effort.
- `False`: Disable thinking, or think as little as the model allows if it can't turn thinking off.
- `'minimal'`/`'low'`/`'medium'`/`'high'`/`'xhigh'`/`'max'`: Enable thinking at a specific effort level.

Not all providers support all levels. When a level is not natively supported,
it maps to the closest available value (e.g. `'xhigh'` and `'max'` -> `'high'` on providers
that don't support them, `'minimal'` -> `'low'` on providers without a minimal level).
"""

CacheRetention: TypeAlias = Literal['5m', '30m', '1h', '12h']
"""The retention tiers for prompt-cache configuration.

Not all providers support all tiers. A requested retention snaps down to the
nearest tier the provider supports (e.g. `'1h'` -> `'5m'` on a provider whose
longest tier is 5 minutes); a retention below every supported tier snaps up to
the shortest one. On a provider with no retention tier to request, caching uses
the provider's default retention.
"""


class CacheConfig(TypedDict, total=False):
    """Detailed prompt-cache configuration, for the [`cache`][pydantic_ai.settings.ModelSettings.cache] setting.

    `{}` is the same as `cache=True`, and `{'retention': '1h'}` the same as `cache='1h'`.
    """

    retention: CacheRetention
    """The retention to cache with, snapped to the nearest tier the provider supports.

    When omitted, the provider's default retention is used.
    """

    messages: bool
    """Whether to also cache the growing conversation, not only the stable prompt prefix. Default: `True`.

    With `False`, only the tool definitions and static instructions are cached: useful for many short,
    one-off conversations that share long instructions or tools, where writing each conversation to the
    cache would cost more than it saves because it's never read back. On OpenAI requests that can't carry an
    instruction breakpoint, such as those continuing server-side state, the conversation is cached as well,
    as caching only the prefix would cache nothing.
    """


CacheSetting: TypeAlias = bool | CacheRetention | CacheConfig
"""Type alias for prompt-cache configuration values.

See [`ModelSettings.cache`][pydantic_ai.settings.ModelSettings.cache] for the value semantics.
"""

ToolChoiceScalar = Literal['none', 'required', 'auto']


@dataclass
class ToolOrOutput:
    """Restricts function tools while keeping output tools and direct text/image output available.

    Use this when you want to control which function tools the model can use
    in an agent run while still allowing all output tools and direct text/image output.
    A plain list instead forces a call to one of the named function and/or output tools.

    See the [Tool Choice guide](../tools-advanced.md#tool-choice) for examples.
    """

    function_tools: list[str]
    """The names of function tools available to the model."""


ToolChoice = ToolChoiceScalar | list[str] | ToolOrOutput | None
"""Type alias for all valid tool_choice values."""

FramingAnnouncement: TypeAlias = Literal['always', 'when_needed', 'never']
"""When to tell a model what the `<system>` tag means; see [`ModelSettings.framing_announcement`][pydantic_ai.settings.ModelSettings.framing_announcement]."""

ServiceTier: TypeAlias = Literal['auto', 'default', 'flex', 'priority']
"""Cross-provider value set for [`ModelSettings.service_tier`][pydantic_ai.settings.ModelSettings.service_tier].

Values:

- `'auto'`: Let the provider decide — typically means "use a higher tier (scale credits, priority capacity)
  when available, otherwise standard." On providers without a server-side auto concept the field is
  omitted so the provider's natural default applies.
- `'default'`: Explicitly request the provider's standard tier — opts out of any server-side
  auto-promotion to premium tiers.
- `'flex'`: Lower-cost, latency-tolerant tier where the provider offers one. Silently ignored on
  providers that don't (e.g. Anthropic) — though a few reject the field outright rather than ignore it,
  as noted on the [`service_tier`][pydantic_ai.settings.ModelSettings.service_tier] entries.
- `'priority'`: Higher-priority / lower-latency tier where the provider offers one. Silently ignored
  on providers that don't.

Per-provider mapping:

| value | OpenAI | Anthropic | Bedrock | Google (Gemini API) | Google Cloud (GenerateContent) | Groq | xAI |
|---|---|---|---|---|---|---|---|
| `'auto'` | `'auto'` | `'auto'` | _(omitted)_ | _(omitted)_ | _no headers (PT then on-demand)_ | `'auto'` | _(omitted)_ |
| `'default'` | `'default'` | `'standard_only'` | `{'type': 'default'}` | `'standard'` | _no headers (PT then on-demand)_ | `'on_demand'` | `'default'` |
| `'flex'` | `'flex'` | _(omitted)_ | `{'type': 'flex'}` | `'flex'` | header `Shared-Request-Type: flex` (PT then Flex PayGo) | `'flex'` | _(omitted)_ |
| `'priority'` | `'priority'` | _(omitted)_ | `{'type': 'priority'}` | `'priority'` | header `Shared-Request-Type: priority` (PT then Priority PayGo) | _(omitted)_ | `'priority'` |

Google Interactions uses the Gemini API column on the Gemini API. On Google Cloud it ignores the unified field, so
Provisioned Throughput is never skipped silently; set `google_interactions_service_tier` to choose a tier there.
On Google Cloud's GenerateContent API the unified field maps only to safe PT-with-spillover variants so customers with
Provisioned Throughput keep using their reserved capacity first; to bypass PT entirely use
[`google_cloud_service_tier`][pydantic_ai.models.google.GoogleModelSettings.google_cloud_service_tier]
with `'flex_only'` or `'priority_only'`. Likewise, provider-specific values not in the unified set
(OpenAI's `'scale'`, `'fast'` and `'ultrafast'`, Bedrock's `'reserved'`, Anthropic's `'standard_only'`, Google Cloud's PT
routing tiers, and Groq's `'performance'`) are reachable only through the per-provider field.

Per-provider settings (`openai_service_tier`, `anthropic_service_tier`, `bedrock_service_tier`,
`google_interactions_service_tier`, `google_cloud_service_tier`, `groq_service_tier`) always take precedence over
this unified field when set.
"""


class ModelSettings(TypedDict, total=False):
    """Settings to configure an LLM.

    Includes only settings which apply to multiple models / model providers,
    though not all of these settings are supported by all models.

    Each field's `Supported by:` list names the model classes that put the setting on the wire. A bare
    name covers every interface that model serves, so `OpenAI` means both
    [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel] and
    [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel]; a name qualified with an
    interface, like `OpenAI Chat Completions`, covers only that one, because the Responses API does
    not accept the setting at all.

    These lists are parsed and checked against the wire by
    `tests/models/test_model_settings_support.py`, so keep the `* Name` bullet shape and put any nuance in
    parentheses after the name.

    A model ignores a setting it doesn't support, so the same settings work across models. For the settings
    whose absence changes what the request guarantees (`timeout`, `max_retries`, `stop_sequences`,
    `parallel_tool_calls=False`, `extra_headers` and `extra_body`), it emits an
    [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning]; the others, like `temperature`,
    are ignored silently. A model class declares what it ignores in
    [`Model.unsupported_settings`][pydantic_ai.models.Model.unsupported_settings].

    Being listed means Pydantic AI sends the setting, not that the service honors it: the
    OpenAI-compatible model classes forward whatever the OpenAI schema accepts, and an individual
    provider behind one of them may ignore a field its own API doesn't define, or reject it. Where we
    know of such a case it is noted on the entry, but the provider's own API reference is the
    authority.

    All types must be serializable using Pydantic.
    """

    max_tokens: int
    """The maximum number of tokens to generate before stopping.

    Supported by:

    * OpenAI
    * Anthropic
    * Google
    * Groq
    * Cohere
    * Mistral
    * Bedrock
    * MCP Sampling
    * xAI
    * HuggingFace
    * Cerebras
    * Crusoe
    * DeepSeek
    * GitHub Copilot
    * Ollama
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle
    * Claude Agent
    * Cloudflare
    """

    temperature: float
    """Amount of randomness injected into the response.

    Use `temperature` closer to `0.0` for analytical / multiple choice, and closer to a model's
    maximum `temperature` for creative and generative tasks.

    Note that even with `temperature` of `0.0`, the results will not be fully deterministic.

    Supported by:

    * OpenAI
    * Anthropic (not sent with thinking, unless it is `1`)
    * Google (not sent for Gemini 3.5 Flash and 3.5 Flash-Lite on the Gemini API, or for Gemini 3.6 Flash,
      3.7 Flash, 3.8 Flash or Gemini 4 models, which Google documents as ignoring it)
    * Groq
    * Cohere
    * Mistral
    * Bedrock (not sent with thinking on Claude, unless it is `1`)
    * MCP Sampling
    * xAI
    * HuggingFace
    * Cerebras
    * Crusoe
    * DeepSeek
    * GitHub Copilot (not sent for the Anthropic models that reject sampling settings, e.g.
      `claude-opus-4.8`)
    * Ollama
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle
    * Cloudflare
    * System One
    """

    top_p: float
    """An alternative to sampling with temperature, called nucleus sampling, where the model considers the results of the tokens with top_p probability mass.

    So 0.1 means only the tokens comprising the top 10% probability mass are considered.

    You should either alter `temperature` or `top_p`, but not both.

    Supported by:

    * OpenAI
    * Anthropic (not sent below `0.95` with thinking, nor together with a temperature on Claude Haiku 4.5,
      Sonnet 4.5 and 4.6, and Opus 4.5 and 4.6)
    * Google (not sent for Gemini 3.5 Flash and 3.5 Flash-Lite on the Gemini API, or for Gemini 3.6 Flash,
      3.7 Flash, 3.8 Flash or Gemini 4 models, which Google documents as ignoring it)
    * Groq
    * Cohere
    * Mistral
    * Bedrock (not sent on Claude below `0.95` with thinking, nor together with a temperature on Claude
      Haiku 4.5, Sonnet 4.5 and 4.6, and Opus 4.5 and 4.6)
    * xAI
    * HuggingFace
    * Cerebras
    * Crusoe
    * DeepSeek
    * GitHub Copilot (not sent for the Anthropic models that reject sampling settings, e.g.
      `claude-opus-4.8`)
    * Ollama
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle
    * Cloudflare
    """

    top_k: int
    """Only sample from the top K options for each subsequent token.

    Used to remove "long tail" low probability responses.

    Supported by:

    * Anthropic (not sent with thinking)
    * Google GenerateContent
      (not sent for Gemini 3.5 Flash and 3.5 Flash-Lite on the Gemini API, or for Gemini 3.6 Flash,
      3.7 Flash, 3.8 Flash or Gemini 4 models, which Google documents as ignoring it)
    * Cohere
    * Bedrock (Anthropic and Amazon Nova models only, and not with thinking on Claude)
    """

    timeout: int | float | Timeout
    """Override the client-level default timeout for a request, in seconds.

    Numeric seconds work everywhere. A legacy `httpx.Timeout` is also accepted and is converted to an
    `httpx2.Timeout` on the paths whose SDK expects one. `httpx2.Timeout` is deliberately not part of
    this contract, because some SDKs behind these settings still reject it.

    An `httpx.Timeout` can't be serialized, so pass a number of seconds with Temporal, Hatchet, Azure Durable Task
    or Render Workflows. With AWS Lambda, Absurd or pgtask, pass a number of seconds when the agent has a
    `@durable_operation` model request hook. Otherwise, the model request or the hook raises an error.

    On an HTTP client Pydantic AI created (including one from
    [`create_async_httpx2_client()`][pydantic_ai.models.create_async_httpx2_client]), a number of
    seconds (or an `httpx.Timeout` whose phases are all equal) can shorten but never lengthen the
    client's own connect timeout (5 seconds by default) and pool timeout, so a long request timeout
    doesn't also allow a long wait to connect. An `httpx.Timeout` whose phases differ, and any timeout
    on another client you pass in yourself, is used as given.

    Supported by:

    * OpenAI
    * OpenAI ChatGPT
    * OpenAI Codex
    * Anthropic
    * Google (GenerateContent accepts numeric seconds only; Interactions also accepts `httpx.Timeout`)
    * Groq
    * Mistral (numeric seconds only, not `httpx.Timeout`)
    * Cerebras
    * Crusoe
    * DeepSeek
    * GitHub Copilot
    * Ollama
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle
    * Cloudflare
    * TypeSafe
    * System One
    * Cloudflare Decisions
    * OpenAI Decisions
    * OpenRouter Decisions
    * Google Decisions
    """

    request_timeout: float
    """A deadline for one request to one model, in seconds, enforced by Pydantic AI for every model.

    [`timeout`][pydantic_ai.settings.ModelSettings.timeout] is applied by the provider client to each attempt:
    an SDK retry re-arms it, and on a streamed response it only limits the wait for each chunk. This one clock
    instead covers every attempt the provider SDK and HTTP transport make, any continuation of a paused
    response, and reading a streamed response through its last chunk, including the time your code takes to
    consume it. In Temporal's terms, `timeout` is the start-to-close timeout of one attempt and
    `request_timeout` the schedule-to-close timeout of the whole request.

    When it runs out, the request is cancelled and
    [`ModelRequestTimeout`][pydantic_ai.exceptions.ModelRequestTimeout] is raised. A
    [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] gives each model it tries a fresh deadline,
    and by default falls back to the next model when one runs out.

    It is not sent to the provider. See [Timeouts](../timeouts.md#model-request-deadlines).
    """

    first_event_timeout: float
    """A deadline for a streamed request to produce its first output, in seconds, enforced by Pydantic AI for every model.

    It runs from when the request is made until the stream's first event: a part starting or a delta of one, thinking
    included. A provider event that carries no output, like OpenAI's `response.created`, doesn't count. Like
    [`request_timeout`][pydantic_ai.settings.ModelSettings.request_timeout], it covers every attempt the provider SDK
    and HTTP transport make, and the continuations of a response the provider paused or runs in the background,
    until one of them produces output. Once the first event has arrived it no longer applies, so a long response,
    or a long pause in the middle of one, isn't cut off.

    When it runs out, the request is cancelled and
    [`ModelRequestTimeout`][pydantic_ai.exceptions.ModelRequestTimeout] is raised, with `setting` set to
    `'first_event_timeout'`. Nothing has been streamed yet, so a
    [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] or the
    [`ModelFallback`][pydantic_ai.capabilities.ModelFallback] capability falls back to the next model by default,
    and gives it a fresh deadline. With `request_timeout` also set, whichever deadline passes first applies.

    It only applies to streamed requests: on a non-streamed one, `request_timeout` covers the same wait. It is not
    sent to the provider. See [Timeouts](../timeouts.md#waiting-for-the-first-event).
    """

    framing_announcement: FramingAnnouncement
    """When to tell the model what the application's `<system>` blocks and lookalike notes mean.

    A model whose API has no system role inside the conversation gets each mid-conversation system prompt as a
    `<system>` block in a user turn, and follows it far more reliably once its system prompt has said what the tag
    means. Text from a user, a tool or a file that looks like one of the application's frames goes out as written,
    with a short note from the application next to it, and the announcement also says what those notes mean. On such
    a model Pydantic AI adds the announcement, a fixed text of about 120 words (about 185 where the blocks are
    `<system verified>`), to a request that has a system prompt or instructions:

    - `'when_needed'` (the default on most models): at the start of the system prompt, ahead of the leading system
      prompts and the instructions, so the application's own text comes last, from the first request whose history
      has a mid-conversation system prompt, a lookalike note or another frame on the user channel, such as retry
      feedback or a compaction summary, and on every request after it. A
      mid-conversation system prompt includes an instruction change appended by a dynamic instruction with
      `on_change='append'`, but not one that rewrites the instructions (the default `'rewrite'`). A conversation
      with none of these keeps its system prompt as written; one that has them changes its cached prompt prefix
      once, at that request, and keeps it stable from then on, as long as the stored history keeps what needed it.
      A UI adapter's frontend doesn't send a mid-conversation system prompt back (AG-UI, Vercel AI), so there the
      announcement drops out of the next turn and the prefix changes every turn: use `'always'`.
    - `'always'`: at the start of the system prompt, on every request from the first, so the prefix never changes, at
      the cost of the announcement in conversations that never need it. The default on Claude Sonnet 4.6 and
      gpt-oss, which follow the system prompt less reliably without it (see
      [`default_framing_announcement`][pydantic_ai.profiles.ModelProfile.default_framing_announcement]).
    - `'never'`: not at all, for an application that explains the tag in its own system prompt or doesn't want the
      text added. Models then follow a `<system>`-tagged change less reliably. The lookalike notes are still added.

    A model with a native mid-conversation system role gets a shorter announcement as a system message in the
    first request with a frame or a note, with `'when_needed'` and `'always'` alike, and none with `'never'`.

    When [another provider's native tool calls](../message-history.md#sending-history-to-another-provider)
    are sent as function tool calls, both `'when_needed'` and `'always'` announce them before
    the first such response. Models with a native mid-conversation system role get a system message. Other
    models get a `<system>` block in a user message. `'never'` omits this announcement too.

    Pydantic AI applies this setting for every model without sending it to the provider. See
    [When the announcement is sent](../message-history.md#when-the-announcement-is-sent).
    """

    max_retries: int
    """Override how many times the provider SDK's client retries a failed request, for one request.

    `0` makes a single attempt. The SDK still decides which failures to retry and how long to wait
    between attempts; this setting changes only how many retries it makes, so a request is sent at most
    `1 + max_retries` times. Without it, the client's own configuration applies: `2` retries for the
    OpenAI, Anthropic, Groq and Cohere clients Pydantic AI builds, and none for Google's.

    Set it to `0` when something else owns retrying, such as a retrying HTTP transport, a durable
    execution engine's retry policy, or a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel]
    that should move to its next model as soon as one fails. See
    [Provider SDK retries](../retries.md#provider-sdk-retries).

    Supported by:

    * OpenAI (Responses WebSockets retry only explicit 408, 409, 429 or 5xx rejection frames received before the
      first response event; disconnects and errors after response events start propagate to the caller)
    * OpenAI ChatGPT
    * OpenAI Codex
    * Anthropic
    * Claude Agent (Claude Code itself is set not to retry)
    * Google GenerateContent (keeps the delays and status codes of the provider's `retry_options`)
    * Groq
    * Mistral (`0` only, which turns off a `retry_config` set on the client; other values are ignored without a
      warning)
    * Cohere
    * Cerebras
    * Crusoe
    * DeepSeek
    * GitHub Copilot
    * Ollama
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle
    * Cloudflare
    * TypeSafe (the request's other `RetryPolicy` options are the SDK defaults)
    * OpenAI Decisions
    * OpenRouter Decisions
    * Google Decisions
    """

    parallel_tool_calls: bool
    """Whether to allow parallel tool calls.

    Supported by:

    * OpenAI (some models, not o1)
    * OpenAI ChatGPT
    * OpenAI Codex
    * Anthropic
    * Groq
    * Mistral
    * xAI
    * Cerebras
    * Crusoe
    * DeepSeek
    * GitHub Copilot
    * Ollama
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle
    * Cloudflare
    """

    tool_choice: ToolChoice
    """Control which tools the model can use.

    See the [Tool Choice guide](../tools-advanced.md#tool-choice) for detailed documentation
    and examples.

    * `None` (default): Defaults to `'auto'` behavior
    * `'auto'`: All tools available, model decides whether to use them
    * `'none'`: Disables function tools; model responds with text only (output tools remain for structured output)
    * `'required'`: Forces tool use; excludes output tools so the agent cannot produce a final response when set statically
    * `list[str]`: Force a call to one of the specified function and/or output tools; name an output tool to let an agent run finish
    * [`ToolOrOutput`][pydantic_ai.settings.ToolOrOutput]: Specified function tools plus output tools/text/image

    Note: setting `'required'` *statically* (via the `model_settings` argument of
    [`Agent.run`][pydantic_ai.agent.AbstractAgent.run] or the agent's own `model_settings`) raises a
    `UserError`, because it excludes output tools and forces a function tool call on every step.
    A static `list[str]` is accepted only when it names at least one output tool for the run;
    otherwise it also prevents the agent from producing a final response. To vary `tool_choice`
    per step (e.g. force a tool on the first step only), return a callable from a capability's
    [`get_model_settings`][pydantic_ai.capabilities.AbstractCapability.get_model_settings] —
    those values are trusted to adapt across steps. For single API calls without an agent
    loop, use [`pydantic_ai.direct.model_request`][pydantic_ai.direct.model_request].

    Supported by:

    * OpenAI
    * Anthropic (`'required'` and specific tools not supported with thinking enabled)
    * Claude Agent (`'none'` and `'auto'` only; a value that forces a tool call raises a `UserError`)
    * Google
    * Groq
    * Cohere (a named subset is honored by filtering the tool list, not sent as a parameter)
    * Mistral (a single forced tool is sent as a parameter; a larger named subset is honored by filtering the tool list)
    * Bedrock
    * xAI
    * HuggingFace
    * Cerebras
    * Crusoe
    * GitHub Copilot
    * Ollama (sent, but Ollama documents `tool_choice` as unsupported)
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle
    * Cloudflare (sent, but endpoint acceptance is unverified)
    """

    seed: int
    """The random seed to use for the model, theoretically allowing for deterministic results.

    Supported by:

    * OpenAI Chat Completions
    * Google
    * Groq
    * Cohere
    * Mistral
    * xAI
    * HuggingFace
    * Cerebras
    * Crusoe
    * DeepSeek Chat Completions
    * GitHub Copilot
    * Ollama
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle Chat Completions
    * Cloudflare
    """

    presence_penalty: float
    """Penalize new tokens based on whether they have appeared in the text so far.

    Supported by:

    * OpenAI Chat Completions
    * Google GenerateContent (Google Cloud only, and not for Gemini 3.5 Flash-Lite, 3.6 Flash and newer, or Gemini 3
      image models)
    * Groq
    * Cohere
    * Mistral
    * HuggingFace
    * Cerebras
    * Crusoe
    * DeepSeek Chat Completions
    * GitHub Copilot
    * Ollama
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle Chat Completions
    * Cloudflare
    """

    frequency_penalty: float
    """Penalize new tokens based on their existing frequency in the text so far.

    Supported by:

    * OpenAI Chat Completions
    * Google GenerateContent (Google Cloud only, and not for Gemini 3.5 Flash-Lite, 3.6 Flash and newer, or Gemini 3
      image models)
    * Groq
    * Cohere
    * Mistral
    * HuggingFace
    * Cerebras
    * Crusoe
    * DeepSeek Chat Completions
    * GitHub Copilot
    * Ollama
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle Chat Completions
    * Cloudflare
    """

    logit_bias: dict[str, int]
    """Modify the likelihood of specified tokens appearing in the completion.

    Supported by:

    * OpenAI Chat Completions
    * Groq
    * HuggingFace
    * Crusoe
    * DeepSeek Chat Completions
    * GitHub Copilot
    * Ollama (sent, but Ollama documents `logit_bias` as unsupported)
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle Chat Completions
    * Cloudflare
    """

    stop_sequences: list[str]
    """Sequences that will cause the model to stop generating.

    Supported by:

    * OpenAI Chat Completions
    * Anthropic
    * Google
    * Groq
    * Cohere
    * Mistral
    * Bedrock (not OpenAI, xAI, Qwen, Google, Z.AI, Moonshot AI, MiniMax or NVIDIA models, DeepSeek V3.2, Writer
      Palmyra Vision, or Mistral's Devstral, Magistral, Ministral 3, Mistral Large 3 and Voxtral, which Converse
      rejects it for)
    * MCP Sampling
    * xAI (Grok 4.20 non-reasoning models only)
    * HuggingFace
    * Cerebras
    * Crusoe
    * DeepSeek Chat Completions
    * GitHub Copilot
    * Ollama
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle Chat Completions
    * Cloudflare
    """

    extra_headers: dict[str, str]
    """Extra headers to send to the model.

    Supported by:

    * OpenAI
    * OpenAI ChatGPT
    * OpenAI Codex
    * Anthropic
    * Google
    * Groq
    * Mistral
    * Bedrock
    * Cerebras
    * Crusoe
    * DeepSeek
    * GitHub Copilot
    * Ollama
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle
    * Cloudflare
    * TypeSafe
    * System One
    * Cloudflare Decisions
    * OpenAI Decisions
    * OpenRouter Decisions
    * Google Decisions
    """

    thinking: ThinkingLevel
    """Enable or configure thinking/reasoning for the model.

    - `True`: Enable thinking with the provider's default effort level.
    - `False`: Disable thinking. On a model that can't turn thinking off, use the lowest effort it accepts;
      a model that offers no thinking setting at all keeps its default.
    - `'minimal'`/`'low'`/`'medium'`/`'high'`/`'xhigh'`/`'max'`: Enable thinking at a specific effort level.

    When omitted, the model uses its default behavior (which may include thinking
    for reasoning models).

    Whether the thinking comes back readable is set separately, by
    [`thinking_summary`][pydantic_ai.settings.ModelSettings.thinking_summary].

    Provider-specific thinking settings (e.g., `anthropic_thinking`,
    `openai_reasoning_effort`) take precedence over this unified field. When one comes from a broader
    scope than this field, such as the model's `settings` while this is set for a run, a `UserWarning`
    names both.

    Listed below are the model classes that translate this field onto the request. Where some of a
    class's models take no thinking parameter at all, the per-model behavior is on the
    [Thinking page](../capabilities/thinking.md) (Mistral's dated `magistral` ids).

    Supported by:

    * OpenAI
    * Anthropic
    * Claude Agent
    * Google
    * Groq
    * Mistral
    * Cohere (as `thinking`, with effort levels as a `token_budget`)
    * Bedrock
    * xAI
    * Cerebras (only `False` is forwarded, as `reasoning_effort='none'`, or `'low'` on `gpt-oss`, which
      can't turn reasoning off; the enable levels are not sent because Cerebras models reason by default)
    * Crusoe
    * GitHub Copilot (as `reasoning_effort`; which ids accept it, and which levels, is per-model and
      enforced by Copilot, so an unsupported value comes back as a `400 invalid_reasoning_effort`)
    * Ollama
    * OpenRouter (as `extra_body['reasoning']`)
    * Snowflake (as `extra_body['reasoning']` on Claude models, otherwise as `reasoning_effort`)
    * Z.AI (as `extra_body['thinking']`)
    * Bedrock Mantle (the Responses interface only; the Chat Completions interface serves only the
      `gpt-oss-safeguard` models, which take no thinking parameter)
    """

    thinking_summary: bool
    """Whether the model should return readable thinking: a summary of its reasoning, or the raw reasoning on open models.

    - `True`: Ask for readable thinking wherever the API has a switch for it, including on models that think
      without a [`thinking`][pydantic_ai.settings.ModelSettings.thinking] setting.
    - `False`: Ask the API not to return thinking content where it can. The model still thinks (and is billed
      for it) as configured by `thinking`; only what comes back changes.

    When omitted and `thinking` enables thinking, summaries are requested where that is safe to do by default:
    Anthropic and Claude on Bedrock (several Claude models otherwise return empty thinking), Google, and Groq.
    OpenAI's Responses API is left alone, since reasoning summaries may require
    [organization verification](https://platform.openai.com/docs/guides/reasoning#reasoning-summaries); set
    `True` to request them there.

    Provider-specific settings (e.g. `anthropic_thinking_display`, `openai_reasoning_summary`,
    `google_thinking_config`, `groq_reasoning_format`) take precedence over this unified field. When one comes from
    a broader scope than this field, such as the model's `settings` while this is set for a run, a `UserWarning`
    names both. Thinking that an API returns anyway is never stripped client-side.

    Silently ignored by model classes not listed below, and by the listed classes' models that have no such switch.

    Supported by:

    * Anthropic (as `thinking.display`)
    * Bedrock (Claude models as `thinking.display`; GPT-5.6 and GPT-6 only take `True`, as
      `reasoning.summary='auto'`; `gpt-oss` models only take `False`, as `include_reasoning`)
    * Google GenerateContent (as `thinking_config.include_thoughts`)
    * Google Interactions (as `generation_config.thinking_summaries`, sent only when thinking is set;
      `google_interactions_thinking_summaries` takes precedence)
    * Groq (as `reasoning_format`)
    * OpenAI (the Responses API only takes `True`, as `reasoning.summary='auto'` when the request reasons;
      Chat Completions only takes `False`, and only from the vLLM provider, as `include_reasoning`)
    * Bedrock Mantle (the Responses interface only)
    * Cerebras (only `False` is sent, and only for `gpt-oss`, as `reasoning_format='hidden'`)
    * OpenRouter (only `False` is sent, as `reasoning.exclude`; Anthropic routes still return the
      thinking in `reasoning_details`)
    """

    citations: bool
    """Whether to ask for citations from providers that only cite when asked.

    Citations go on [`TextPart.citations`][pydantic_ai.messages.TextPart.citations].

    Supported by:

    * Anthropic (documents, including those returned by tools, Web Fetch, and Web Search on models with the
      `20260209` or `20260318` web tools, which on the Anthropic API the setting has the model call directly unless the request
      needs code execution; see [Web Tool Callers](../models/anthropic.md#web-tool-callers))
    * Bedrock (TXT and PDF documents, including those returned by tools, on Anthropic models)
    * Claude Agent (documents in a user prompt)
    * xAI (inline citations)

    Only used when the output is text. On Anthropic models, a `tool_choice` that forces a tool call raises a
    `UserError` when the request has a document or Web Fetch tool to cite. Providers that always cite ignore this
    setting. See [Citations, tools and structured output](../citations.md#citations-tools-and-structured-output).
    """

    cache: CacheSetting
    """Enable, configure, or disable library-managed prompt caching for the model request.

    Prompt caching lets the provider serve a long or multi-turn prompt's stable prefix from its cache
    instead of re-processing it. Cache writes cost more than uncached input (1.25x for Anthropic's
    5-minute and OpenAI's GPT-5.6 30-minute caches, 2x for Anthropic's 1-hour cache, 2.5x for OpenAI's
    12-hour cache) while cache reads cost about 0.1x, so a 1.25x write breaks even after one read and a
    2x or 2.5x write after two.

    - `True`: Cache the stable prompt prefix (tool definitions and static instructions)
      and the growing conversation, with the provider's default retention. The library places cache
      breakpoints, using the provider's automatic caching mode for the conversation where one exists.
    - `False`: Disable library-managed caching, the same as leaving the setting unset but also
      overriding a `cache` value in the model's default settings. Explicit
      [`CachePoint`][pydantic_ai.messages.CachePoint] markers and provider-specific cache settings
      still apply, and providers that cache implicitly (e.g. OpenAI, Gemini) still do.
    - `'5m'`/`'30m'`/`'1h'`/`'12h'`: Cache with a specific retention, snapped to the nearest tier the
      provider supports (down where a shorter tier exists).
    - A [`CacheConfig`][pydantic_ai.settings.CacheConfig]: Cache with an optional `retention`, and with
      `messages=False` cache only the stable prefix (tool definitions and static instructions), not the
      conversation: useful for many one-off conversations that share long instructions or tools.

    Explicit `CachePoint` markers in the message history can be combined with this setting; when
    a request would exceed the provider's maximum number of cache breakpoints, the oldest message
    breakpoints are dropped first (on OpenAI, the server drops the earliest breakpoints first, starting
    with the instruction breakpoint). Provider-specific cache settings (e.g. `anthropic_cache`,
    `bedrock_cache_instructions`) take precedence: if any is set, including to `False`, this unified
    field is ignored entirely for that request.

    Silently ignored by model classes not listed below, and by models that cache implicitly without
    request-side configuration.

    Supported by:

    * Anthropic (as `anthropic_cache_instructions`, `anthropic_cache_tool_definitions` and
      `anthropic_cache`, with `anthropic_cache_messages` instead of `anthropic_cache` on the Bedrock
      and Vertex SDK clients)
    * Bedrock (Anthropic and Amazon Nova models; as `bedrock_cache_instructions`,
      `bedrock_cache_tool_definitions` and `bedrock_cache_messages`; Amazon Ergo models instructions only,
      as `bedrock_cache_instructions` without an explicit `ttl`)
    * OpenRouter (Anthropic and Gemini models only; as `openrouter_cache_instructions`,
      `openrouter_cache_tool_definitions` and `openrouter_cache_messages`)
    * OpenAI (GPT-5.6 and later on the OpenAI API and the Azure OpenAI v1 API; as `openai_prompt_cache_options` and
      `openai_cache_instructions`)
    """

    service_tier: ServiceTier
    """The cross-provider service tier to use for the model request.

    See [`ServiceTier`][pydantic_ai.settings.ServiceTier] for the value semantics and
    the per-provider mapping table. Provider-specific settings (`openai_service_tier`,
    `anthropic_service_tier`, `bedrock_service_tier`, `google_interactions_service_tier`, `google_cloud_service_tier`,
    `groq_service_tier`) take precedence over this unified field when set.

    Supported by:

    * OpenAI
    * OpenAI Codex
    * Anthropic
    * Google (Gemini API and Google Cloud)
    * Bedrock
    * Cerebras (sent and enum-validated — HTTP 200 on an ordinary key; the tiers are in private
      preview, so no effect is observable without access)
    * Crusoe
    * DeepSeek
    * GitHub Copilot
    * Groq (`'default'` is sent as `'on_demand'`; `'priority'` is omitted; `'performance'` via `groq_service_tier`)
    * Ollama
    * OpenRouter
    * Snowflake (sent, but Snowflake Cortex rejects `service_tier` with an error)
    * Z.AI
    * Bedrock Mantle
    * xAI (`'default'` and `'priority'` only; `'auto'` and `'flex'` are omitted)
    * Cloudflare

    The OpenAI-derived model classes send the OpenAI value unchanged, so the OpenAI column of the
    mapping table applies to them.
    """

    extra_body: object
    """Extra body to send to the model.

    Supported by:

    * Google Interactions
    * OpenAI
    * OpenAI ChatGPT
    * OpenAI Codex
    * Anthropic
    * Groq
    * HuggingFace
    * Cerebras
    * Crusoe
    * DeepSeek
    * GitHub Copilot
    * Ollama
    * OpenRouter
    * Snowflake
    * Z.AI
    * Bedrock Mantle
    * Cloudflare
    * TypeSafe
    * System One
    * Cloudflare Decisions
    * OpenAI Decisions
    * OpenRouter Decisions
    * Google Decisions

    On the models that build their own `extra_body` (Groq, and the OpenAI-derived Cerebras, OpenRouter,
    Snowflake and Z.AI), the model's own derived keys overwrite yours when the keys collide.
    """


ModelSettingName: TypeAlias = Literal[
    'max_tokens',
    'temperature',
    'top_p',
    'top_k',
    'timeout',
    'request_timeout',
    'first_event_timeout',
    'framing_announcement',
    'max_retries',
    'parallel_tool_calls',
    'tool_choice',
    'seed',
    'presence_penalty',
    'frequency_penalty',
    'logit_bias',
    'stop_sequences',
    'extra_headers',
    'thinking',
    'thinking_summary',
    'citations',
    'cache',
    'service_tier',
    'extra_body',
]
"""The name of a [`ModelSettings`][pydantic_ai.settings.ModelSettings] field, as listed in a model class's
[`unsupported_settings`][pydantic_ai.models.Model.unsupported_settings]."""


class RecordedModelSettings(TypedDict, total=False):
    """The model settings a [`ModelSettingsDeltaPart`][pydantic_ai.messages.ModelSettingsDeltaPart] records, by their unified [`ModelSettings`][pydantic_ai.settings.ModelSettings] keys.

    Only settings that shape what the model produces belong here, never transport or client settings such as
    `extra_headers`, `timeout` or `extra_body`. Each value is JSON-native, so a recorded change round-trips
    through storage and UI protocols unchanged. The framework records `thinking` today; a model adapter decides
    which recorded keys it can send mid-conversation and sends the rest as request-level settings.
    """

    thinking: ThinkingEffort | None
    """The effort level in effect, or `None` when the unified `thinking` setting names no level (`True`, `False` or unset)."""


def merge_model_settings(base: ModelSettings | None, overrides: ModelSettings | None) -> ModelSettings | None:
    """Merge two sets of model settings, preferring the overrides.

    A common use case is: merge_model_settings(<agent settings>, <run settings>)
    """
    # Note: we may want merge recursively if/when we add non-primitive values
    if base and overrides:
        return base | overrides
    else:
        return base or overrides

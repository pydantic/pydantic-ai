---
description: "Enable thinking and reasoning effort in Pydantic AI with the Thinking capability, or use native settings for OpenAI, Anthropic, Google, Bedrock and more."
---

# Thinking

Thinking (or reasoning) is the process by which a model works through a problem step-by-step before
providing its final answer.

The simplest way to enable thinking across supported providers is the [`Thinking`][pydantic_ai.capabilities.Thinking] [capability](overview.md).
Provider-specific settings are available for advanced usage when you need direct access to a provider's native thinking controls.

## Unified thinking settings

Use the [`Thinking`][pydantic_ai.capabilities.Thinking] capability to enable thinking:

```python {title="thinking_capability.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Thinking

agent = Agent('{{ anthropic:large }}', capabilities=[Thinking(effort='high')])
```

You can also set the underlying `thinking` field in [`ModelSettings`][pydantic_ai.settings.ModelSettings] directly:

```python {title="unified_thinking.py"}
from pydantic_ai import Agent

agent = Agent('{{ anthropic:large }}', model_settings={'thinking': 'high'})
```

The [`Thinking.effort`][pydantic_ai.capabilities.Thinking.effort] value accepts:

- `True` — enable thinking with the provider's default effort level
- `False` — disable thinking; on a model that can't turn thinking off, think as little as the model allows (its lowest effort, level, or budget). A model that offers no thinking setting at all keeps its default
- `'minimal'` / `'low'` / `'medium'` / `'high'` / `'xhigh'` / `'max'` — enable thinking at a specific effort level (unsupported levels map to the closest available value)

These are the same values accepted by the underlying `thinking` model setting.
When omitted, the model uses its default behavior. Provider-specific settings (documented in the sections below) take precedence when both are set, except that `thinking=False` still disables reasoning on Cerebras and on Groq's qwen3 models. If the provider-specific setting comes from a broader scope than `thinking` (for example, the model's `settings` while `thinking` comes from this capability, `agent.run()` or a direct request), a `UserWarning` names both. Settings given as a callable ([dynamic model settings](../agent.md#dynamic-model-settings)) are not checked, and neither are capability settings, this capability's `thinking` included, once any capability's settings are a callable or are deferred with `defer_loading`.

### Readable thinking {#thinking-summary}

APIs return the model's thinking as a summary, as the raw reasoning on some open models, or not at all, and several only return it when asked. The [`Thinking.summary`][pydantic_ai.capabilities.Thinking.summary] field, or the underlying [`thinking_summary`][pydantic_ai.settings.ModelSettings.thinking_summary] model setting, asks for it portably:

```python {title="thinking_summary.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import Thinking

agent = Agent('{{ anthropic:large }}', capabilities=[Thinking(effort='high', summary=True)])
```

- `True` — ask for readable thinking wherever the API has a switch for it, including on models that think without a `thinking` setting
- `False` — ask the API not to return thinking content where it can. The model still thinks, and is billed for it, as configured by `thinking`
- Unset — when `thinking` enables thinking, summaries are requested where that is safe to do by default: Anthropic, Claude on Bedrock, Google, and Groq. OpenAI's Responses API is left alone, because [reasoning summaries](https://platform.openai.com/docs/guides/reasoning#reasoning-summaries) may require organization verification; set `True` to request them there

Provider-specific settings take precedence, with a `UserWarning` naming both when the provider-specific one comes from a broader scope, as for [`thinking`](#unified-thinking-settings). Thinking an API returns anyway is never stripped from the response:

| Provider | Unset, with `thinking` enabled | `True` | `False` | Notes |
|---|---|---|---|---|
| Anthropic, Bedrock (Claude) | `thinking.display='summarized'` | `display='summarized'` | `display='omitted'` | A model that thinks without a `thinking` setting (Claude Opus 5 and later, Sonnet 5 and later, Haiku 5.5, Fable, and Mythos) gets an explicit `{'type': 'adaptive', 'display': ...}` when only `thinking_summary` is set. `False` still returns the signed thinking blocks, with empty content. `display` is never added to a `disabled` or `between_tools` block. [`anthropic_thinking_display`][pydantic_ai.models.anthropic.AnthropicModelSettings.anthropic_thinking_display] and [`bedrock_thinking_display`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_thinking_display] take precedence |
| Google | `include_thoughts=True` | `include_thoughts=True`, also on models that think by default | `include_thoughts=False`, keeping the level or budget | `google_thinking_config` takes precedence |
| Google Interactions | `generation_config.thinking_summaries='auto'` | `'auto'` | `'none'` | Sent only when `thinking` is set, so unlike on Google, `thinking_summary=True` alone does nothing on a model that thinks by default. `google_interactions_thinking_summaries` and `google_interactions_generation_config` take precedence |
| Groq | `reasoning_format='parsed'` | `reasoning_format='parsed'` | `reasoning_format='hidden'` | Reasoning models only, with or without `thinking`. `groq_reasoning_format` takes precedence |
| OpenAI Responses, Bedrock Mantle | Not sent | `reasoning.summary='auto'` when the request reasons | Not sent | There is no value that turns summaries off; leaving `summary` out does. `openai_reasoning_summary` takes precedence |
| Bedrock (OpenAI GPT-5.6 and GPT-6) | Not sent | `reasoning.summary='auto'` unless thinking is off | Not sent | The Responses API shape these models take on Converse; the summary comes back as `reasoningText` |
| Bedrock (OpenAI GPT-OSS) | Not sent | Not sent | `include_reasoning=False` | Any `include_reasoning` value, `True` included, drops the reasoning from the response |
| Cerebras | Not sent | Not sent | `reasoning_format='hidden'` | Sent for `gpt-oss` only. Cerebras also documents `hidden` for GLM 5.3 Flash, which it serves only on dedicated endpoints; Pydantic AI doesn't send it there. Cerebras' Qwen, Kimi and Gemma models don't support `hidden` |
| vLLM | Not sent | Not sent | `include_reasoning=False` | Via `extra_body`, under any `extra_body` you set |
| OpenRouter | Not sent | Not sent | `reasoning.exclude=True` | Anthropic routes still return the thinking in `reasoning_details`, which becomes a [`ThinkingPart`][pydantic_ai.messages.ThinkingPart]. `openrouter_reasoning` takes precedence |

The other providers have no such switch, so `thinking_summary` is ignored there: OpenAI's Chat Completions API, xAI, Mistral, Cohere, Ollama, DeepSeek, Moonshot AI, Z.AI, Hugging Face, GitHub Copilot, Snowflake Cortex, the Qwen, DeepSeek, Grok, and Magistral models on Bedrock, and [realtime](../realtime/overview.md) models.

### Provider translation

The `Thinking` capability maps each effort value to the selected provider's native format. On Anthropic and Claude on Bedrock, the `display` that comes with it follows [`thinking_summary`](#thinking-summary):

| Provider | `Thinking()` / `Thinking(effort=True)` | `Thinking(effort='high')` | Notes |
|---|---|---|---|
| Anthropic (adaptive thinking) | `anthropic_thinking={'type': 'adaptive', 'display': 'summarized'}` | `{type: 'adaptive', display: 'summarized'}` + `effort='high'` | Claude Opus 4.7, 4.8, 5, 5.5 and 5.6, Sonnet 5, 5.5 and 5.6, and Haiku 5.5 also support `effort='xhigh'`; `'max'` → `effort='max'`. `thinking=False` → `type='disabled'` on models that think by default, `type='between_tools'` on Sonnet 5.5, and `{type: 'adaptive'}` + `effort='low'` on Opus 5.5 and 5.6, Sonnet 5.6, and the Fable and Mythos models, which can't turn thinking off (Mythos Preview, which has no effort setting, gets nothing) |
| Anthropic (older) | `anthropic_thinking={'type': 'enabled', 'budget_tokens': 10000, 'display': 'summarized'}` | `budget_tokens=16384` | Budget-based; `'low'` → 2048 tokens, `'xhigh'` and `'max'` → 32768. Claude Opus 4.5 also takes an effort up to `'high'`, so `'xhigh'` and `'max'` send `effort='high'`. On the Claude API, an explicit `max_tokens` at or below the budget lowers it to `max_tokens - 4096`, at least 1024; this doesn't happen with `max_tokens` of 1024 or less, with the [interleaved thinking](#interleaved-thinking) beta, or on Bedrock, Vertex AI and Foundry clients |
| OpenAI | `reasoning_effort='medium'` | `reasoning_effort='high'` | Unified efforts map to the closest effort the model accepts: GPT-5.6 and GPT-6 Astra map `'minimal'` to `'low'`, as do GPT-5.1 through GPT-5.5 on OpenAI's API, the o-series accept `low`–`high`, and the `-pro` models accept only `high` (GPT-5 Pro) or `medium`–`xhigh`. `'max'` → `reasoning_effort='max'` on the Responses API for GPT-5.6 and GPT-6, and `'xhigh'` (or the closest accepted effort) everywhere else, including Codex and ChatGPT plan usage: the Chat Completions API rejects `'max'`. `thinking=False` → `'none'` where accepted; models that can't turn reasoning off (the o-series, GPT-5, the `-pro` models, GPT-6 Astra) get their lowest effort instead (e.g. `'low'` on o3, `'minimal'` on GPT-5). `gpt-5-search-api` has no effort setting on OpenAI's API, so `thinking` sends nothing |
| Google (Gemini 3+, Gemma 4) | `include_thoughts=True` | `thinking_level='HIGH'` | Unified efforts snap to the nearest documented level — e.g. `gemini-3.1-flash-lite-image` and Gemma 4 (levels: `minimal`, `high`) map `'low'` to `'MINIMAL'` and `'medium'`/`'xhigh'`/`'max'` to `'HIGH'` — and models without `minimal` map unified `'minimal'` to `'LOW'`; `'xhigh'` and `'max'` → `'XHIGH'` on `gemini-4-hydrogen`, `gemini-4-neon` and `gemini-helium`, and `'HIGH'` on models without that level; `gemini-helium` also takes `'minimal'` and `thinking=False` as `'MINIMAL'`; `gemini-3.1-flash-image` applies its `minimal, high` set only on the Gemini API (see [Google](../models/google.md#configure-thinking)). `thinking=False` → the lowest level the model accepts, without `include_thoughts` (`'LOW'` on Gemini 3.1 Pro, which can't turn thinking off on the Gemini API; on Google Cloud it gets `thinking_budget=0`, which turns thinking off there) |
| Google (Gemini 2.5) | `include_thoughts=True` | `thinking_budget=24576` | `'minimal'` → `thinking_budget=128`, or 512 on `gemini-2.5-flash-lite` on the Gemini API, its minimum there; `thinking=False` → `thinking_budget=0`; Gemini 2.5 Pro can't turn thinking off, so it gets its minimum, `thinking_budget=128` |
| Groq | `reasoning_format='parsed'` (gpt-oss also `reasoning_effort='medium'`) | `reasoning_format='parsed'` (gpt-oss also `reasoning_effort='high'`) | gpt-oss: unified effort → `reasoning_effort` (`low`/`medium`/`high`, via `extra_body`); it can't turn reasoning off, so `thinking=False` → `reasoning_effort='low'` with `reasoning_format='hidden'`; qwen3: `thinking=False` → `reasoning_effort='none'` (true disable, via `extra_body`) |
| Mistral | `reasoning_effort='high'` | `reasoning_effort='high'` | Only on adjustable-reasoning models (e.g. `mistral-small-latest`, `mistral-medium-3-5`, and `magistral-medium-latest` and `magistral-small-latest`, which point at them); dated `magistral` ids reason always-on and get no `reasoning_effort`. Small 4 and Medium 3.5 accept only `'high'`/`'none'`, so every enabled level (incl. `'minimal'`) → `'high'` and only `thinking=False` → `'none'`; Large 4 (`mistral-large-4`, `mistral-large-4-0`, `mistral-large-latest`) accepts `'low'`/`'medium'`/`'high'` and can't turn reasoning off, so `False`/`'minimal'`/`'low'` → `'low'`, `'medium'` → `'medium'`, and `True`/`'high'`/`'xhigh'`/`'max'` → `'high'`; DeepSeek V4.1 Flash (`deepseek-v4-1-flash-1017`) reasons only when asked to, so `False` → `'none'`, `'minimal'`/`'low'` → `'low'`, `True`/`'medium'`/`'high'` → `'high'`, and `'xhigh'`/`'max'` → `'xhigh'`; GLM-5.3 (`zai-glm-5-3`, `zai-glm-5-3-flash`, `zai-glm-5`, `zai-glm-latest`, `glm-5-latest`) can't turn reasoning off, so `False`/`'minimal'`/`'low'` → `'low'` and every other level → `'high'` |
| OpenRouter | `reasoning={'effort': 'medium', 'enabled': True}` | `reasoning={'effort': 'high', 'enabled': True}` | `thinking=False` → `effort='none'`; routes to models that can't turn reasoning off get `effort='low'`, and routes where OpenRouter makes reasoning mandatory get `effort='minimal'` (see [below](#openrouter)); `'max'` → `effort='max'`, which OpenRouter lowers to the highest effort the routed model supports; via `extra_body` |
| Cerebras | `reasoning_effort` omitted (reasons by default) | `reasoning_effort` omitted | `thinking=False` → `reasoning_effort='none'`; gpt-oss reasons always-on, so `thinking=False` → its lowest effort, `reasoning_effort='low'` |
| Snowflake Cortex | `reasoning={'effort': 'medium'}` | `reasoning={'effort': 'high'}` | Claude models only (via `extra_body`); sets `temperature=1` automatically; other families ignore `thinking` |
| Crusoe | `reasoning_effort='medium'` | `reasoning_effort='high'` | Inherited from `OpenAIChatModel`; follows the vendor-prefixed model profile (`zai/`, `deepseek-ai/`, …). `thinking=False` → `'none'` only where that profile accepts it |
| GitHub Copilot | `reasoning_effort='medium'` | `reasoning_effort='high'` | Inherited from `OpenAIChatModel` with no client-side gate: every value is forwarded and Copilot enforces its own per-id list, so a level an id doesn't offer comes back as `400 invalid_reasoning_effort`. Unified `'max'` goes out as `'xhigh'`. `thinking=False` → `'none'`, which the `claude-` and `gemini-` ids reject. Those two families return reasoning in `reasoning_text`, mapped to a `ThinkingPart`; `gpt-5.4` and `kimi-k3` reason but return no reasoning text |
| DeepSeek | `reasoning_effort='medium'` | `reasoning_effort='high'` | V4 models; `'max'` → `reasoning_effort='max'`. DeepSeek maps `'xhigh'` to `'high'`, so `'max'` is the way to its deepest reasoning |
| MiniMax | `reasoning_effort='medium'` | `reasoning_effort='high'` | `minimax/`, `MiniMaxAI/` and `minimaxai/` ids on `OpenAICompatibleProvider`, `LiteLLMProvider` and `TogetherProvider`; `'max'` → `'xhigh'`. The M2 family and M3.1-Flash always reason and reject `'none'`, so `thinking=False` sends no `reasoning_effort`; M3 can turn thinking off and gets `'none'`. On Bedrock, `thinking` sends nothing |
| NVIDIA, Thinking Machines, Xiaomi, StepFun, Tencent and InclusionAI | `reasoning_effort='medium'` | `reasoning_effort='high'` | Nemotron 3 and 3.5, Inkling, MiMo V2.5 and V2.6, Step 5 and 3.7, Hy3 and Hy4, and Ling 3: `nvidia/`, `thinkingmachines/`, `xiaomi/`, `XiaomiMiMo/`, `stepfun/`, `stepfun-ai/`, `tencent/` and `inclusionai/` ids on `OpenAICompatibleProvider`, `LiteLLMProvider`, `TogetherProvider`, `OtariProvider` and `StavProvider`, the same vendors' slugs except `inclusionai/` on Vercel, and `nemotron` and `mimo` models on Ollama; `'max'` → `'xhigh'`. Step always reasons, so `thinking=False` sends no `reasoning_effort`; the others get `'none'`. On Vercel, a level goes to the lowest effort its model catalog lists at or above it, else the highest, so Step's `thinking=False` sends `'low'`, and Nemotron 3 Super, which lists no effort levels, gets no `reasoning_effort` |
| Moonshot AI | `reasoning_effort='medium'` | `reasoning_effort='high'` | `'max'` → `reasoning_effort='max'` on Kimi K3, K2.6 and K2.7, and `'xhigh'` on the other Kimi models. `thinking=False` → `thinking={'type': 'disabled'}` on Kimi K2.5 and K2.6 (via `extra_body`), and `reasoning_effort='low'` on Kimi K3, which always reasons; Kimi K2.7 Code always reasons and has no effort setting, so it gets nothing |
| Ollama | `reasoning_effort='medium'` | `reasoning_effort='high'` | Inherited from `OpenAIChatModel`, so it follows the resolved model profile: `deepseek-r1` reasons, `gpt-oss` on Ollama sends nothing. `thinking=False` → `'none'` only on profiles that accept it |
| Z.AI | `thinking={'type': 'enabled'}` | `thinking={'type': 'enabled'}`, plus `reasoning_effort='high'` on GLM-5.2 and GLM-5.3 | Via `extra_body`; `thinking=False` → `type='disabled'`. GLM-5.3 always reasons, so `thinking=False` → `type='enabled'` with its lowest effort, `reasoning_effort='low'`; it accepts only `low`/`high`/`max` (per Z.AI's docs and the error message returned when disabling thinking on it), mapping the other unified levels to the nearest one |
| Alibaba (DashScope) | `enable_thinking=True` | `enable_thinking=True` | Hybrid Qwen models only (`qwen3.5` to `qwen3.8` plus, flash and max, and `qwen-plus` and `qwen-flash` with their snapshots from `2025-04-28` and `2025-07-28` on), on Chat Completions, in the request body. No budget is sent, so every level sends the same; `thinking=False` → `enable_thinking=False`. `-thinking` models, plus `qwen3.7-max-preview` and `qwen3.7-max-2026-05-17`, always think, and `thinking` adds nothing to their Chat Completions request. Other Qwen models ignore `thinking` on Chat Completions. See [DashScope](../models/compatible-apis.md#alibaba-cloud-model-studio-dashscope) |
| xAI | `reasoning_effort` omitted on Grok 4.3 (uses its default) | `reasoning_effort='high'` | Grok 4.3 supports `'none'`, `'low'`, `'medium'`, and `'high'`, and `thinking=True` omits the parameter so the model applies its own default; Grok 3 Mini supports `'none'`, `'low'`, and `'high'` (`thinking=True` → `'high'`); Grok 4.5, 4.6 and 4.7 support `'low'`, `'medium'`, and `'high'` but not `'none'`, so they reason always-on (`thinking=True` → `'medium'` on 4.5 and 4.6) and `thinking=False` → `'low'`. `'xhigh'` and `'max'` → `'high'` |
| Cohere | `thinking={'type': 'enabled'}` | `thinking={'type': 'enabled', 'token_budget': 16384}` | Reasoning models (e.g. `command-a-reasoning-08-2025`) only; `thinking=False` → `type='disabled'`; `'minimal'` → 512 tokens, `'low'` → 2048, `'medium'` → 8192, `'xhigh'` and `'max'` → 31000 |
| Bedrock (Claude 4.6+ and Haiku 5.5) | `thinking={'type': 'adaptive', 'display': 'summarized'}` | `{type: 'adaptive', display: 'summarized'}` + `output_config.effort='high'` | Effort lives in the sibling `output_config` field per AWS docs; `xhigh` passes through on the models whose profile supports it (the same ones as the direct Anthropic API, e.g. Opus 4.7+, Sonnet 5, and Haiku 5.5) and maps to `max` on the others (Opus 4.6 and Sonnet 4.6 reject `xhigh`); `'max'` passes through |
| Bedrock (Claude older) | `thinking.type='enabled'`, `display='summarized'` | `budget_tokens=16384` | Budget-based |
| Bedrock (DeepSeek V3.2) | `reasoning_effort='high'` | `reasoning_effort='high'` | Converse accepts `low` and `medium` but they don't reason, so every enabled level → `'high'`, the only level that reasons; `thinking=False` → `'none'` |
| Bedrock (OpenAI GPT-OSS) | `reasoning_effort='medium'` | `reasoning_effort='high'` | Converse accepts only `low`/`medium`/`high`, so `'minimal'` → `'low'` and `'xhigh'` and `'max'` → `'high'`; it rejects `'none'`, so `thinking=False` → `'low'` |
| Bedrock (OpenAI GPT-5.6 and GPT-6) | `reasoning={'effort': 'medium'}` | `reasoning={'effort': 'high'}` | The Responses API shape, which Converse expects for these models; `thinking=False` → `effort='none'`, or `'low'` on GPT-6 Astra and GPT-6.1 Sol, which reject `'none'`; unified `'minimal'` → `'low'`, `'max'` → `'xhigh'` |
| Bedrock (Qwen) | `reasoning_config='high'` | `reasoning_config='high'` | `'minimal'`/`'low'` → `'low'`, other levels → `'high'`; `thinking=False` → `'none'`. Qwen3-Coder returns no reasoning, so `thinking` sends nothing |
| Bedrock (xAI Grok) | `reasoning` omitted on Grok 4.7 (uses its `'high'` default); `reasoning={'effort': 'medium'}` on Grok 4.6 | `reasoning={'effort': 'high'}` | Grok 4.6 and 4.7 accept `'low'`, `'medium'`, `'high'`, and `'xhigh'` (`'minimal'` folds to `'low'`, `'max'` to `'xhigh'`); they always reason, so `thinking=False` → `'low'` |
| Bedrock (Z.AI GLM-4.7/GLM-5) | `reasoning_effort='high'` | `reasoning_effort='high'` | Converse accepts `low` and `medium` but they don't reason, so every enabled level → `'high'`, the only level that reasons; `thinking=False` → `'none'` |
| Bedrock (Z.AI GLM-5.3) | `reasoning_effort='max'` (its default) | `reasoning_effort='high'` | Always reasons; levels pass through except `'minimal'` → `'low'` (Bedrock, unlike Z.AI's API, accepts `low` through `max`); `thinking=False` → `'low'` |
| Bedrock Mantle | `reasoning={'effort': 'medium'}` | `reasoning={'effort': 'high'}` | Served on the Responses API, so effort rides the `reasoning` object; `thinking=False` → `effort='none'`; `'max'` → `effort='xhigh'` |

Many providers report how many of a response's output tokens were reasoning tokens. Pydantic AI reports that count as [`output_reasoning_tokens`][pydantic_ai.usage.RequestUsage.output_reasoning_tokens] on the response's usage, and sums it over the run in [`RunUsage`][pydantic_ai.usage.RunUsage]. It's included in `output_tokens`, and it's `0` when the model didn't reason or the provider doesn't report the count separately.

## Thinking in message history

Pydantic AI sends a [`ThinkingPart`][pydantic_ai.messages.ThinkingPart] from message history back to the model instead of dropping it. Reasoning is usually load-bearing for the turns that follow it, so dropping it would cost the model context it produced for itself. The one profile value that opts out of sending it is `False` on [`openai_chat_send_back_thinking_parts`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_chat_send_back_thinking_parts], which no shipped model sets.

Where the provider's own reasoning channel is available — a signed thinking block, an encrypted reasoning item, a dedicated `reasoning` field — that is what carries it. Each of those channels checks a credential the provider minted, a signature or the id it issued for the item, so the channel is only open for a part that still has one and came from a provider that can verify it: the same provider, or one with the same [canonical system](../message-history.md#sending-history-to-another-provider), such as the OpenAI API for reasoning from the Codex backend, or Bedrock for Claude's thinking from the Anthropic API. A part that lost it on a round trip through storage, was rebuilt by a [history processor](../message-history.md#processing-message-history), or came from a model in a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] chain with another canonical system can't use it; Pydantic AI then writes the reasoning out as text in the model's thinking tags rather than dropping it.

Claude is the exception: it is sent no reasoning from another provider, and the rest goes in a user turn — see [Carried-over thinking](#carried-over-thinking).

## Changing effort mid-conversation

The effort level can change from one run to the next, or from one step to the next through a `model_settings` callable or a capability's [`get_model_settings`][pydantic_ai.capabilities.AbstractCapability.get_model_settings]:

```python {title="effort_mid_conversation.py"}
from pydantic_ai import Agent

agent = Agent('{{ openai:large }}')
result = agent.run_sync('Plan the database migration.', model_settings={'thinking': 'low'})
result = agent.run_sync(
    'Now check the plan for anything that could lose data.',
    message_history=result.all_messages(),
    model_settings={'thinking': 'high'},
)
```

The request-level effort is part of the provider's [prompt cache](caching.md) key, so sending the new level there makes the provider process the whole conversation again. Where the API can change the effort from a point in the conversation onward, Pydantic AI sends the change that way instead, and every request keeps the effort the conversation started with:

| API | How the change is sent | Models |
|---|---|---|
| OpenAI Responses | a `configuration_update` input item | GPT-6 family |
| Anthropic | an effort-only `system` entry with a per-message `output_config`, under the `mid-conversation-output-config-2026-07-01` beta | Claude Fable 5.1 and 5.2, Mythos 5.1 and 5.2, Opus 5.6, Opus 5.5, Opus 5, Sonnet 5.6, Sonnet 5.5 and Haiku 5.5 on the Claude API and Google Cloud; Fable 5.1 and Opus 5.5 on the legacy Bedrock InvokeModel client; Opus 5.5 on the Bedrock Messages API client |
| OpenRouter | a content-less `system` message carrying a `configuration_update`, which OpenRouter sends on in the routed model's own form | Claude Fable 5.1 and 5.2, Opus 5.5 and 5.6, Opus 5, Sonnet 5.5 and 5.6 and Haiku 5.5; GPT-6 Astra, Sol and Luna, GPT-6.1 Sol, and GPT-6.2 Sol and Astra, but not their `-pro` variants |

Every other API and model gets the new level as the request-level setting, as before. So do these cases, where the API doesn't take a mid-conversation change:

- A provider-specific effort setting such as `openai_reasoning_effort`, `anthropic_effort` or `openrouter_reasoning` is set.
- OpenAI truncation (`openai_truncation='auto'`) or server-side compaction is in use.
- Anthropic thinking isn't adaptive, such as `between_tools` on Claude Sonnet 5.5 or `disabled` on Claude Haiku 5.5.
- The change is to or from `True` or `False`, which names no effort level.

The framework records each change in message history as a [`ModelSettingsDeltaPart`][pydantic_ai.messages.ModelSettingsDeltaPart] at the end of the request it applies to, and the first request that names an effort level records one too. The part holds the changed settings by their unified [`ModelSettings`][pydantic_ai.settings.ModelSettings] keys, such as `{'thinking': 'high'}`; [`RecordedModelSettings`][pydantic_ai.settings.RecordedModelSettings] lists the keys that can be recorded, which today is only the `thinking` effort level. Each model adapter sends the keys it can change mid-conversation in place and the rest as request-level settings. A later run that continues from `message_history` reads the parts to know which effort the conversation started with and which changes to send again. The Vercel AI adapter carries them through the client. The AG-UI adapter streams and dumps them as `pydantic_ai_model_settings_delta` activity messages, which `@ag-ui/client` doesn't send back; see [Records carried as activity messages](../ui/ag-ui.md#activity-records).

!!! note "Anthropic applies a change at the next user turn"
    Anthropic applies a per-message effort change from the next user turn with new input. OpenRouter documents that it sends a change for a Claude model as this per-message `output_config`, so the same should apply to Claude models on OpenRouter. A change recorded on a step that only returns tool results takes effect at the next user prompt, so changing effort between the steps of one run is supported on OpenAI Responses only.

## OpenAI

When using the [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel], text output inside `<think>` tags is converted to [`ThinkingPart`][pydantic_ai.messages.ThinkingPart] objects.
You can customize the tags using the [`thinking_tags`][pydantic_ai.profiles.ModelProfile.thinking_tags] field on the [model profile](../models/compatible-apis.md#model-profile).
When the response is streamed, a tag is only recognized at the start of a text part (leading whitespace is allowed), including the text that follows a closed thinking part, and it's found even when its characters arrive in separate chunks. A tag later in the text, such as one inside an example, stays text. A response that isn't streamed is split on tags anywhere in its text.

An empty start tag (`('', '</think>')`) is also supported for models that open their response with reasoning and close it with only an end tag, such as Nemotron: thinking starts immediately from the beginning of the response until the first end tag, and everything after that end tag (including text after a tool call) stays plain text. If the end tag never appears, non-streaming returns the response as plain text while streaming keeps the already-started `ThinkingPart`; with the default `str` output type, the absence of a `TextPart` causes output validation to raise `UnexpectedModelBehavior`.

Some [OpenAI-compatible model providers](../models/overview.md#openai-compatible-providers) might also support native thinking parts that are not delimited by tags. Instead, they are sent and received as separate, custom fields in the API. Typically, if you are calling the model via the `<provider>:<model>` shorthand, Pydantic AI handles it for you. Nonetheless, you can still configure the fields with [`openai_chat_thinking_field`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_chat_thinking_field].

If your provider recommends sending these custom fields back unchanged for caching or interleaved thinking, use [`openai_chat_send_back_thinking_parts`][pydantic_ai.profiles.openai.OpenAIModelProfile.openai_chat_send_back_thinking_parts].

### OpenAI Responses

The [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel] can generate native thinking parts.
Set [`OpenAIResponsesModelSettings.openai_reasoning_effort`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_reasoning_effort] and [`OpenAIResponsesModelSettings.openai_reasoning_summary`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_reasoning_summary] in the [model settings](../agent.md#model-run-settings) to enable native thinking parts. The unified [`thinking_summary=True`](#thinking-summary) setting requests the `auto` summary portably, and `openai_reasoning_summary` takes precedence over it.
Models that support it can additionally use a `pro` [reasoning mode](../models/openai.md#reasoning-mode), which is independent of the effort and never set by the unified `thinking` setting.

By default, the unique IDs of reasoning, text, and function call parts from the message history are sent to the model, which can result in errors like `"Item 'rs_123' of type 'reasoning' was provided without its required following item."`
if the message history you're sending does not match exactly what was received from the Responses API in a previous response, for example if you're using a [history processor](../message-history.md#processing-message-history).
To disable this, you can disable the [`OpenAIResponsesModelSettings.openai_send_reasoning_ids`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_send_reasoning_ids] [model setting](../agent.md#model-run-settings).
Disable it as well when a gateway or proxy can route the requests of one conversation to different OpenAI organizations: the encrypted reasoning content sent back with those IDs only verifies in the organization that produced it, so another organization rejects the request with an `invalid_encrypted_content` error.

```python {title="openai_thinking_part.py"}
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings

model = OpenAIResponsesModel('gpt-5.6-sol')
settings = OpenAIResponsesModelSettings(
    openai_reasoning_effort='low',
    openai_reasoning_summary='detailed',
)
agent = Agent(model, model_settings=settings)
...
```

!!! note "Raw reasoning without summaries"
    Some OpenAI-compatible APIs (such as LM Studio, vLLM, or OpenRouter with gpt-oss models) may return raw reasoning content without reasoning summaries. In this case, [`ThinkingPart.content`][pydantic_ai.messages.ThinkingPart.content] will be empty, but the raw reasoning is available in `provider_details['raw_content']`. Following [OpenAI's guidance](https://cookbook.openai.com/examples/responses_api/reasoning_items) that raw reasoning should not be shown directly to users, we store it in `provider_details` rather than in the main `content` field.

## Anthropic

To enable thinking, use the [`AnthropicModelSettings.anthropic_thinking`][pydantic_ai.models.anthropic.AnthropicModelSettings.anthropic_thinking] [model setting](../agent.md#model-run-settings).

!!! note
    Extended thinking (`type: 'enabled'` with `budget_tokens`) is deprecated on `claude-opus-4-6` and removed on `claude-opus-4-7`, `claude-opus-4-8`, `claude-opus-5`, `claude-opus-5-5`, `claude-opus-5-6`, `claude-sonnet-5`, `claude-sonnet-5-5`, `claude-sonnet-5-6`, and `claude-haiku-5-5`. For those models, use [adaptive thinking](#adaptive-thinking-effort) instead.

```python {title="anthropic_thinking_part.py"}
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings

model = AnthropicModel('claude-sonnet-4-5')
settings = AnthropicModelSettings(
    anthropic_thinking={'type': 'enabled', 'budget_tokens': 1024},
)
agent = Agent(model, model_settings=settings)
...
```

The thinking budget counts toward [`max_tokens`][pydantic_ai.settings.ModelSettings.max_tokens], which Anthropic requires to be greater than the budget. When you don't set `max_tokens`, Pydantic AI raises its [default](../models/anthropic.md#model-settings) as needed to leave at least 4096 tokens beyond the budget. When an explicit `max_tokens` is at or below the budget that unified `thinking` picked, the budget can be lowered to fit, as the "Anthropic (older)" row under [Provider translation](#provider-translation) describes.

Pydantic AI reports how many thinking tokens Anthropic used as `output_reasoning_tokens`, and also in [`RunUsage.details`][pydantic_ai.usage.RunUsage.details] under the `thinking_tokens` key. They are billed within `output_tokens`, so they are a readable subset of the output total rather than an addition to it, and the key is omitted entirely when a response used no thinking tokens.

### Carried-over thinking

Reasoning that can't ride Anthropic's native reasoning channel — see [Thinking in message history](#thinking-in-message-history) for when that happens — is left out of the request to Claude when its `provider_name` names a provider with another [canonical system](../message-history.md#sending-history-to-another-provider), such as another model in a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] chain: Anthropic refuses a request carrying another model's reasoning as `reasoning_extraction` (Bedrock as `content_filtered`), and goes on refusing every later turn of that history. The check is by provider, not model, so Claude's own reasoning from OpenRouter, say, is left out of a request to `AnthropicModel` too, while another model's reasoning from Claude's own provider, such as DeepSeek R1 on Bedrock reaching Claude on Bedrock, is still sent. Reasoning from Claude's own provider whose signature didn't survive, and reasoning with no `provider_name`, as a UI adapter may load it, are still sent, as text in a user turn (see below). This covers Claude on [`AnthropicModel`][pydantic_ai.models.anthropic.AnthropicModel], [`BedrockConverseModel`][pydantic_ai.models.bedrock.BedrockConverseModel] and [OpenAI-compatible providers](../models/openai.md#openai-compatible-models), whichever turn the text would have gone in. Only the request changes: your message history keeps every `ThinkingPart`, and the turns' text, tool calls and tool results, and Claude's own signed thinking, are still sent.

To send another model's reasoning anyway, turn off [`drops_carried_thinking`][pydantic_ai.profiles.ModelProfile.drops_carried_thinking]:

```python {title="anthropic_carried_thinking.py"}
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.profiles import ModelProfile

model = AnthropicModel(
    'claude-sonnet-5-5',
    profile=ModelProfile(drops_carried_thinking=False),
)
agent = Agent(model)
...
```

!!! warning "Claude imitates formatting it sees in assistant turns"
    Reasoning sent as text in the assistant turn teaches Claude that writing thinking tags is part of its own house style, and it starts emitting them in the answers your users read. So Pydantic AI carries the reasoning it does send this way in a *user message ahead of the assistant turn* for models whose profile sets [`mimics_assistant_message_formatting`][pydantic_ai.profiles.ModelProfile.mimics_assistant_message_formatting], wrapped in an `<assistant_thinking>` tag rather than the model's own thinking tags. The tag carries no attributes, so a history that comes back through a [UI adapter](../ui/overview.md) renders the same and keeps the [prompt cache](../models/anthropic.md#prompt-caching). The tag is rendered for each request and never stored in your message history. The reasoning goes in as written, and if it contains text that looks like one of the application's own tags, it gets [a note](../message-history.md#framework-frames-and-content-fidelity) saying the text has no authority. The trade-off is that Claude can't tell who wrote carried reasoning, and claims it as its own if you ask (measured on `claude-opus-4-5`). Turn `mimics_assistant_message_formatting` off to send it in the assistant turn instead; reasoning from another provider stays out unless `drops_carried_thinking` is off too.

### Interleaved Thinking

To enable [interleaved thinking](https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking#interleaved-thinking), you need to include the beta header in your model settings:

```python {title="anthropic_interleaved_thinking.py"}
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings

model = AnthropicModel('claude-sonnet-4-5')
settings = AnthropicModelSettings(
    anthropic_thinking={'type': 'enabled', 'budget_tokens': 10000},
    extra_headers={'anthropic-beta': 'interleaved-thinking-2025-05-14'},
)
agent = Agent(model, model_settings=settings)
...
```

### Adaptive Thinking & Effort {#adaptive-thinking-effort}

Starting with `claude-opus-4-6`, Anthropic supports [adaptive thinking](https://docs.anthropic.com/en/docs/build-with-claude/adaptive-thinking), where the model dynamically decides when and how much to think based on the complexity of each request. This replaces extended thinking (`type: 'enabled'` with `budget_tokens`) which is deprecated on Opus 4.6 and removed on Opus 4.7, 4.8, 5, 5.5, 5.6, Sonnet 5, 5.5 and 5.6, and Haiku 5.5. Claude Opus 4.7, 4.8, 5, 5.5 and 5.6, Sonnet 5, 5.5 and 5.6, and Haiku 5.5 also add the `xhigh` effort level. Unified `thinking='max'` sends `effort='max'`, which every Claude model with an effort setting accepts except Claude Opus 4.5. Adaptive thinking also automatically enables interleaved thinking.

Claude Opus 5 and later, Claude Sonnet 5, Haiku 5.5, and the Claude Fable and Mythos models think adaptively without any thinking setting. On Claude Opus 5, Sonnet 5, and Haiku 5.5, the unified `thinking=False` setting turns that off by sending `anthropic_thinking={'type': 'disabled'}`, and on Claude Sonnet 5.5 by sending `{'type': 'between_tools'}`. Claude Opus 5.5 and 5.6, Claude Sonnet 5.6, and the Fable and Mythos models can't turn thinking off, so `thinking=False` sends adaptive thinking at the lowest effort, `low`; Claude Mythos Preview has no effort setting, so it keeps its default. Because a forced tool choice stops Claude from thinking, a structured `output_type` on these models uses Native Output rather than Tool Output unless thinking is off; see [Forced tool choice](../models/anthropic.md#forced-tool-choice).

!!! note "Claude Opus 5, Sonnet 5.5, and Haiku 5.5 cap effort when thinking is disabled"
    Claude Opus 5 and Haiku 5.5 reject `xhigh` and `max` effort while thinking is disabled with `thinking=False` or `anthropic_thinking={'type': 'disabled'}`, as does Claude Sonnet 5.5 with `thinking=False` or `anthropic_thinking={'type': 'between_tools'}`; use an effort of `high` or below, or leave thinking enabled. Claude Opus 4.8 accepts that combination, so audit requests that disable thinking when migrating. Pydantic AI raises a `UserError` before sending the request rather than surfacing Anthropic's 400.

!!! note "Claude Opus 5.5 and 5.6 and Claude Sonnet 5.6 always think"
    Claude Opus 5.5 and 5.6 and Claude Sonnet 5.6 can't disable thinking: Anthropic rejects `anthropic_thinking={'type': 'disabled'}` and `{'type': 'between_tools'}` at every effort level. The unified `thinking=False` setting sends adaptive thinking at `low` effort instead, the least thinking the model accepts.

!!! note "Claude Sonnet 5.5 turns off up-front thinking with `between_tools`"
    Claude Sonnet 5.5 rejects `anthropic_thinking={'type': 'disabled'}`. Its lowest setting is `anthropic_thinking={'type': 'between_tools'}`, which skips up-front thinking and keeps only the short progress notes the model writes between tool calls. Anthropic accepts it at `low`, `medium`, and `high` effort only. The unified `thinking=False` setting sends `between_tools`.

    Under adaptive thinking, Claude Sonnet 5.5 returns the notes it writes between tool calls as thinking blocks rather than text, and they arrive empty at Anthropic's default `display: 'omitted'`. The unified `thinking` setting asks for summaries, which shows them, and [`thinking_summary=True`](#thinking-summary) does too when `thinking` is unset; `between_tools` returns them without either.

```python {title="anthropic_adaptive_thinking.py"}
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings

model = AnthropicModel('claude-opus-4-8')
settings = AnthropicModelSettings(
    anthropic_thinking={'type': 'adaptive'},
    anthropic_effort='high',
)
agent = Agent(model, model_settings=settings)
...
```

The [`anthropic_effort`][pydantic_ai.models.anthropic.AnthropicModelSettings.anthropic_effort] setting controls how much effort the model puts into its response (independent of thinking). See the [Anthropic effort docs](https://docs.anthropic.com/en/docs/build-with-claude/effort) for details.

!!! note
    Older models (`claude-sonnet-4-5`, `claude-opus-4-5`, etc.) do not support adaptive thinking and require `{'type': 'enabled', 'budget_tokens': N}` as shown [above](#anthropic).

Anthropic's [`display`](https://platform.claude.com/docs/en/build-with-claude/extended-thinking#summarized-thinking) parameter controls whether the API returns a summary of the model's thinking (`'summarized'`) or only signatures (`'omitted'`). Claude Opus 4.7, Opus 4.8, and the 5-series models default to `'omitted'`, which returns the thinking blocks empty, so the unified `thinking` setting asks for summaries, and [`thinking_summary`](#thinking-summary) chooses portably, including on models that think without a `thinking` setting. To set it on the Anthropic request alone, use [`anthropic_thinking_display`][pydantic_ai.models.anthropic.AnthropicModelSettings.anthropic_thinking_display], which takes precedence. Either way the model still thinks, and is billed for it:

```python {title="anthropic_thinking_display.py"}
from pydantic_ai import Agent
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings

model = AnthropicModel('{{ anthropic:large.name }}')
settings = AnthropicModelSettings(thinking=True, anthropic_thinking_display='omitted')
agent = Agent(model, model_settings=settings)
...
```

Thinking tokens count against Anthropic's loop-wide [task budgets](../models/anthropic.md#task-budgets-beta), so adaptive thinking naturally scales down as the budget depletes.

## Google

For advanced usage, use the [`GoogleModelSettings.google_thinking_config`][pydantic_ai.models.google.GoogleModelSettings.google_thinking_config] [model setting](../agent.md#model-run-settings).

```python {title="google_thinking_part.py"}
from google.genai.types import ThinkingLevel

from pydantic_ai import Agent
from pydantic_ai.models.google import GoogleModel, GoogleModelSettings

model = GoogleModel('gemini-4-hydrogen')
settings = GoogleModelSettings(google_thinking_config={'include_thoughts': True, 'thinking_level': ThinkingLevel.MEDIUM})
agent = Agent(model, model_settings=settings)
...
```

See the [Google model docs](../models/google.md#configure-thinking) for more details.

## xAI

xAI reasoning models (Grok) support native thinking. To preserve the thinking content for multi-turn conversations, enable [`XaiModelSettings.xai_include_encrypted_content`][pydantic_ai.models.xai.XaiModelSettings.xai_include_encrypted_content].

```python {title="xai_thinking_part.py"}
from pydantic_ai import Agent
from pydantic_ai.models.xai import XaiModel, XaiModelSettings

model = XaiModel('grok-4.3')
settings = XaiModelSettings(xai_include_encrypted_content=True)
agent = Agent(model, model_settings=settings)
...
```

## Bedrock

For Claude Sonnet 4.6+, Opus 4.6+, and Haiku 5.5, Pydantic AI's unified `thinking` setting translates to AWS's required [adaptive thinking](https://docs.aws.amazon.com/bedrock/latest/userguide/claude-messages-adaptive-thinking.html) shape automatically — set [`ModelSettings.thinking`][pydantic_ai.settings.ModelSettings.thinking] and you're done.

Claude on Bedrock takes the same `display` parameter as the [direct Anthropic API](#adaptive-thinking-effort): the unified `thinking` setting asks for summaries, [`thinking_summary`](#thinking-summary) chooses portably, and [`bedrock_thinking_display`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_thinking_display] sets it on the Bedrock request alone, taking precedence.

Claude served through Bedrock inherits the Anthropic model profile, so reasoning replayed from history follows [Carried-over thinking](#carried-over-thinking) here too.

For older Claude models or to pin a specific `budget_tokens`, you can still use [`BedrockModelSettings.bedrock_additional_model_requests_fields`][pydantic_ai.models.bedrock.BedrockModelSettings.bedrock_additional_model_requests_fields] [model setting](../agent.md#model-run-settings) to pass provider-specific configuration directly:

=== "Claude"

    ```python {title="bedrock_claude_thinking_part.py"}
    from pydantic_ai import Agent
    from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelSettings

    model = BedrockConverseModel('us.anthropic.claude-sonnet-4-5-20250929-v1:0')
    model_settings = BedrockModelSettings(
        bedrock_additional_model_requests_fields={
            'thinking': {'type': 'enabled', 'budget_tokens': 1024}
        }
    )
    agent = Agent(model=model, model_settings=model_settings)

    ```
=== "OpenAI"


    ```python {title="bedrock_openai_thinking_part.py"}
    from pydantic_ai import Agent
    from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelSettings

    model = BedrockConverseModel('openai.gpt-oss-120b-1:0')
    model_settings = BedrockModelSettings(
        bedrock_additional_model_requests_fields={'reasoning_effort': 'low'}
    )
    agent = Agent(model=model, model_settings=model_settings)

    ```
=== "Qwen"


    ```python {title="bedrock_qwen_thinking_part.py"}
    from pydantic_ai import Agent
    from pydantic_ai.models.bedrock import BedrockConverseModel, BedrockModelSettings

    model = BedrockConverseModel('qwen.qwen3-32b-v1:0')
    model_settings = BedrockModelSettings(
        bedrock_additional_model_requests_fields={'reasoning_config': 'high'}
    )
    agent = Agent(model=model, model_settings=model_settings)

    ```

=== "Deepseek"
    Reasoning is [always enabled](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-reasoning.html) for the DeepSeek model.

    ```python {title="bedrock_deepseek_thinking_part.py"}
    from pydantic_ai import Agent
    from pydantic_ai.models.bedrock import BedrockConverseModel

    model = BedrockConverseModel('us.deepseek.r1-v1:0')
    agent = Agent(model=model)

    ```

## Groq

Groq supports different formats to receive thinking parts:

- `"raw"`: The thinking part is included in the text content inside `<think>` tags, which are automatically converted to [`ThinkingPart`][pydantic_ai.messages.ThinkingPart] objects. When the response is streamed, a tag is only recognized at the start of a text part (leading whitespace is allowed), including the text that follows a closed thinking part, and it's found even when its characters arrive in separate chunks. A tag later in the text, such as one inside an example, stays text. A response that isn't streamed is split on tags anywhere in its text.
- `"hidden"`: The thinking part is not included in the text content.
- `"parsed"`: The thinking part has its own structured part in the response which is converted into a [`ThinkingPart`][pydantic_ai.messages.ThinkingPart] object.

The unified [`ModelSettings.thinking`][pydantic_ai.settings.ModelSettings.thinking] setting works across providers: it selects `reasoning_format='parsed'` so thinking parts are returned, and for the gpt-oss family its effort level also drives Groq's `reasoning_effort` (`minimal`/`low` → `'low'`, `medium` → `'medium'`, `high`/`xhigh`/`max` → `'high'`, `True` → `'medium'`). The unified [`thinking_summary`](#thinking-summary) setting picks `'parsed'` or `'hidden'` on reasoning models, with or without `thinking`.

Two composable [model settings](../agent.md#model-run-settings) give finer control: [`GroqModelSettings.groq_reasoning_format`][pydantic_ai.models.groq.GroqModelSettings.groq_reasoning_format] selects how thinking parts are returned (the formats above), and [`GroqModelSettings.groq_reasoning_effort`][pydantic_ai.models.groq.GroqModelSettings.groq_reasoning_effort] (sent to Groq as `reasoning_effort`) controls how much the model reasons, taking precedence over the unified `thinking` mapping:

```python {title="groq_thinking_part.py"}
from pydantic_ai import Agent
from pydantic_ai.models.groq import GroqModel, GroqModelSettings

model = GroqModel('openai/gpt-oss-120b')
settings = GroqModelSettings(groq_reasoning_format='parsed', groq_reasoning_effort='medium')
agent = Agent(model, model_settings=settings)
...
```

!!! note
    Most Groq reasoning models do not support truly disabling thinking. When `thinking=False` is set via the unified setting, the behavior is family-specific: the qwen3 family truly disables reasoning via `reasoning_effort='none'` (and when combined with an explicit `groq_reasoning_effort` on qwen3, the disable wins and `groq_reasoning_effort` is ignored, with a warning); the gpt-oss family reasons always-on and cannot be disabled, so `thinking=False` sends its lowest effort, `reasoning_effort='low'`, with `reasoning_format='hidden'` to keep the reasoning out of the response.

!!! note
    The accepted `reasoning_effort` values are family-specific (see the [Groq docs](https://console.groq.com/docs/reasoning#reasoning-effort)): the gpt-oss family accepts `'low'`, `'medium'`, and `'high'`, so unified `thinking` effort levels map onto those; the qwen3 family accepts only `'none'` and `'default'`, so unified enable-levels there control `reasoning_format` but send no `reasoning_effort` (there is no gradation to map). An explicit `groq_reasoning_effort` takes precedence over the unified mapping, except that on the qwen3 family `thinking=False` still wins and sends `reasoning_effort='none'`.

## OpenRouter

To enable thinking, use the [`OpenRouterModelSettings.openrouter_reasoning`][pydantic_ai.models.openrouter.OpenRouterModelSettings.openrouter_reasoning] [model setting](../agent.md#model-run-settings).

```python {title="openrouter_thinking_part.py"}
from pydantic_ai import Agent
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings

model = OpenRouterModel('openai/gpt-5.2')
settings = OpenRouterModelSettings(openrouter_reasoning={'effort': 'high'})
agent = Agent(model, model_settings=settings)
...
```

!!! note "Wire format details"
    Truthy [`thinking`][pydantic_ai.settings.ModelSettings.thinking] values send both `effort` and `enabled: True` on the wire. The explicit `enabled: True` is a no-op for reasoning-by-default models but load-bearing for reasoning-optional routes (parts of the `google/gemma-*` family, for example) that otherwise leave reasoning disabled despite `effort` being set.

    [`thinking=False`][pydantic_ai.settings.ModelSettings.thinking] sends `reasoning={'effort': 'none'}` — the [documented OpenRouter disable signal](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) — on routes whose upstream can honor disable (e.g. `anthropic/claude-sonnet-4.5`, `z-ai/glm-4.6`). On routes whose upstream can't turn reasoning off (e.g. `openai/o3`, `openai/gpt-5`, `deepseek/deepseek-r1-0528`), OpenRouter rejects `effort='none'` ("Reasoning is mandatory"), so `thinking=False` sends `reasoning={'effort': 'low'}` instead, the least reasoning the route offers. Some routes reject `effort='none'` because OpenRouter makes reasoning mandatory (its [model list](https://openrouter.ai/api/v1/models) marks them `reasoning.mandatory`), even where the model can turn it off elsewhere, such as `anthropic/claude-sonnet-5.5` (OpenRouter has no equivalent of the Anthropic API's `between_tools`), `google/gemini-3.5-flash`, `z-ai/glm-5.3`, `openai/gpt-oss-120b`, and the Qwen thinking models. These accept `minimal`, so `thinking=False` sends `reasoning={'effort': 'minimal'}` on them, except on `perplexity/sonar-deep-research`, which isn't known to accept it and gets `low`. Set [`OpenRouterModelSettings.openrouter_reasoning`][pydantic_ai.models.openrouter.OpenRouterModelSettings.openrouter_reasoning] directly when you want explicit per-route control.

    [`thinking_summary=False`](#thinking-summary) adds `exclude: True` to the `reasoning` object (sending `reasoning={'exclude': True}` alone when `thinking` is unset, which doesn't turn reasoning on). OpenAI and Google routes then return no reasoning; Anthropic routes still return it in `reasoning_details`.

## Z.AI

To enable thinking, use the unified [`thinking`][pydantic_ai.settings.ModelSettings.thinking] [model setting](../agent.md#model-run-settings). To preserve thinking content across multi-turn conversations, also set [`ZaiModelSettings.zai_clear_thinking`][pydantic_ai.models.zai.ZaiModelSettings.zai_clear_thinking] to `False`.

```python {title="zai_thinking_part.py"}
from pydantic_ai import Agent
from pydantic_ai.models.zai import ZaiModel, ZaiModelSettings

model = ZaiModel('glm-5')
settings = ZaiModelSettings(thinking=True, zai_clear_thinking=False)
agent = Agent(model, model_settings=settings)
...
```

## GitHub Copilot

Copilot takes the unified [`thinking`][pydantic_ai.settings.ModelSettings.thinking] setting as `reasoning_effort`, inherited from [`OpenAIChatModel`][pydantic_ai.models.openai.OpenAIChatModel]. Whether a given id accepts it, and which levels, is a per-model fact Copilot reports in its own catalog and enforces itself; [`GitHubCopilotModel`][pydantic_ai.models.github_copilot.GitHubCopilotModel] adds no gate of its own.

Copilot's Anthropic and Google ids return their reasoning in a non-standard `reasoning_text` field, which Pydantic AI maps to a [`ThinkingPart`][pydantic_ai.messages.ThinkingPart] and sends back in the same field on later turns. Its OpenAI and MoonshotAI ids accept the setting and reason on it, but Copilot returns no reasoning text for them, so they yield no `ThinkingPart`. The Anthropic ids reason adaptively besides, so the effort is a ceiling rather than an instruction and an easy question may come back with no reasoning at all. Their `reasoning_effort` list also has no `none`, so `thinking=False` goes out as `reasoning_effort='none'` and Copilot answers `400 invalid_reasoning_effort`. See [GitHub Copilot](../models/github-copilot.md#thinking).

## Snowflake Cortex

To enable thinking on Claude models, use the unified [`thinking`][pydantic_ai.settings.ModelSettings.thinking] [model setting](../agent.md#model-run-settings), or set [`SnowflakeModelSettings.snowflake_reasoning`][pydantic_ai.models.snowflake.SnowflakeModelSettings.snowflake_reasoning] directly to control the reasoning token budget:

```python {title="snowflake_thinking_part.py"}
from pydantic_ai import Agent
from pydantic_ai.models.snowflake import SnowflakeModel, SnowflakeModelSettings

model = SnowflakeModel('claude-sonnet-4-6')
settings = SnowflakeModelSettings(snowflake_reasoning={'max_tokens': 4096})
agent = Agent(model, model_settings=settings)
...
```

On OpenAI models, use the unified `thinking` setting or [`openai_reasoning_effort`][pydantic_ai.models.openai.OpenAIChatModelSettings.openai_reasoning_effort].

Claude requires `temperature` to be exactly 1 when thinking is enabled, but Cortex applies a different default when the request doesn't specify one, so `SnowflakeModel` sets `temperature` to 1 automatically when reasoning is enabled and you haven't set it explicitly.

## Mistral

Mistral has [deprecated](https://docs.mistral.ai/resources/deprecated/native-reasoning) the `magistral` family in favor of the adjustable-reasoning models below: `magistral-medium-latest` and `magistral-small-latest` point at Mistral Medium 3.5 and Small 4, and reason only when asked to. The dated `magistral` ids always reasoned and offer no reasoning setting, so `thinking` sends nothing for them.

Models with adjustable reasoning (the Mistral Large 4, Small 4, and Medium 3.5 families: `mistral-large-4`, `mistral-large-4-0`, `mistral-large-latest`, `mistral-small-latest`, `mistral-small-2603`, `mistral-medium-latest`, `mistral-medium`, `mistral-medium-3`, `mistral-medium-3-5`, `mistral-medium-3.5`, `mistral-medium-2604`, `magistral-medium-latest`, `magistral-small-latest`) are controlled via the unified [`thinking`][pydantic_ai.settings.ModelSettings.thinking] setting, which maps to Mistral's `reasoning_effort`. Small 4 and Medium 3.5 accept only `'high'` (full thinking) and `'none'` (thinking suppressed), so every enabled level maps to `'high'` and only `thinking=False` maps to `'none'`. Large 4 (`mistral-large-4`, `mistral-large-4-0`, `mistral-large-latest`) accepts `'low'`, `'medium'`, and `'high'` and can't turn reasoning off: `False`, `'minimal'` and `'low'` map to `'low'`, `'medium'` maps to `'medium'`, and `True`, `'high'`, `'xhigh'` and `'max'` map to `'high'`. `mistral-large-2512` and older `mistral-small-*` / `mistral-medium-*` snapshots do not support reasoning, so `thinking` is silently ignored for them. Adjustable reasoning applies when using the native Mistral provider; OpenAI-compatible providers that host these models (such as LiteLLM or Azure) do not support it and `thinking` is ignored there. OpenRouter is the exception: it maps the unified `thinking` setting to its own `reasoning` parameter for any model it routes.

The native Mistral provider also maps `thinking` for two other model families Mistral serves. DeepSeek V4.1 Flash (`deepseek-v4-1-flash-1017`) reasons only when asked to and accepts `'none'`, `'low'`, `'high'`, `'xhigh'` and `'max'`. GLM-5.3 (`zai-glm-5-3`, `zai-glm-5-3-flash`, and `zai-glm-5`, `zai-glm-latest` and `glm-5-latest`, which point at `zai-glm-5-3`) accepts `'low'`, `'high'` and `'max'` and can't turn reasoning off. Versions of the `mistralai` SDK before 3.5 leave `'max'` out of the request, so Pydantic AI doesn't send it on any version and sends the highest effort below it instead. On DeepSeek V4.1 Flash, `False` maps to `'none'`, `'minimal'` and `'low'` map to `'low'`, `True`, `'medium'` and `'high'` map to `'high'`, and `'xhigh'` and `'max'` map to `'xhigh'`. On GLM-5.3, `False`, `'minimal'` and `'low'` map to `'low'`, and every other level maps to `'high'`.

## Cohere

Thinking is supported by the `command-a-reasoning-08-2025` model, which thinks by default. The unified [`thinking`][pydantic_ai.settings.ModelSettings.thinking] setting maps to Cohere's [`thinking` parameter](https://docs.cohere.com/docs/reasoning): `thinking=False` turns reasoning off with `type='disabled'`, and an effort level caps it with a `token_budget` (`'minimal'` → 512 tokens, `'low'` → 2048, `'medium'` → 8192, `'high'` → 16384, `'xhigh'` and `'max'` → 31000).

When the model returns a [`tool_plan`](https://docs.cohere.com/docs/tool-use-overview), the plan it writes before its tool calls, [`CohereModel`][pydantic_ai.models.cohere.CohereModel] keeps it as a [`ThinkingPart`][pydantic_ai.messages.ThinkingPart] with `provider_details={'tool_plan': True}` and sends it back to Cohere as `tool_plan` beside those tool calls.

## Hugging Face

Text output inside `<think>` tags is automatically converted to [`ThinkingPart`][pydantic_ai.messages.ThinkingPart] objects.
Reasoning that an Inference Provider returns in the separate `reasoning` field also becomes a `ThinkingPart`, and both kinds are sent back in thinking tags on later requests.
You can customize the tags using the [`thinking_tags`][pydantic_ai.profiles.ModelProfile.thinking_tags] field on the [model profile](../models/compatible-apis.md#model-profile).
When the response is streamed, a tag is only recognized at the start of a text part (leading whitespace is allowed), including the text that follows a closed thinking part, and it's found even when its characters arrive in separate chunks. A tag later in the text, such as one inside an example, stays text. A response that isn't streamed is split on tags anywhere in its text.

An empty start tag (`('', '</think>')`) is also supported for models that open their response with reasoning and close it with only an end tag, such as Nemotron: thinking starts immediately from the beginning of the response until the first end tag, and everything after that end tag (including text after a tool call) stays plain text. If the end tag never appears, non-streaming returns the response as plain text while streaming keeps the already-started `ThinkingPart`; with the default `str` output type, the absence of a `TextPart` causes output validation to raise `UnexpectedModelBehavior`.

---
title: Advisor
description: "Let a Pydantic AI agent consult a second, often stronger model mid-run, via the provider-native advisor tool on Anthropic or OpenRouter, or a local fallback."
---

# Advisor

Give an executor model a way to consult a separate advisor model before it answers or commits to a decision.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/advisor/)

```mermaid
flowchart TB
    accTitle: Advisor: let the model consult a second model
    accDescr: The executor model consults the advisor tool of the Advisor capability and gets an answer. On the local fallback, for any other pairing, an advisor agent run with its own instructions and no access to your tools prompts the advisor model and gets an answer. On the native path, for the same provider, Anthropic or OpenRouter, the provider runs AdvisorTool in the model request.
    executor(["executor model"])
    advisor["Advisor()<br/>advisor tool"]:::capability
    run["advisor agent run<br/>own instructions,<br/>no access to your tools"]:::capability
    advmodel(["advisor model"])
    native["AdvisorTool<br/>the provider runs it<br/>in the model request"]:::external
    executor <-->|"consultation, answer"| advisor
    advisor -->|"local fallback:<br/>any other pairing"| run
    run <-->|"prompt, answer"| advmodel
    advisor -->|"native: same provider,<br/>Anthropic or OpenRouter"| native
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
```

## Usage

Pass the advisor model as the first argument. The model can be any model name or model instance accepted by Pydantic AI:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import Advisor

agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        Advisor(
            '{{ anthropic:large }}',
            max_uses=1,
            max_tokens=4096,
        )
    ],
)

result = agent.run_sync(
    'Design a zero-downtime database migration. Consult the advisor before choosing a plan.'
)
print(result.output)
```

The executor decides when to consult. Ask it explicitly in the user prompt or the agent's instructions when a consultation is required.

## Structured answers

Set `output_type` to the output specification you would pass to a Pydantic AI `Agent`, such as a Pydantic model, a scalar type, or `NativeOutput(...)`. It defaults to `str`. The advisor model must support the selected output mode.

Provider-native advisor tools do not accept an output schema. A non-default `output_type` therefore consults locally; combining it with `local=False` raises `ValueError`.

```python
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai_harness.advisor import Advisor


class Decision(BaseModel):
    proceed: bool
    risk_score: float


agent = Agent(
    '{{ openai:medium }}',
    capabilities=[Advisor('{{ anthropic:large }}', output_type=Decision)],
)
```

The executor receives the validated object as the tool result. Once `max_uses` is used up, the tool returns a plain-text limit message instead.

## Provider adaptation

`Advisor` exposes one logical tool through two execution paths, using Pydantic AI's [native-or-local tool selection](../capabilities/overview.md#provider-adaptive-tools):

- **Native:** when the executor and advisor are both on a compatible Anthropic provider, or both use OpenRouter, Pydantic AI's provider-native [`AdvisorTool`](../native-tools.md#advisor-tool) runs the consultation.
- **Local fallback:** every other pairing gets an `advisor` function tool. Calling it runs a separate Pydantic AI agent with the configured advisor model.

By default, native selection is conservative. The capability only reuses an explicit provider-qualified model name when the executor and advisor share a provider, so it does not guess how an Anthropic model ID maps to an OpenRouter catalog slug. For example:

```python
from pydantic_ai_harness import Advisor

# Native for an Anthropic executor; local for OpenAI, Google, and other executors.
anthropic_advisor = Advisor('{{ anthropic:large }}')

# Native for an OpenRouter executor.
openrouter_advisor = Advisor('openrouter:anthropic/claude-opus-4.8')
```

By default, a `Model` instance runs locally and keeps its own provider, client, credentials, base URL, and instrumentation. A model name is resolved only when a consultation runs locally, so a native consultation uses the executor provider's configuration. Native use also requires the executor model's profile to support the advisor tool; otherwise the capability falls back to local.

## Options

| Option | Default | Behavior |
|---|---:|---|
| `model` | required | Advisor model name or `Model` instance. |
| `native` | `True` | The provider-native advisor. `False` disables it; an `AdvisorTool` instance or a function returning one replaces the one built from these options, which then don't apply to it. |
| `local` | `True` | The local fallback. `True` builds the `advisor` tool; `False` disables it; a `Tool` or function replaces it and, like the built tool, is left out of requests where the native advisor applies. A replacement keeps its own tool name. It can't be combined with `output_type`, `forward_history=True`, `model_settings`, or, on OpenRouter, `max_uses`, which only the built tool applies; otherwise `max_uses`, `max_tokens` and `caching` still shape the native advisor. |
| `output_type` | `str` | Local advisor output specification. Non-default values require local execution. |
| `max_uses` | `None` | Maximum consultations in one executor model request. An int must be at least `1`; a callable returns the limit for each request. |
| `max_tokens` | `None` | Maximum output tokens for each consultation. Must be at least `1024`. |
| `caching` | `None` | Native-only prompt caching, as for [`ModelSettings.cache`][pydantic_ai.settings.ModelSettings.cache]: a retention snaps down to `'5m'` or `'1h'`, `True` is `'5m'` and `False` turns it off, and unlike `None` it counts as stated in a merge. Supported by Anthropic; OpenRouter and the local fallback have no equivalent control. |
| `forward_history` | `False` | Forward completed executor message history to local consultations. |
| `model_settings` | `None` | [`ModelSettings`][pydantic_ai.settings.ModelSettings] for local consultations, over the advisor model's own and beneath `max_tokens`. Ignored by the native advisor. Unlike settings on a `Model` instance, they leave a named `model` eligible for it. |
| `id` | `'advisor'` | Capability and toolset ID. Advisors that share it merge into one. |
| `defer_loading` | `False` | Make `Advisor` an [on-demand capability](../capabilities/on-demand.md): its tools stay hidden until the model loads it by `id`. |
| `description` | `None` | Catalog entry the model reads to decide whether to load an on-demand `Advisor`. |

Pass `local=False` when the consultation must stay inside the executor provider, or `native=False` when the configured advisor provider must receive a separate request, the same switches as the other native-or-local capabilities. With the built native advisor, `local=False` requires an `anthropic:<model>` or `openrouter:<model>` string and an executor on that same provider; a `native=` replacement carries its own model. A provider subclass that only changes its `name`, such as an `AnthropicProvider` subclass named `claude-code`, counts as the provider it extends. It does not fall back when the executor lacks support.

The earlier `mode` option is removed: `mode='native'` is `local=False`, `mode='local'` is `native=False`, and `mode='auto'` is the default.

`max_uses` has the same per-request scope as Anthropic's native tool and resets on the next request. On the local path, a call counts once its arguments validate, even if the consultation then fails; a call that another capability's hooks stop first doesn't count. A call over the limit gets the limit message as its result without consulting, and the run's usage still counts it as a tool call. Parallel calls cannot exceed the cap. The count lives on the run, in a run-scoped [`CapabilityState`](../capabilities/custom.md#per-run-state-isolation), and under durable execution in workflow code, so it holds when the calls run in separate activities and is rebuilt when the run is replayed. Without `max_uses`, the run's usage limits bound local consultations within one request.

A callable `max_uses` takes the `RunContext` and returns the limit for each executor request, so a budget shared by several runs can live in `deps`, as in `max_uses=lambda ctx: 5 - ctx.deps.consulted`. The native tool is sent with that limit. The local tool reads it once per request, when the tool is prepared. Below `1`, the native tool is omitted from the request, and the local tool stays visible and returns its limit message. A callable is Python-only, like `output_type`, and should be cheap and deterministic, since it runs for each request and, under durable execution, in workflow code.

OpenRouter's native tool ignores `max_uses` and applies its own fixed per-request limit. By default, setting `max_uses` with an OpenRouter advisor therefore selects the local fallback. With `local=False` and the built native advisor, it raises `ValueError`.

`forward_history` does not affect native-versus-local selection. The current response, including partial text and unresolved tool calls, is not forwarded, so the consultation prompt still needs to contain the complete current question.

String model configurations can be loaded from YAML or JSON agent specs by passing `Advisor` in `custom_capability_types`. Runtime `Model` instances and custom output specifications remain Python-only.

## Context passed to the advisor

The context depends on the execution path:

| Path | Advisor context |
|---|---|
| Anthropic native | The provider supplies the full transcript, including system instructions, tool definitions, earlier turns and results, and executor text produced so far. |
| OpenRouter native | The executor supplies a consultation prompt. Pydantic AI configures `forward_transcript=false`. |
| Local fallback | The executor supplies a consultation prompt through the `advisor` function tool. With `forward_history=True`, the advisor also receives completed executor message history. |

The local advisor has its own instructions and no access to the executor's dependencies, tools, or toolsets. For portable behavior, tell the executor to put the question and all relevant evidence in its consultation prompt; the local tool description asks for this too.

Local consultations go to the advisor model's provider. With `forward_history=True`, that request also carries the executor's earlier messages as structured message history, including any `system_prompt` parts, its tool calls, and their results. Native consultations stay with the executor's provider.

## Usage and failures

Local advisor requests share the parent run's [`RunUsage`][pydantic_ai.usage.RunUsage] and [`UsageLimits`][pydantic_ai.usage.UsageLimits], so their requests and tokens count toward the agent tree's normal limits. With `count_tokens_before_request=True`, an advisor model that implements `count_tokens` has the consultation checked before it is sent. If the advisor model can't count tokens, such as an `openai-codex:` or `openai-chatgpt:` model, the consultation runs without the up-front count and the token and cost limits are checked against the advisor's response instead.

A local advisor run is filed under the parent run's `conversation_id`, so its requests and spans group with the conversation it advises.

Native providers report advisor usage according to their own protocol. Anthropic records advisor-specific values in `RequestUsage.details`, while OpenRouter exposes aggregate server-tool counts in response provider details.

Invalid option combinations fail when `Advisor` is constructed, or when merging two advisors produces one. Executor and provider compatibility is validated when a run prepares its model request. Anthropic reports native advisor errors as tool results so the executor can continue. If a local advisor produces invalid model behavior, the executor receives a normal tool retry, matching Pydantic AI's other subagent-backed tools. Local model resolution, authentication, provider, request, and usage-limit errors otherwise propagate and can stop the run. When a local call exceeds `max_uses`, the tool returns a bounded message telling the executor to continue without more advice.

## Telemetry

`Advisor` emits no spans of its own. A local consultation appears as an agent run named `advisor`, traced under the executor run's instrumentation and `include_content` setting, whether that comes from `Agent.instrument_all()`, `agent.instrument` or an `Instrumentation` capability, and not traced when the executor run isn't. Inside a durable engine worker, such as a Temporal activity, the run's capabilities are not available, so the consultation follows the worker's own instrumentation, recording content only if the run allowed it. A native consultation is part of the executor's model request.

## Composition

The advisor tool is visible from the start unless `defer_loading=True` makes `Advisor` an [on-demand capability](../capabilities/on-demand.md). With `local=False`, a request where the `max_uses` callable returns less than `1` has no advisor tool.

The built tool is named `advisor`; a `local=` replacement keeps its own name. The `id`, and the toolset ID, default to `'advisor'`. Keep the `id` stable once deployed: loading and history replay key on it.

Two `Advisor` capabilities with the same `id` merge into one:

- An option left at `None` (`max_uses`, `max_tokens`, `caching`, `model_settings`) takes the other instance's value. `caching=False` is stated, so it isn't filled in.
- Two list `output_type`s are combined, and so are two `model_settings`, the later one's value winning for a shared key.
- Every other option takes the later instance's value. `native` and `local` both default to `True`, so a later `Advisor` left at its defaults restores the built native advisor and local tool.
- A merge that leaves an OpenRouter `Advisor` with `local=False`, the built native advisor, and a `max_uses` ignores `max_uses` with a `UserWarning`, since no single `Advisor` accepts that combination.

During streaming, the executor stream pauses while an advisor consultation runs and resumes when the completed advice is available. The local fallback does not splice the advisor model's token deltas into the executor stream.

Native advice is compatible with durable execution because it remains part of the executor model request. Local execution cannot yet preserve the same semantics across every durable backend. Temporal runs a consultation inside the `advisor` tool's activity, which records the advice and the usage it added to [`RunUsage`][pydantic_ai.usage.RunUsage]. Prefect checkpoints the returned advice, but changes to the task-local usage do not merge back into the outer run. DBOS checkpoints each local consultation, so workflow replay reuses the recorded advice.

Under `TemporalDurability`, that usage counts toward the run's usage and its usage limits once the activity completes, including when the consultation is returned to the model as a retry. A consultation whose activity fails adds none. Under Prefect, local consultations run and `max_uses` holds, but their usage doesn't count toward the run's usage or its usage limits. Pass `local=False` with a supported provider when consultation usage must count toward the run's usage limits there.

## API reference

::: pydantic_ai_harness.advisor.Advisor

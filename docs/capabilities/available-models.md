---
description: "Pick a Pydantic AI agent's model from the provider API keys set when a run starts, falling back across them, with the AvailableModels capability."
---

# Available Models

[`AvailableModels`][pydantic_ai.capabilities.AvailableModels] is a [capability](overview.md) that picks an agent's model from the provider credentials set in the environment when a run starts. It suits an agent that runs somewhere other than where it was written, like a template, a shared [agent spec](../agent-spec.md) or a CI job, whose users have keys for one or two providers, not necessarily the one a fixed model would name:

```python {title="available_models.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import AvailableModels

agent = Agent(capabilities=[AvailableModels()])
```

With no arguments, the candidates are one model per provider, in this order: the [Pydantic AI Gateway](../gateway.md), Anthropic, OpenAI, Google and xAI. They're listed in [`AvailableModels.default_models`][pydantic_ai.capabilities.AvailableModels.default_models], and change between releases as new models come out. To pick the models and their order yourself, pass model IDs, in order of preference:

```python {title="available_models_candidates.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import AvailableModels

agent = Agent(capabilities=[AvailableModels('{{ anthropic:medium }}', '{{ openai:medium }}')])
```

`AvailableModels` is a [`ModelFallback`](model-fallback.md) whose models are the candidates whose credentials are set. When the agent has no model of its own, the first of them serves the run, and the others are fallen back to when it fails, as with `ModelFallback`: a key that's set but rejected, or a provider that's down, moves the request on to the next one. `fallback_on` and `sticky` work as they do for `ModelFallback`.

## Which candidates are usable

A model ID is usable when one of the environment variables its provider reads its API key from is set to a non-empty value. That's checked when each run starts, not when the capability is built, so a key set after the agent was built counts. Nothing is sent to the provider to check it, and no file is read: a key that's set is enough, and a request that then fails is fallen back from.

The environment variables come from [`AvailableModels.provider_credentials`][pydantic_ai.capabilities.AvailableModels.provider_credentials], keyed by the provider prefix of a model ID. A `gateway/...` model ID checks `PYDANTIC_AI_GATEWAY_API_KEY` and `PAIG_API_KEY`, Anthropic's `ANTHROPIC_API_KEY`, OpenAI's `OPENAI_API_KEY`, Google's `GOOGLE_API_KEY` and `GEMINI_API_KEY`, and xAI's `XAI_API_KEY`. Groq, Mistral, OpenRouter, DeepSeek, Cerebras, Cohere, Fireworks, Together, Moonshot AI, Hugging Face, Z.AI, Meta, Crusoe, Heroku and TypeSafe are listed too. The first of a provider's variables that's set decides: a `PYDANTIC_AI_GATEWAY_API_KEY` set to an empty value makes the Gateway unusable even when `PAIG_API_KEY` is set, as it does for the Gateway provider.

Providers that authenticate in other ways, like Bedrock's and Google Cloud's credential chains, aren't listed, and neither are local servers like Ollama, which need no key. To use one, pass the environment variables that say it's set up as `credentials`, keyed by the model ID's provider prefix. The same argument replaces the variables of a listed provider:

```python {title="available_models_credentials.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import AvailableModels

agent = Agent(
    capabilities=[
        AvailableModels(
            '{{ anthropic:medium }}',
            'ollama:qwen3',
            credentials={'ollama': 'OLLAMA_BASE_URL'},
        )
    ]
)
```

A model ID whose provider has no environment variables to check raises a [`UserError`][pydantic_ai.exceptions.UserError] when the capability is built. A [`Model`][pydantic_ai.models.Model] instance is always usable, as it was given its credentials when it was built.

## When nothing is usable

When the agent has no model and no candidate is usable, the run raises a `UserError` before any request, listing each candidate and the environment variables checked for it:

```text
No model has credentials available: checked `gateway/anthropic:...` (`PYDANTIC_AI_GATEWAY_API_KEY` or `PAIG_API_KEY`), `anthropic:...` (`ANTHROPIC_API_KEY`), ... Set one of these environment variables, or give the agent a model.
```

## With a model of its own

As with `ModelFallback`, a model given to the agent, to [`agent.run(model=...)`][pydantic_ai.agent.AbstractAgent.run] or to [`Agent.override`][pydantic_ai.agent.Agent.override] is attempted first, and the usable candidates follow it as fallbacks. When none is usable, the run goes on with that model alone, as it would without `AvailableModels`, so a test that overrides the model with a [`TestModel`](../testing.md) doesn't need any keys set.

## Telemetry

When the agent is [instrumented](../logfire.md), the agent run span lists the run's usable candidates, in order, in its `pydantic_ai.available_models` attribute. Each model request span names the model that answered, and lists the attempts that failed before it, as described in [Failed attempts and telemetry](model-fallback.md#failed-attempts-and-telemetry).

## In agent specs {#agent-specs}

In an [agent spec](../agent-spec.md), name the capability on its own for the default candidates, or give the candidates and any other arguments as keyword arguments. `fallback_on` takes exception names, as [`ModelFallback`'s does](model-fallback.md#agent-specs):

```yaml {title="available_models_spec.yaml" test="skip"}
capabilities:
  - AvailableModels
  - AvailableModels:
      models: [{{ anthropic:medium }}, ollama:qwen3]
      credentials: {ollama: OLLAMA_BASE_URL}
      sticky: true
```

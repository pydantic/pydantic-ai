---
description: "Pick a Pydantic AI agent's model from the provider API keys set when a run starts, falling back across them, with the ModelFromCredentials capability."
---

# Model From Credentials

[`ModelFromCredentials`][pydantic_ai.capabilities.ModelFromCredentials] is a [capability](overview.md) that picks an agent's model from the provider credentials set in the environment when a run starts. It suits an agent that runs somewhere other than where it was written, like a template, a shared [agent spec](../agent-spec.md) or a CI job, whose users have keys for one or two providers, not necessarily the one a fixed model would name:

```python {title="model_from_credentials.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelFromCredentials

agent = Agent(capabilities=[ModelFromCredentials()])
```

With no arguments, the candidates are one model per provider, in this order: the [Pydantic AI Gateway](../gateway.md), Anthropic, OpenAI, Google and xAI. They're listed in [`ModelFromCredentials.default_models`][pydantic_ai.capabilities.ModelFromCredentials.default_models], and change between releases as new models come out. To pick the models and their order yourself, pass model IDs, in order of preference:

```python {title="model_from_credentials_candidates.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelFromCredentials

agent = Agent(capabilities=[ModelFromCredentials('{{ anthropic:medium }}', '{{ openai:medium }}')])
```

`ModelFromCredentials` is a [`ModelFallback`](model-fallback.md) whose models are the candidates whose credentials are set. When the agent has no model of its own, the first of them serves the run, and the others are fallen back to when it fails, as with `ModelFallback`: a key that's set but rejected, or a provider that's down, moves the request on to the next one. `fallback_on` and `sticky` work as they do for `ModelFallback`.

## Which candidates are usable

A model ID is usable when one of the environment variables its provider reads its API key from is set to a non-empty value. That's checked when each run starts, not when the capability is built, so a key set after the agent was built counts. Nothing is sent to the provider to check it, and no file is read: a key that's set is enough, and a request that then fails is fallen back from.

The environment variables are the ones the model ID's provider reads its API key from, its [`credential_env_vars`][pydantic_ai.providers.Provider.credential_env_vars]: Anthropic's `ANTHROPIC_API_KEY`, OpenAI's `OPENAI_API_KEY`, Google's `GOOGLE_API_KEY` or `GEMINI_API_KEY`, xAI's `XAI_API_KEY`, and so on. A `gateway/...` model ID is usable when the Gateway's key is set, read as [`gateway_provider()`][pydantic_ai.providers.gateway.gateway_provider] reads it: `PYDANTIC_AI_GATEWAY_API_KEY`, or `PAIG_API_KEY` when that isn't set, or `LOGFIRE_API_KEY` when neither is set and the key counts as a Gateway key on the same terms — it encodes a region, `LOGFIRE_BASE_URL` isn't set, and any configured Gateway base URL is its own region's Gateway.

Providers that authenticate in other ways, like Bedrock's and Google Cloud's credential chains, declare no variables, and neither do local servers like Ollama, which need no key. To use one, pass the environment variables that say it's set up as `credentials`, keyed by the model ID's provider prefix. A provider that declares its own variables is always checked with them, so naming it in `credentials` raises a [`UserError`][pydantic_ai.exceptions.UserError]:

```python {title="model_from_credentials_credentials.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import ModelFromCredentials

agent = Agent(
    capabilities=[
        ModelFromCredentials(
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

The Gateway entry names only the Gateway's own variables (`PYDANTIC_AI_GATEWAY_API_KEY` or `PAIG_API_KEY`); `LOGFIRE_API_KEY` is checked too, on the same terms as above.

Until a candidate is usable, the capability's model is only picked during a run, so outside one, `agent.set_mcp_sampling_model()` needs a model passed to it, and resuming a suspended response needs the model that created it.

## With a model of its own

As with `ModelFallback`, a model given to the agent, to [`agent.run(model=...)`][pydantic_ai.agent.AbstractAgent.run] or to [`Agent.override`][pydantic_ai.agent.Agent.override] is attempted first, and the usable candidates follow it as fallbacks. When none is usable, the run goes on with that model alone, as it would without `ModelFromCredentials`, so a test that overrides the model with a [`TestModel`](../testing.md) doesn't need any keys set.

Checking a candidate imports its provider's package, so `ModelFromCredentials()` imports the SDK of each default candidate that's installed.

## Durable execution

`ModelFromCredentials` can't be used on an agent with a [durable execution](../durable_execution/overview.md) engine: which candidates are usable is read from the environment of the worker running the agent's code, which can differ when a run is replayed, so the agent raises a [`UserError`][pydantic_ai.exceptions.UserError] when it's built. Give a durable agent its model instead.

## Telemetry

When the agent is [instrumented](../logfire.md), the run records a `usable models` span listing the run's usable candidates, in order, in its `pydantic_ai.usable_models.models` attribute. When the agent has a model of its own and no candidate is usable, the capability steps aside for the run and records nothing. Each model request span names the model that answered, and lists the attempts that failed before it, as described in [Failed attempts and telemetry](model-fallback.md#failed-attempts-and-telemetry).

## In agent specs {#agent-specs}

In an [agent spec](../agent-spec.md), name the capability on its own for the default candidates, or give the candidates and any other arguments as keyword arguments. `fallback_on` takes exception names, as [`ModelFallback`'s does](model-fallback.md#agent-specs):

```yaml {title="model_from_credentials_spec.yaml" test="skip"}
capabilities:
  - ModelFromCredentials
  - ModelFromCredentials:
      models: [{{ anthropic:medium }}, ollama:qwen3]
      credentials: {ollama: OLLAMA_BASE_URL}
      sticky: true
```

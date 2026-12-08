---
description: "Map custom model names to Pydantic AI models with ResolveModelId, using run dependencies for per-user API keys, per-tenant providers or model registries."
---

# Resolve Model ID

[`ResolveModelId`][pydantic_ai.capabilities.ResolveModelId] is a [capability](overview.md) that turns application-specific model IDs into [`Model`][pydantic_ai.models.Model] instances. The resolver can use run dependencies to look up tenant-specific providers, credentials, or model registries:

```python {title="resolve_model_id.py"}
from dataclasses import dataclass
from typing import Any

from pydantic_ai import Agent, ModelResolutionContext
from pydantic_ai.capabilities import ResolveModelId
from pydantic_ai.models import Model, infer_model
from pydantic_ai.providers import Provider, infer_provider
from pydantic_ai.providers.openai import OpenAIProvider


@dataclass
class Deps:
    """Per-user provider credentials."""

    openai_api_key: str


def resolve_model(ctx: ModelResolutionContext[Deps], model_id: str) -> Model | None:
    """Resolve IDs in the `user:` namespace with the current user's credentials."""
    if not model_id.startswith('user:'):
        return None

    def provider_factory(provider_name: str) -> Provider[Any]:
        if provider_name == 'openai':
            return OpenAIProvider(api_key=ctx.deps.openai_api_key)
        return infer_provider(provider_name)

    return infer_model(model_id.removeprefix('user:'), provider_factory)


agent = Agent(
    'user:{{ openai:medium }}',
    deps_type=Deps,
    capabilities=[ResolveModelId(resolve_model)],
)
```

A realtime session takes its model per call rather than through this capability, so pass the same
kind of factory to [`infer_realtime_model()`][pydantic_ai.realtime.infer_realtime_model] instead:
`agent.realtime(infer_realtime_model('{{ openai:realtime }}', provider_factory=...))`.

The resolver may be synchronous or asynchronous. Its full callable signature is
`(ModelResolutionContext[Deps], str) -> Model | None | Awaitable[Model | None]`.
The convenience capability adapts both forms to the asynchronous
[`resolve_model_id()`][pydantic_ai.capabilities.AbstractCapability.resolve_model_id] hook.

Resolvers form a chain in capability order: the first non-`None` result wins, and Pydantic AI falls back to normal model inference if every resolver returns `None`. See [Resolving model IDs](custom.md#resolving-model-ids) to implement the hook in a custom capability and understand when each resolver tree is used.

Each run enters and exits the model the resolver returns, so a run closes the HTTP client of a model your registry caches, and its next run opens a new one. To keep its connections across runs, enter that model or its provider yourself; see [HTTP client lifecycle](../models/overview.md#http-client-lifecycle). An `http_client` you pass in is never closed.

!!! note "Durable execution"
    Under [durable execution](../durable_execution/overview.md) (Temporal, DBOS, Prefect), the resolver runs again inside the activity/step/task to rebuild the model on the worker, so it must be deterministic for a given `(model_id, deps)` and must not perform external I/O — carry credentials and registry data on `deps` instead.

---
title: Annotations
description: "Tell the model about a user's reactions and replies to spans of its earlier messages, with a Pydantic AI capability."
---

# Annotations

Let a person react or reply to a span of an earlier assistant message. The model gets the span quoted as data with a note saying what they did. The annotated message is never edited.

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

## Usage

```bash
pip/uv-add pydantic-ai-harness
```

```python
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai_harness import Annotations
from pydantic_ai_harness.annotations import Annotation, build_annotation_parts

agent = Agent('{{ anthropic:large }}', capabilities=[Annotations()])

history: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart('How should we ship the migration?')]),
    ModelResponse(parts=[TextPart('Add the new column behind a flag, then drop the old one.')]),
]
parts = build_annotation_parts(
    [
        Annotation(id='q1', quote='behind a flag', reaction='thumbs_up'),
        Annotation(id='q2', quote='drop the old one', reply='Do that in a follow-up.'),
    ],
    history=history,
)
result = agent.run_sync(message_history=[*history, ModelRequest(parts=[UserPromptPart('Go ahead.'), *parts])])
```

## Delivery

Give `Annotations` a `pending` function that reads the annotations your application is holding. Before each model request the capability checks each quote, then adds the parts to that request: the running turn's next one while the agent works, and the next run's first otherwise. It never causes a request of its own.

```python
from pydantic_ai import Agent, RunContext
from pydantic_ai_harness import Annotations
from pydantic_ai_harness.annotations import Annotation

store: dict[str, Annotation] = {}


async def pending(ctx: RunContext[None]) -> list[Annotation]:
    return list(store.values())


agent = Agent('{{ anthropic:large }}', capabilities=[Annotations(pending=pending)])
```

Your application keeps the pending store, so an annotation survives the process. Drop a record once the history you saved holds a `QuotePart` with its `id`. If the process dies before the history is saved, the record is still pending and is delivered again; if it dies after, the capability sees the `id` in the history and doesn't resend it. Ids must be unique within a conversation. An annotation whose quote can't be verified is skipped with a `UserWarning` and stays pending.

`pending` isn't supported with durable execution, which wouldn't record the read.

To deliver some other way, `build_annotation_parts` returns the same parts: pass them to `ctx.enqueue` or put them in a `ModelRequest`. Build them with `mid_turn=True` while a run is working.

## What the model sees

Each quote is framed as data in `<pyai:data kind="annotations.quote">`. A note in the application's voice says that the user selected it, that it came from one of the model's own messages, and, with `mid_turn=True`, that it reached the model while it was working. `Annotations` adds instructions saying that a reaction is light feedback and is never approval for a gated action.

## Verification

A quote has to occur verbatim in a `TextPart` of a `ModelResponse` in the `history` you pass, or `build_annotation_parts` raises `UserError`. So an annotation can't quote text that isn't in that history as the model's. After compaction, pass a history that still holds the original text. `Annotation.target` is stored for your UI and is never sent or trusted.

## Limits

A reply steers the run like any user message, into any tool that doesn't require approval. A reaction is an instruction to the model, not an enforced check, so it doesn't count as approval. Verification proves that the history you pass says the model wrote the quote. With client-held history, such as through a UI adapter, the client can supply an assistant `TextPart` and then quote it.

UI adapters keep capability parts on the server, so a client-held history doesn't bring a `QuotePart` back: later turns don't show the model the quote, and a record your store still holds is delivered again. Keep the history on the server.

See the [source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/annotations/).

## Telemetry

`Annotations` emits no spans, events, or callbacks. It adds static instructions, calls `pending` before each model request, and the delivered parts appear in the `chat` span.

## API reference

::: pydantic_ai_harness.Annotations

::: pydantic_ai_harness.annotations.build_annotation_parts

::: pydantic_ai_harness.annotations.Annotation

::: pydantic_ai_harness.annotations.QuotePart

::: pydantic_ai_harness.annotations.QuoteTarget

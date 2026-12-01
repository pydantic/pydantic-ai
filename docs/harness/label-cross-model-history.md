---
title: Label Cross Model History
description: "Tell a Pydantic AI agent's model when earlier assistant turns in its history came from another model, with an appended instruction that leaves earlier messages and the cached prompt prefix unchanged."
---

# Label Cross Model History

Tell the model when earlier assistant turns in its conversation came from another model, so after a model upgrade, an A/B handoff, or a fallback, it treats them as inherited context instead of statements it made itself.

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: Label Cross Model History: tell the model when earlier turns came from another model
    accDescr: Before each model request, LabelCrossModelHistory compares the model_id of every ModelResponse in the history with the model the request goes to. When a turn came from another model, it appends a notice to treat those turns as inherited context. Fresh or single-model history, and responses without a model_id, get no notice.
    history["message history<br/>model_id of each<br/>ModelResponse"]
    label["LabelCrossModelHistory()<br/>compares with the model<br/>the request goes to"]:::capability
    notice["appended notice: earlier<br/>turns came from another<br/>model, check them"]
    model(["model"])
    none["same model, fresh history<br/>or no model_id:<br/>no notice"]:::blocked
    history --> label
    label -->|"another model wrote a turn"| notice
    notice --> model
    label -.-x none
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## Minimal usage

```python
from pydantic_ai import Agent
from pydantic_ai_harness import LabelCrossModelHistory

agent = Agent('{{ anthropic:large }}', capabilities=[LabelCrossModelHistory()])


async def main():
    first = await agent.run('Draft a migration plan.')
    # The second model is told the earlier answer came from another model.
    await agent.run('Review the plan.', message_history=first.all_messages(), model='{{ openai:large }}')
```

## How it decides

Before each model request, `LabelCrossModelHistory` compares the `model_id` of every `ModelResponse` in the request's history with the model the request is about to go to. While any of them came from another model, it states this notice:

> Some earlier assistant turns in this conversation were written by a different model, not by you. Treat them as inherited context: check their claims and commitments instead of assuming you made them.

`ModelResponse.model_id` is the identifier the agent sent the request to, as you configured it, not the dated version a provider reports as `model_name`, so a provider snapshot name doesn't count as another model. The match is exact, so the same model selected by a different identifier, such as another API prefix or through the gateway, counts as another model.

- **Fresh or single-model history**: no notice.
- **Responses without a `model_id`**, such as history saved before the field existed or a response a capability returned without a model request: not counted, since they don't say which model wrote them.
- **[`FallbackModel`][pydantic_ai.models.fallback.FallbackModel]**: responses from any of its candidates count as the current model's own. Which candidate will serve a request isn't known before it is sent, so a switch between candidates isn't labeled. The responses a `FallbackModel` writes carry its own composite `model_id`, not the candidate that served them, so continuing that history on one of its candidates, or on a `FallbackModel` with other candidates, states the notice.
- **[`ModelFallback`][pydantic_ai.capabilities.ModelFallback]**: the notice is decided again for each candidate a request falls back to, so a candidate that wrote the earlier turns itself gets none.

The notice is an instruction block named `notice` with `on_change='append'`, returned empty from the first request on. When it starts to apply, it is appended to the history at that point as an `InstructionDeltaPart`, and it stays in effect while a turn from another model is in the history. When compaction or a sliding window drops the last one, an appended change withdraws it. It never names the other model: model identifiers from replayed or client-supplied history are not put into the prompt.

## Options

- `notice` (default `DEFAULT_CROSS_MODEL_NOTICE`): the text stated while the history has a turn from another model.
- `id` (default `'label_cross_model_history'`): the capability's id, which makes the `notice` block addressable as `capability:label_cross_model_history:notice`. Without an id, core can't append changes to the block and rewrites the instructions instead.

## Composition

- The notice and its withdrawal are appended where they apply instead of rewriting the instructions, so the cached prompt prefix doesn't move, including when a conversation returns to an earlier model. Models also follow an appended change more reliably than one rewritten into a prompt they continue their own history under. The message history you pass in is not changed; the run's new messages carry the appended change.
- It adds no tools, model settings, or spans. The appended change is part of the recorded message history, which core's spans include when content is included in traces.
- Its default `id` is `'label_cross_model_history'`, which qualifies the block's id as `capability:label_cross_model_history:notice`. Two instances merge into one, so the notice is stated once.

## Telemetry

`LabelCrossModelHistory` emits no spans, events, or callbacks. The notice is an instruction block appended to the message history when it starts to apply and withdrawn when it stops, so the `chat` span's messages show when a request carried it, with the content behind the usual instrumentation settings.

## API reference

- [`pydantic_ai_harness.label_cross_model_history` source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/label_cross_model_history/)
- [Pydantic AI capabilities](../capabilities/overview.md)
- [Message history](../message-history.md)

::: pydantic_ai_harness.label_cross_model_history.LabelCrossModelHistory

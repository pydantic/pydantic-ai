---
description: "Incrementally persist conversation messages to a ConversationStore during Pydantic AI agent runs so progress survives failures, cancellations, and crashes."
---

# Conversation Persistence

[`ConversationPersistence`][pydantic_ai.capabilities.ConversationPersistence] is a [capability](overview.md) that incrementally persists a run's [`Conversation`][pydantic_ai.conversation.Conversation] to a [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] as the run progresses, instead of saving only after the run finishes.

Saving once at the end of a run works well for short single-step turns, but a long multi-tool run can lose intermediate messages if the process crashes, times out, or fails partway through. `ConversationPersistence` saves each finalized message at stable boundaries and advances the run's [`revision`][pydantic_ai.conversation.Conversation.revision] and stored-message watermark automatically, so successive writes append only newer messages without duplicates or [`ConversationConflict`][pydantic_ai.conversation_store.ConversationConflict]:

```python {title="conversation_persistence.py"}
from pydantic_ai import Agent, Conversation
from pydantic_ai.capabilities import ConversationPersistence
from pydantic_ai.conversation_store import InMemoryConversationStore

store = InMemoryConversationStore()
agent = Agent(
    '{{ openai:medium }}',
    instructions='Be a helpful assistant.',
    capabilities=[ConversationPersistence(store)],
)


async def main():
    conversation = await store.load('support-42') or Conversation(conversation_id='support-42')
    result = await agent.run('Tell me a joke.', conversation=conversation)
    loaded = await store.load('support-42')
    assert loaded is not None
    assert loaded.messages == result.all_messages()
```

## Persistence boundaries

By default, `ConversationPersistence` writes at four points in the run lifecycle:

1. **Before each model request** (`persist_before_model_request=True`): persists the finalized [`ModelRequest`][pydantic_ai.messages.ModelRequest] (the user prompt or the previous step's tool returns) on the step's first attempt before model inference begins. If the request is already stored, no write is made.
2. **After each model request** (`persist_after_model_request=True`): persists the accepted [`ModelResponse`][pydantic_ai.messages.ModelResponse] (text output or tool calls) before tool execution begins.
3. **At the end of the run**: persists any remaining messages (such as streamed responses, output-tool returns, or queued messages), final [`usage`][pydantic_ai.conversation.Conversation.usage], and [`deferred_tool_requests`][pydantic_ai.conversation.Conversation.deferred_tool_requests]. If the last in-run save already captured the final state, no extra write is issued.
4. **On errors or cancellations** (`persist_on_error=True`): persists the interrupted conversation as far as it got, shielded against task cancellation, before re-raising the error.

Each boundary can be toggled independently:

```python {title="conversation_persistence_options.py"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import ConversationPersistence
from pydantic_ai.conversation_store import InMemoryConversationStore

store = InMemoryConversationStore()
agent = Agent(
    '{{ openai:medium }}',
    capabilities=[
        ConversationPersistence(
            store,
            persist_before_model_request=False,  # (1)!
            persist_after_model_request=True,
            persist_on_error=True,
        )
    ],
)
```

1. Skip the pre-model write and persist after each accepted model response (and at run end or on error). Set both `persist_before_model_request=False` and `persist_after_model_request=False` to auto-save only at run end and on error.

## Scoping conversations

Pass `scope=` to record which owner (such as a user or tenant ID) the conversation belongs to. `scope` accepts either a static string or a sync/async callable receiving [`RunContext`][pydantic_ai.tools.RunContext], resolved once per run:

```python {title="conversation_persistence_scope.py"}
from dataclasses import dataclass

from pydantic_ai import Agent, Conversation
from pydantic_ai.capabilities import ConversationPersistence
from pydantic_ai.conversation_store import InMemoryConversationStore


@dataclass
class Deps:
    user_id: str


store = InMemoryConversationStore()
agent = Agent(
    '{{ openai:medium }}',
    deps_type=Deps,
    capabilities=[
        ConversationPersistence(store, scope=lambda ctx: ctx.deps.user_id),
    ],
)


async def main():
    deps = Deps(user_id='alice')
    conversation = await store.load('chat-1', scope=deps.user_id) or Conversation(conversation_id='chat-1')
    await agent.run('Hello!', deps=deps, conversation=conversation)
    assert await store.load('chat-1', scope='alice') is not None
    assert await store.load('chat-1', scope='bob') is None
```

## Error handling and conflicts

Storage errors — including [`ConversationConflict`][pydantic_ai.conversation_store.ConversationConflict] when another writer modified the same conversation concurrently — propagate immediately rather than being swallowed. The run stops instead of continuing on stale state, and `on_run_error` does not retry a failed save.

When running with [durable execution](../durable_execution/overview.md), each save executes inside a `@durable_operation('save_conversation')` step or activity so workflow replay reuses the recorded revision instead of writing again.

## Continuing across turns

Because `ConversationPersistence` updates the run's revision as it saves, `result.conversation` (and `error.conversation` or [`capture_run_conversation`][pydantic_ai.agent.capture_run_conversation]) always carries the latest stored revision. Pass `conversation=result.conversation` — or reload from the store with `await store.load(conversation_id)` — on the next turn. Passing only `message_history=` drops the revision and causes [`ConversationStore.save`][pydantic_ai.conversation_store.ConversationStore.save] to raise `ConversationConflict` on an existing conversation ID.

## Manual mid-run saves with `Agent.iter`

If you drive the loop yourself with [`Agent.iter`][pydantic_ai.agent.Agent.iter] instead of attaching `ConversationPersistence`, pass the live [`AgentRun`][pydantic_ai.run.AgentRun] directly to [`ConversationStore.save`][pydantic_ai.conversation_store.ConversationStore.save]:

```python {title="conversation_persistence_iter.py"}
from pydantic_ai import Agent, Conversation
from pydantic_ai.conversation_store import InMemoryConversationStore

store = InMemoryConversationStore()
agent = Agent('{{ openai:medium }}')


async def main():
    conversation = Conversation(conversation_id='iter-1')
    async with agent.iter('Tell me a joke.', conversation=conversation) as agent_run:
        async for node in agent_run:
            if Agent.is_call_tools_node(node):
                await store.save(agent_run)  # (1)!
        await store.save(agent_run)
```

1. Passing `agent_run` saves its current [`conversation`][pydantic_ai.run.AgentRun.conversation] and advances the run's internal revision and stored-message watermark so subsequent saves append only newer messages without conflicting.

See [Persistence](../persistence.md#using-a-conversation-store) for how `ConversationStore`, [`StepPersistence`](https://pydantic.dev/docs/ai/harness/step-persistence/), and [durable execution](../durable_execution/overview.md) fit together.

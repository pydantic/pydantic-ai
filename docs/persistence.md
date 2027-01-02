---
description: "Choose how to persist Pydantic AI conversations: store a `Conversation` in your database, use the Harness for persistence and memory, or use durable execution."
---

# Persistence

A production agent serves each conversation across many requests, processes and restarts, so its state has to live somewhere other than the process.

"Persistence", "memory", "sessions": several different problems go by those names, and they have different answers. Start here:

| You want to… | Use | Where it lives |
|---|---|---|
| Save a conversation and pick it up later — a chat thread, a support ticket, an assistant that remembers yesterday | [Store its `Conversation`](#storing-a-conversation-yourself) in a column of your own database | Core |
| The same, with each message stored once, conflicting saves caught, and forking built in | A [`ConversationStore`](#using-a-conversation-store): SQLite, PostgreSQL and MongoDB backends [ship in Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/conversation-store/), or implement one on your own database | Core |
| A log of what each run did, a ledger of its tool side effects, and snapshots to recover a run from; not for storing sessions | [`StepPersistence`](https://pydantic.dev/docs/ai/harness/step-persistence/) | [Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/) |
| The agent to remember what it learned about someone *across* conversations, not just within one | [`Memory`](https://pydantic.dev/docs/ai/harness/memory/) | [Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/) |
| A run to survive the process dying mid-tool-call, replaying its completed steps and retrying the one in flight | [Durable execution](durable_execution/overview.md) | Core |

For checkpoint-style persistence, [`StepPersistence`](https://pydantic.dev/docs/ai/harness/step-persistence/) saves a message-history snapshot at each settled tool-call boundary of a run, so you can continue the run later or fork it from a saved snapshot; to resume a run that crashed partway through a step, use [durable execution](durable_execution/overview.md).

The first two rows are also the answer to "how do I give my agent memory?" for most of what people mean by it: an agent's memory of the conversation it is having *is* its message history. There is no separate memory system to add for that — storing the history and passing it back is the whole mechanism. Memory becomes [its own thing](#remembering-across-conversations) only once it has to outlive the thread.

The rows compose: a durable engine keeps one run alive, `StepPersistence` records what each run did, a stored conversation is what you hand to the next run, and `Memory` is what's left when the thread is over. Reaching for a durable engine because you wanted to store a chat thread is the common mistake — a `jsonb` column is enough for that.

## Storing a conversation yourself

Pydantic AI is deliberately unopinionated about your database. It gives you a full-fidelity serialization boundary and leaves the schema to you, because teams' choices here vary more than the framework can usefully guess: which table the history hangs off, which tenant column it needs, how long you keep it.

The thing to store is a [`Conversation`][pydantic_ai.conversation.Conversation]. Every run hands you one as [`result.conversation`][pydantic_ai.agent.AgentRunResult.conversation], and every run takes one back as `conversation=`. It holds the messages and what lives outside them: the running [`usage`][pydantic_ai.conversation.Conversation.usage], the [`conversation_id`][pydantic_ai.conversation.Conversation.conversation_id] to key it by, and any [deferred tool requests](deferred-tools.md#pausing-a-conversation) the last run paused on. Store it as a field on a Pydantic model of your own, or on its own with [`ConversationTypeAdapter`][pydantic_ai.conversation.ConversationTypeAdapter]:

```python {title="storing_a_conversation.py"}
from pydantic_ai import Agent, ConversationTypeAdapter

agent = Agent('{{ openai:medium }}', instructions='Be a helpful assistant.')

result = agent.run_sync('Tell me a joke.')
stored = ConversationTypeAdapter.dump_json(result.conversation)  # (1)!

conversation = ConversationTypeAdapter.validate_json(stored)
result = agent.run_sync('Explain?', conversation=conversation)
print(result.usage.requests)  # (2)!
#> 2
```

1. JSON bytes for a `jsonb` column or equivalent, keyed by `result.conversation_id`.
2. The second run counts on from the first, so a [`UsageLimits`][pydantic_ai.usage.UsageLimits] budget covers the whole conversation rather than each run. Each run adds only what the provider billed during it, so this stays the conversation's true total when a run resumes a turn an earlier run left suspended. To cap each run instead, see [Limiting each turn of a conversation](agent.md#limiting-each-turn-of-a-conversation).

It round-trips with the same fidelity as the message history's own [`ModelMessagesTypeAdapter`](message-history.md#storing-and-loading-messages-to-json), including fields that are never sent to the model, like a part's application-only `metadata`. Because that field is typed `Any`, values with no JSON form are normalized on the way through: a `tuple` reloads as a `list`, a `datetime` as its ISO string, and raw `bytes` as their base64 string. The ["What survives a round-trip"](message-history.md#storing-and-loading-messages-to-json) note covers the edges. No schema migration is needed when Pydantic AI adds a message part, because a conversation serialized by an older version still deserializes.

Rewriting the whole conversation on every turn keeps the code simple, but makes each write as large as the conversation so far. To keep writes proportional to the turn, store the messages in a table of their own, appending each run's [`new_messages()`][pydantic_ai.agent.AgentRunResult.new_messages] with `ModelMessagesTypeAdapter`, and keep the rest of the conversation beside them: its `usage`, its `conversation_id`, and its `deferred_tool_requests`, which a paused conversation can't be resumed without. Reassemble it as `Conversation(messages=..., usage=..., conversation_id=..., deferred_tool_requests=...)` to continue. [Persisting sessions](message-history.md#persisting-sessions) walks through both. A [`ConversationStore`](#using-a-conversation-store) does this for you.

To keep a finished run's output alongside its conversation, store the [`AgentRunResult`][pydantic_ai.agent.AgentRunResult] itself: see [Storing complete run results](message-history.md#storing-complete-run-results).

### Storing a history a chat UI sent you

A frontend on [Vercel AI](ui/vercel-ai.md) or [AG-UI](ui/ag-ui.md) keeps a message list of its own, and the adapter that serves it converts in both directions without a request in hand: [`load_messages`][pydantic_ai.ui.UIAdapter.load_messages] turns the protocol's messages into [`ModelMessage`][pydantic_ai.messages.ModelMessage]s, and [`dump_messages`][pydantic_ai.ui.UIAdapter.dump_messages] turns them back.

```python {title="storing_ui_history.py"}
from pydantic_ai.ui.vercel_ai import VercelAIAdapter
from pydantic_ai.ui.vercel_ai.request_types import TextUIPart, UIMessage

sent_by_the_browser = [
    UIMessage(id='1', role='user', parts=[TextUIPart(text='Tell me a joke.')])
]

history = VercelAIAdapter.load_messages(sent_by_the_browser)  # (1)!
for_the_browser = VercelAIAdapter.dump_messages(history)  # (2)!
```

1. What the browser sent, as a history an agent can run against, and the shape to store. `load_messages` doesn't sanitize it, so [sanitize](message-history.md#loading-untrusted-history) it before you store it.
2. What the browser gets back, converted at the edge rather than on the way into the database.

Store the Pydantic AI side and convert at the edge, rather than storing the protocol's shape. The wire formats have no place for everything a history carries — what each one keeps and drops is spelled out under [Vercel AI message metadata](ui/vercel-ai.md#message-metadata) and [AG-UI preserving files across round-trips](ui/ag-ui.md#preserving-files-across-round-trips) — and the fields they drop are the ones the next model request needs.

!!! note "Client-supplied history is not trusted state"
    If the history you load came from a browser, sanitize it before passing it to an agent. See [Loading untrusted history](message-history.md#loading-untrusted-history) and the [trust boundary](message-history.md#trust-boundary-for-client-supplied-history). `load_messages` doesn't sanitize, so sanitize what a client sent when it arrives, before you store it: saving it in your own database doesn't make it trusted, since what matters is who wrote it. Don't sanitize history your own agent runs produced and you kept on the server: pass it as it is. [`sanitize_messages`][pydantic_ai.messages.sanitize_messages] drops every [capability part](capabilities/custom.md#capability-parts), [state](capabilities/custom.md#state) included, at any `max_authority`, even `'operator'`.

### Why a conversation rather than its messages

Messages carry more than they look like they do: [`run_id` and `conversation_id`](message-history.md#correlating-runs-with-run_id-and-conversation_id) are stamped onto each one, so a history reloaded from storage stays correlated in [Logfire](logfire.md) with no bookkeeping of your own.

What they can't carry is why the [`Conversation`][pydantic_ai.conversation.Conversation] exists. Its [`usage`][pydantic_ai.conversation.Conversation.usage] is the conversation's running total, including [`tool_calls`][pydantic_ai.usage.RunUsage.tool_calls], which no message records; continue from the messages alone and every turn's [`UsageLimits`][pydantic_ai.usage.UsageLimits] budget starts over from zero. And a run that [paused for deferred tools](deferred-tools.md#pausing-a-conversation) leaves calls that the messages show as unanswered without saying which need approval and which an external result, or what metadata they were deferred with. The conversation carries both. Carrying usage changes nothing about what your traces show: each run's span reports that run's own tokens either way, so a conversation's spend is the sum of its runs.

Nor does a history reach past its own conversation. Replaying yesterday's threads to give an agent that continuity works until it doesn't: the prompt grows without bound, every request pays for it, and [compaction](capabilities/compaction.md) drops the parts you were counting on. [Remembering across conversations](#remembering-across-conversations) is a different mechanism.

## Using a conversation store

A [`ConversationStore`][pydantic_ai.conversation_store.ConversationStore] keeps conversations for you, as a log in which each message is stored once: saving a continued conversation appends only its new messages, and a [`fork`][pydantic_ai.conversation_store.ConversationStore.fork] shares the history it keeps instead of copying it. [`load`][pydantic_ai.conversation_store.ConversationStore.load] and [`save`][pydantic_ai.conversation_store.ConversationStore.save] around each run:

```python {title="conversation_store.py"}
from pydantic_ai import Agent, Conversation
from pydantic_ai.conversation_store import ConversationStore, InMemoryConversationStore

agent = Agent('{{ openai:medium }}', instructions='Be a helpful assistant.')


async def chat(store: ConversationStore, conversation_id: str, prompt: str) -> str:
    conversation = await store.load(conversation_id) or Conversation(conversation_id=conversation_id)
    result = await agent.run(prompt, conversation=conversation)
    await store.save(result)
    return result.output


async def main():
    store = InMemoryConversationStore()
    await chat(store, 'support-42', 'Tell me a joke.')
    print(await chat(store, 'support-42', 'Explain?'))
    #> This is an excellent joke invented by Samuel Colvin, it needs no explanation.
```

Each save is checked against the conversation's [`revision`][pydantic_ai.conversation.Conversation.revision], which `load` sets and a run carries through to its result. If someone else saved the conversation in between, or a new conversation reuses a stored one's ID, `save` raises [`ConversationConflict`][pydantic_ai.conversation_store.ConversationConflict] instead of overwriting it. Load the conversation again and decide what to do: the conflict doesn't undo the model requests or tool calls the run already made, so run the turn again only if repeating them is safe. For a run whose tool calls must happen exactly once, see [durable execution](durable_execution/overview.md). `save` takes a run's result, as above, or a [`Conversation`][pydantic_ai.conversation.Conversation], and advances its revision, so `result.conversation` can be continued or saved again afterwards.

A run that fails can still be stored, so the user can see what it did before it stopped. An [`AgentRunError`][pydantic_ai.exceptions.AgentRunError], like [`UsageLimitExceeded`][pydantic_ai.exceptions.UsageLimitExceeded] or a model API error, carries the run's conversation as far as it got as its [`conversation`][pydantic_ai.exceptions.AgentRunError.conversation], including a response cut short with `state='interrupted'`, so `await store.save(error.conversation)` appends the failed turn. It's set once the error leaves the `run`, `iter` or `run_stream` call or block, so catch it outside the `async with`. For any other exception, including one a tool's own code raises and the [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup] raised when every fallback model fails, wrap the run in [`capture_run_conversation`][pydantic_ai.agent.capture_run_conversation]. In a [Temporal](harness/temporal.md) workflow, the error a client gets from the workflow keeps only the error's type and message, without its `conversation`: catch the error inside the workflow and save `error.conversation` through an activity, as you would a successful run's.

Pass `scope=` to `save` to record whose conversation it is, such as a user ID, and [`list_conversations`][pydantic_ai.conversation_store.ConversationStore.list_conversations] by it, most recently saved first, with `limit=` for the newest few. Pass the same `scope=` to `load` and the other methods that read or change a conversation, to keep it to its owner: one saved with another scope is treated as one the store doesn't have, so a guessed `conversation_id` doesn't reach it.

[`fork`][pydantic_ai.conversation_store.ConversationStore.fork] checks the owner too: its `scope=` is the scope of the new conversation, and it only forks a conversation saved with that same scope. To copy a conversation into another owner's scope, pass the original owner's scope as `source_scope=`, or `source_scope=None` to fork one saved with any scope:

```python {title="conversation_store_fork.py"}
from pydantic_ai import Conversation
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequest


async def main():
    store = InMemoryConversationStore()
    conversation = Conversation(conversation_id='support-42', messages=[ModelRequest.user_text_prompt('Hello!')])
    await store.save(conversation, scope='alice')

    fork = await store.fork('support-42', scope='alice')
    print(len(fork.messages))
    #> 1
    try:
        await store.fork('support-42', scope='bob')
    except UserError as e:
        print(e)
        #> Conversation 'support-42' is not in the store.

    shared = await store.fork('support-42', scope='bob', source_scope='alice')
    print(len(shared.messages))
    #> 1
```

To move an existing conversation to another scope (such as moving a thread into a shared channel or another user's scope), call [`move`][pydantic_ai.conversation_store.ConversationStore.move] with both its current `source_scope=` and its new `scope=`. Unlike `fork`, `source_scope=None` matches only unscoped conversations rather than any scope, and `scope=None` clears the scope. Moving advances the conversation's revision so any [`Conversation`][pydantic_ai.conversation.Conversation] the app was holding is now stale and will conflict under either scope; reload it with `load(conversation_id, scope=<new scope>)` before the next run. Moving changes only that conversation's record, so any fork created before the move keeps its own scope and shared history prefix. Move conversations between runs (so an in-progress run's final `save` doesn't conflict), and always derive both scopes from your application's authenticated session or authorization policy rather than untrusted request input:

```python {title="conversation_store_move.py"}
from pydantic_ai import Conversation
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequest


async def main():
    store = InMemoryConversationStore()
    conversation = Conversation(conversation_id='support-42', messages=[ModelRequest.user_text_prompt('Hello!')])
    await store.save(conversation, scope='alice')

    moved = await store.move('support-42', source_scope='alice', scope='shared:support-42')
    print(moved.scope)
    #> shared:support-42
    try:
        await store.move('support-42', source_scope='alice', scope='bob')
    except UserError as e:
        print(e)
        #> Conversation 'support-42' is not in the store.
```

A conversation's record also has a [`title`][pydantic_ai.conversation_store.ConversationRecord.title], for a list of conversations to show, and [`metadata`][pydantic_ai.conversation_store.ConversationRecord.metadata] for anything else the app keeps about it. Set them with [`update`][pydantic_ai.conversation_store.ConversationStore.update]. An update doesn't change the conversation's revision, so it never makes the next save conflict, and a save never undoes it. `metadata` is replaced whole, and of two updates at once the last one written wins, so keep a value that several writers change at once in a field of its own.

An agent that titles a conversation after its first turn passes `expected_title=None`, so the title is written only while the conversation has none, and a title the user set is never replaced:

```python {test="skip - fragment: awaits at the top level, inside your own handler" lint="skip"}
try:
    await store.update(conversation_id, title=title, expected_title=None)
except ConversationConflict:
    pass  # It has a title already, so keep it.
```

The stored conversation only ever grows. `load` records where the stored messages end, as the conversation's [`new_message_index`][pydantic_ai.conversation.Conversation.new_message_index], and a run carries it to its result, so `save` appends just the messages the run added. That holds when a capability trims or rewrites the history, like [`ProcessHistory`][pydantic_ai.capabilities.ProcessHistory] keeping the last few turns, even when it drops messages the run itself added, say between tool calls: the model sees the trimmed history, which is also what the result's [`all_messages()`][pydantic_ai.agent.AgentRunResult.all_messages] returns, while its [`conversation`][pydantic_ai.agent.AgentRunResult.conversation] holds the whole one, so the store keeps every message and the capability trims again on the next run. A message the capability put in the history, like a summary of the messages it dropped, is kept too, right after them, or after the messages the run was given if it summarized some of those, since the store only adds after what it has. That full history is also what a conversation carried into the next run holds, so a capability that compacts the history, say by having a model summarize it, compacts the full history again on that run. The store also keeps the whole conversation for a run that only needs the recent turns: `load(conversation_id, limit=20)` loads the last 20 messages, and saving the result appends to the whole conversation. A message you add to the end of a loaded conversation before a run, like a user's new turn, is saved with what the run added.

To regenerate a reply or edit an earlier turn, [`branch`][pydantic_ai.conversation_store.ConversationStore.branch] the conversation from the message before it, then run and save as usual: the new turn goes on the branch. The history it left stays stored, listed in its record's [`branches`][pydantic_ai.conversation_store.ConversationRecord.branches], so the conversation can branch back to it with `from_entry=`. A branch that was waiting on [deferred tool calls](deferred-tools.md) when the conversation left it waits on them again once it's back. To explore from a point without moving the conversation, say to try several approaches side by side, [`fork`][pydantic_ai.conversation_store.ConversationStore.fork] a new conversation from it for each, sharing the history instead of copying it.

Each stored message is a [`ConversationEntry`][pydantic_ai.conversation_store.ConversationEntry] with an [`id`][pydantic_ai.conversation_store.ConversationEntry.id] of its own, which is what to tie a rating or a billing row to. `save` returns the entries it stored, and [`load_entries`][pydantic_ai.conversation_store.ConversationStore.load_entries] loads a conversation's history with them.

[`InMemoryConversationStore`][pydantic_ai.conversation_store.InMemoryConversationStore] is for tests and examples. For SQLite, PostgreSQL or MongoDB, use the [stores from Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/conversation-store/). For any other database, subclass `ConversationStore`: it implements the loading, saving and forking on five storage primitives, so a backend only reads and writes records and entries. To support [`update`][pydantic_ai.conversation_store.ConversationStore.update], a backend also implements [`write_details`][pydantic_ai.conversation_store.ConversationStore.write_details], writing only the keys in the [`ConversationDetails`][pydantic_ai.conversation_store.ConversationDetails] it is passed, and only while the stored record has the `expected` values, in one step. It also keeps the stored `title` and `metadata` when `write_record` replaces a record, and updates any stored or indexed `scope` column whenever `write_record` changes `record.scope` so [`move`][pydantic_ai.conversation_store.ConversationStore.move] takes effect immediately in `read_records` and search indexes.

To have a [UI adapter](ui/overview.md#saving-to-a-conversation-store) load and save each chat request's conversation through a store, pass it as `conversation_store`. The client is sent a [`UserError`][pydantic_ai.exceptions.UserError] your store raises as is, so keep queries, hostnames and credentials out of it: for any other exception, the adapter warns on the server and sends a generic message.

## Recording what each run did

To store sessions, use a [`ConversationStore`](#using-a-conversation-store), or [store the `Conversation`](#storing-a-conversation-yourself) yourself. [`StepPersistence`](https://pydantic.dev/docs/ai/harness/step-persistence/) from Pydantic AI Harness remains supported, but it is for recovering runs rather than storing sessions: its snapshots hold the messages only, not the usage and pending deferred tool requests a `Conversation` carries. If you stored sessions with it, [Moving sessions to a `ConversationStore`](https://pydantic.dev/docs/ai/harness/step-persistence/#moving-sessions-to-a-conversationstore) copies each conversation into a store.

What it adds is a record of each run: an append-only event log of what the agent did at each boundary, continuable snapshots you can resume or fork a run from, and a tool-effect ledger that records whether each tool call started, returned or raised. After a crash, a call that never finished has an unknown outcome, and one that raised may still have had its effect, so check the external system before running it again.

[`ConversationSearch`](https://pydantic.dev/docs/ai/harness/conversation-search/) builds on storage without storing anything of its own: it ranks the history saved in a `ConversationStore`, through a [`ConversationStoreHistorySource`](harness/conversation-search.md#conversation-store), and gives the model a tool to pull earlier turns back into context on demand. For runs recorded with `StepPersistence`, a `SnapshotHistorySource` over the same store instance searches those instead, including turns [compaction](capabilities/compaction.md) dropped.

[`WorkLog`](https://pydantic.dev/docs/ai/harness/work-log/) keeps a store of its own, keyed by `conversation_id`: each tool call with its full result, including calls made inside Code Mode, and the model's replies, in memory, in one file per conversation, or in the run's workspace. The model searches and reads it with its own tools, so after compaction clears a result from context it can read the result back instead of running the tool again.

## Remembering across conversations

Everything above is scoped to a conversation. What an agent knows about someone *between* conversations — their preferences, a decision from last week, a correction they shouldn't have to repeat — has a different key and a different lifetime.

[`Memory`](https://pydantic.dev/docs/ai/harness/memory/) is the capability for that. It gives the agent a notebook of Markdown files that it writes, reads, and searches through its own tools, and puts a bounded excerpt in each request rather than the whole notebook. It is keyed by a namespace you resolve from your [dependencies](dependencies.md) — usually a user or tenant ID — rather than by `conversation_id`, which is exactly what lets it outlive the thread. Its stores are the durable ones: a file directory, SQLite, PostgreSQL, or one you implement against your own database.

It stays a capability of its own, with a store of its own, rather than something `StepPersistence` writes: a versioned notebook and an append-only run log have little in common. But the two take the same database, so keeping an agent's notes next to its conversations is one connection and one thing to back up.

Anthropic exposes a memory tool on its own side of the API: [`MemoryTool`](native-tools.md#memory-tool) has the model drive a directory of memory files through a tool contract the provider defines, with the storage behind it still yours to supply.

!!! note "Memory is content the model wrote"
    Notes an agent left for itself re-enter later prompts, and a note can be mistaken or planted by whoever the agent was talking to. `Memory` injects them as user-role content rather than as instructions, which lowers their authority, but that is not a hard prompt-injection boundary. The capability's [security and provenance notes](https://pydantic.dev/docs/ai/harness/memory/#security-and-provenance) cover what it does and doesn't guarantee.

## Letting a provider hold it

Some providers keep conversation state on their side and reconstruct earlier turns from it, so each request carries only what is new — on the OpenAI Responses API that is [`openai_conversation_id`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_conversation_id], covered under [durable conversations](models/openai.md#using-durable-conversations).

Weigh it against a store of your own: it is one provider's feature, OpenAI documents that earlier input tokens in a chain are still billed, and it is unavailable to organizations with Zero Data Retention enabled.

## What isn't here

Nothing here snapshots state in the middle of a step, so there is no "rewind to step 4 of a half-finished run and replay from there" inside a single run. Snapshots are taken at settled tool-call boundaries within a run, not mid-node. For a run that must survive a crash *while it is executing*, that is what [durable execution](durable_execution/overview.md) is for.

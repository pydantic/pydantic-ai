---
title: Peers
description: "Let an agent discover and message other agent sessions without controlling their runs."
---

# Peers

Let an agent discover and message other agent sessions without controlling their runs. Use [Peers][pydantic_ai_harness.peers.Peers] when separately owned sessions need to exchange context, rather than delegate work to a child agent.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/peers/)

```mermaid
flowchart TB
    accTitle: Peers: discover and message another agent session
    accDescr: The sender model calls list_peers and send_message on its Peers capability. Both sender and recipient get a PeerEndpoint for their address from a shared PeerNetwork. The network delivers or queues the message into the recipient mailbox, or refuses it if the mailbox is not accepting, full, unauthorized, or oversized. The recipient Peers capability reads keyed batches around model requests, passes each message as a PeerMessagePart, and acknowledges messages after the model request succeeds.
    sender(["sender model"])
    sender_peers["Peers(network)<br/>list_peers, send_message"]:::capability
    network["PeerNetwork<br/>endpoint(address) -> PeerEndpoint"]:::external
    refused["refused<br/>not accepting, full,<br/>unauthorized, or oversized"]:::blocked
    recv_peers["Peers(network, address=...)<br/>take / acknowledge / release"]:::capability
    recipient(["recipient model"])
    sender <-->|"tool call, status"| sender_peers
    sender_peers -->|"send()"| network
    network -.-x refused
    network -->|"take() / acknowledge()"| recv_peers
    recv_peers -->|"PeerMessagePart"| recipient
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## In-process example

[InMemoryPeerNetwork][pydantic_ai_harness.peers.InMemoryPeerNetwork] connects sessions in one process. Pass it to each agent's [Peers][pydantic_ai_harness.peers.Peers] capability: each agent uses its `address` (or its `name` when `address` is omitted) on the shared network.

```python
from pydantic_ai import Agent
from pydantic_ai_harness import Peers
from pydantic_ai_harness.peers import InMemoryPeerNetwork

network = InMemoryPeerNetwork()
alice = Agent('{{ anthropic:large }}', name='alice', capabilities=[Peers(network)])
bob = Agent('{{ anthropic:large }}', name='bob', capabilities=[Peers(network)])

alice.run_sync('Use list_peers to find bob, then send_message with your findings about the migration.')
result = bob.run_sync('Review the migration findings sent by alice.')
print(result.output)
#> The migration findings look sound.
```

Static addresses are unique within an [InMemoryPeerNetwork][pydantic_ai_harness.peers.InMemoryPeerNetwork], and an agent with neither `address` nor `name` raises `UserError` when it is built. Pass `Peers(network, address='alice')` to pick a static address different from the agent's `name`.

The model gets `list_peers(query='')` and `send_message(to, text, reply_to=None)` (exported as [PEER_TOOL_NAMES][pydantic_ai_harness.peers.PEER_TOOL_NAMES]). The list shows other reachable sessions, including their handle, ID, status, `waiting_for`, `status_since`, `accepts_messages`, pending-message count, title, workspace, and branch. The optional query filters by handle, title, workspace, or branch; the list is capped at `max_listed` (default `30`). Send to a listed handle or ID. The send result says whether the message was delivered to a running peer, queued for a peer with no active run, or refused, and includes the message ID for accepted messages. `reply_to` can reference an earlier message ID; it does not wait for a reply. `send_message` runs sequentially (`sequential=True`) so per-run send limits and duplicate checks remain deterministic if the model emits multiple tool calls in one response.

`Peers` reads new messages before each model request and after a turn that would otherwise end the run:

- Messages waiting when a run starts enter its first model request.
- A message arriving mid-run can trigger an additional model request before that run ends.
- Messages are acknowledged only after the model request completes and all response hooks accept it. If the model request fails, is retried, or the process crashes mid-request, unacknowledged messages stay pending for the next run.
- When a run pauses for `DeferredToolRequests`, unread messages arriving during that turn stay pending instead of being pulled unseen.

[InMemoryPeerNetwork][pydantic_ai_harness.peers.InMemoryPeerNetwork] never starts a run: a message to an idle peer waits until the application starts that peer's next turn. Whether an incoming message wakes an idle recipient is the host network's policy.

With a sequential `InputGuardrail`, the guard checks the user prompt before queued peer messages are added, so a blocked run sends no request and leaves them pending. With `parallel=True`, the request runs alongside the guard, so peer messages can enter history even if the guard later blocks.

## One agent serving many conversations

In a server where one `Agent` serves many users or conversations concurrently, do not bind a single static address at agent construction time. Pass a per-run `address` resolver so each run gets its own scoped [PeerEndpoint][pydantic_ai_harness.peers.PeerEndpoint] from the shared [PeerNetwork][pydantic_ai_harness.peers.PeerNetwork], and pass `allow_discover` and `allow_send` callbacks to enforce tenant boundaries:

```python
from pydantic_ai import Agent
from pydantic_ai_harness import Peers
from pydantic_ai_harness.peers import InMemoryPeerNetwork


def same_tenant(sender: str, target: str) -> bool:
    return sender.split(':', 1)[0] == target.split(':', 1)[0]


network = InMemoryPeerNetwork(allow_discover=same_tenant, allow_send=same_tenant)
assistant = Agent(
    '{{ anthropic:large }}',
    deps_type=str,
    capabilities=[Peers(network, address=lambda ctx: f'{ctx.deps}:{ctx.conversation_id}')],
)
```

Without `allow_discover` and `allow_send`, every registered address on `InMemoryPeerNetwork`, `SqlitePeerNetwork`, or `LocalSocketPeerNetwork` can discover and message every other registered address. Always pass both callbacks whenever one network is shared across tenants. Because dynamic addresses are only known per run, `Peers` does not pre-register them when the agent is built. Call `await network.register(addr, ...)` to make a conversation discoverable in `list_peers` and reachable via `send_message`, or call `await network.deliver(...)` to queue host-delivered messages directly to an unregistered address.

All three built-in networks keep deduplication history (`max_pending * 4` recent acknowledged IDs per recipient) while an address is registered, holds an active run claim, or has pending messages (in process memory only on `LocalSocketPeerNetwork`). Once an unregistered address is unclaimed and has no pending messages, its mailbox and deduplication history are reclaimed (and its rows deleted on disk in `SqlitePeerNetwork`), so dynamic per-conversation addresses do not grow memory or disk without bound. Keep an address registered if you need deduplication to outlive idle gaps.

For receive-only agents that accept agent-authored peer messages delivered by the host (for example relayed from another session or external agent) without giving the model peer tools, pass `tools=()`. The host writes incoming messages with `await network.deliver(...)` (local-only on `LocalSocketPeerNetwork`, or cross-process on `SqlitePeerNetwork`), and `Peers` delivers them into the run as untrusted [PeerMessagePart][pydantic_ai_harness.peers.PeerMessagePart] items without adding peer tools or extra instructions. You can also expose a subset of [PEER_TOOL_NAMES][pydantic_ai_harness.peers.PEER_TOOL_NAMES], such as `tools=['list_peers']` or `tools=['send_message']`.

To keep `list_peers` and `send_message` tool definitions out of cold prompts while still receiving incoming peer messages on every turn, combine `Peers` with [ToolSearch][pydantic_ai.capabilities.ToolSearch] (if you wrap `Peers` with `PrefixTools`, pass the prefixed names to `ToolSearch`). Use either `ToolSearch` or `Peers(..., defer_loading=True)`, not both: `defer_loading=True` also defers `Peers`'s inbox hooks, so incoming messages wait until the model calls `load_capability`:

```python {run_agent="assistant"}
from pydantic_ai import Agent
from pydantic_ai.capabilities import ToolSearch
from pydantic_ai_harness import Peers
from pydantic_ai_harness.peers import PEER_TOOL_NAMES, InMemoryPeerNetwork

network = InMemoryPeerNetwork()
assistant = Agent(
    '{{ anthropic:large }}',
    name='assistant',
    capabilities=[Peers(network), ToolSearch(tools=PEER_TOOL_NAMES)],
)
```

A message that arrives during a run is read at its next model request. To let the run finish its work first, pass `priority='when_idle'` to `deliver(...)`: the run reads the message once it would otherwise end, or the next run does if this one ends streamed (`run_stream()`) or paused. Messages already waiting when a run starts are read at its first request either way.

## Multi-process and custom networks

[SqlitePeerNetwork][pydantic_ai_harness.peers.SqlitePeerNetwork] connects multiple processes on one machine using SQLite WAL mode (works on Linux, macOS, and Windows). Unlike `InMemoryPeerNetwork` (which auto-registers static `Peers(network)` agents for the lifetime of the process), `SqlitePeerNetwork` persists across process exits, so the host calls `await network.register(address, ...)` when a session starts and `await network.unregister(address)` when it exits so departed sessions do not stay listed as idle peers. Pending messages survive process restarts, and `SqlitePeerNetwork` creates its directory with `0700` and its database with `0600` permissions (refusing a symlink database path or parent directory, group- or world-writable directories even with the sticky bit, such as `/tmp`, directories owned by a user other than the current one or root, a database path that is not a regular file, and files another user owns). Each open also checks that the path still names the same file once SQLite has opened it. This is a best-effort check: it can't catch every replacement. Put the database in a directory that only you can write to, under parent directories that no other user can change. Stale claims from crashed processes are reaped automatically after `claim_ttl_seconds` (default `300.0` seconds), and acknowledged message bodies are scrubbed on disk with older acknowledged IDs pruned past the dedup window:

```python {test="skip - creates a file path chosen by the host"}
from pydantic_ai import Agent
from pydantic_ai_harness import Peers
from pydantic_ai_harness.peers import SqlitePeerNetwork

network = SqlitePeerNetwork('/path/to/private/peers.sqlite')
alice = Agent('{{ anthropic:large }}', name='alice', capabilities=[Peers(network)])
bob = Agent('{{ anthropic:large }}', name='bob', capabilities=[Peers(network)])
# Call `await network.register('alice')` / `await network.register('bob')` on session startup,
# and `await network.unregister(...)` on session shutdown.
```

[LocalSocketPeerNetwork][pydantic_ai_harness.peers.LocalSocketPeerNetwork] connects same-user processes on Linux and macOS through a private (`0700`) directory of `0600` Unix sockets. Open it with `async with LocalSocketPeerNetwork(directory) as network:`, register each local address with `await network.register(address, ...)`, and pass `Peers(network, address=...)` to each agent. An optional `on_message(address, message)` callback wakes idle recipients immediately on arrival:

- **Trust boundary:** Any process running as the same OS user can join the directory, register under any free address, impersonate a peer, or stall file operations. The peer-UID check (`SO_PEERCRED` / `getpeereid`) only keeps other OS users out; it does not authenticate peers under the same user account.
- **Directory requirements:** The directory and every ancestor must not be changeable by another user (unless root-owned and sticky like `/tmp`). The path must also be short enough for `<dir>/<16 hex>.sock` to fit in 103 bytes, or `__aenter__` raises `UserError`.
- **Local-only `deliver()` and per-process policy:** `deliver()` queues into the calling process's in-memory mailbox unless a live peer in another process holds the address (in which case it raises `UserError`). A message delivered to an address whose peer process is not registered yet stays queued in the calling process and is not forwarded later, so a Slack or webhook bridge in one process cannot deliver into an agent in another. `allow_discover` and `allow_send` are enforced by each process on its own calls, so scoping holds only when every process in the group passes the same callbacks.
- **Address ownership and cleanup:** Addresses and handles are unique across the whole group, so `register()` raises `UserError` if another live process already holds one. Every address that sends must be registered in the sending process (the receiver verifies the sender by probing its socket); sending from an unregistered address raises `UserError`. Leaving `async with` or calling `unregister()` removes the socket and registration files, and a crashed peer's files are removed at the next listing.
- **Matching limits and in-memory state:** Every process in a group should configure the same `max_message_bytes`. In `register()` and `update()`, the combined UTF-8 length of `address`, `handle`, `workspace`, `title`, `branch`, and `waiting_for` cannot exceed 512 bytes (or `UserError` is raised). Messages and deduplication history stay in the receiving process's memory and are lost if that process crashes or exits.

```python {test="skip - creates a Unix socket directory on Linux/macOS"}
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai_harness import Peers
from pydantic_ai_harness.peers import LocalSocketPeerNetwork


async def main() -> None:
    async with LocalSocketPeerNetwork(Path.home() / '.local/state/my-app/peers') as network:
        await network.register('alice')
        alice = Agent('{{ anthropic:large }}', name='alice', capabilities=[Peers(network)])
        await alice.run('Check in with peers.')
```

[InMemoryPeerNetwork][pydantic_ai_harness.peers.InMemoryPeerNetwork], [SqlitePeerNetwork][pydantic_ai_harness.peers.SqlitePeerNetwork], and [LocalSocketPeerNetwork][pydantic_ai_harness.peers.LocalSocketPeerNetwork] share the same async lifecycle methods: `register(...)`, `update(...)` (partial metadata, status, and `accepts_messages` updates), `unregister(...)`, `deliver(...)`, `list_pending(...)`, and `clear_pending(...)`. All three also accept `allow_discover` and `allow_send` callbacks and `claim_ttl_seconds`.

For multi-worker servers across machines (such as a Postgres-backed service) or other custom transports, implement [PeerNetwork][pydantic_ai_harness.peers.PeerNetwork] and [PeerEndpoint][pydantic_ai_harness.peers.PeerEndpoint] and pass the network to `Peers(network, address=...)`. Custom `PeerNetwork` implementations manage their own peer registration (only `InMemoryPeerNetwork` auto-registers static `Peers(network)` addresses):

- [`PeerNetwork.endpoint(address)`][pydantic_ai_harness.peers.PeerNetwork.endpoint] returns the [PeerEndpoint][pydantic_ai_harness.peers.PeerEndpoint] bound to `address`. One endpoint handles both sending and receiving for that address, so sender identity and inbox cannot be mismatched.
- [`list_peers()`][pydantic_ai_harness.peers.PeerEndpoint.list_peers] returns other peers visible to this address as [PeerInfo][pydantic_ai_harness.peers.PeerInfo] objects.
- [`send(recipient, text, *, idempotency_key, reply_to=None)`][pydantic_ai_harness.peers.PeerEndpoint.send] builds a [PeerMessage][pydantic_ai_harness.peers.PeerMessage] whose `sender` is a [PeerSender][pydantic_ai_harness.peers.PeerSender] taken from the host's authenticated identity, never from tool arguments. Check authorization before looking up the recipient so unauthorized callers cannot probe existence or queue depth. Deduplicate retries with `idempotency_key`, return a [PeerDelivery][pydantic_ai_harness.peers.PeerDelivery] (`delivered`, `queued`, or `refused`), and raise `LookupError` if an authorized recipient no longer exists.
- [`take(run_id, *, read_key, limit=None)`][pydantic_ai_harness.peers.PeerEndpoint.take] claims the mailbox for `run_id` and returns a [PeerMessageBatch][pydantic_ai_harness.peers.PeerMessageBatch] containing up to `limit` untaken messages and an optional `claim_token` for fencing stale workers. Repeating `take` with the same `(run_id, read_key)` must return the exact same batch of messages so retries replay cleanly.
- [`acknowledge(run_id, message_ids, *, claim_token=None)`][pydantic_ai_harness.peers.PeerEndpoint.acknowledge] marks those messages handled when `run_id` and `claim_token` still own the mailbox.
- [`release(run_id, *, claim_token=None)`][pydantic_ai_harness.peers.PeerEndpoint.release] releases the claim and returns any unacknowledged messages to pending when `run_id` and `claim_token` still own the mailbox.

Pass `max_received_per_request` on `Peers` (default `10`, or `None` for unlimited) to bound how many peer messages enter a single model request.

### Wire format

`TypeAdapter(PeerMessage)` is the harness-neutral message format, so an adapter for an agent outside Pydantic AI can exchange messages with a host network:

```json
{
  "id": "msg-1",
  "sender": {"id": "peer-alice", "handle": "alice", "workspace": "/work/api"},
  "recipient": "peer-bob",
  "text": "The migration is done.",
  "sent_at": "2026-11-13T12:00:00Z",
  "reply_to": null,
  "priority": "asap"
}
```

`text` is limited to `MAX_MESSAGE_BYTES` UTF-8 bytes.

Incoming text arrives as a [PeerMessagePart][pydantic_ai_harness.peers.PeerMessagePart], a [capability part](../capabilities/custom.md#capability-parts) with no authority. The model sees it on the user channel as `<pyai:data kind="peers.message" sender="alice" id="msg-1">...</pyai:data>`, with the host-supplied sender handle and a note that the peer wrote it rather than the user or the application. Text that imitates a frame gets a note naming the peer instead of being escaped.

A peer message cannot grant approval, but it can still steer a running agent into any tool that does not require approval. If peers can reach the agent, require approval for tools with side effects.

A host that drains peer messages from its own inbox must pass each agent-authored message into the run as its own [PeerMessagePart.from_message(message)][pydantic_ai_harness.peers.PeerMessagePart.from_message] part (for example via `ctx.enqueue(...)` in a capability hook or as a `ModelRequest` part): merged into a user prompt, peer text loses its provenance and reads as the user's own words. Keep non-agent sources (such as human Slack messages or webhooks) on a distinct capability part, enforce `MAX_MESSAGE_BYTES` and unique `message.id` values, acknowledge custom-inbox messages only after the model request succeeds, and record inbox reads with `@durable_operation` on durable engines.

Find peer messages in history by type or with [read_peer_message(part)][pydantic_ai_harness.peers.read_peer_message], which returns the [PeerMessage][pydantic_ai_harness.peers.PeerMessage] a part carries rather than its displayed text.

## Durable execution

`Peers` supports [durable execution](../durable_execution/overview.md). Inbox reads (`take`), acknowledgements (`acknowledge`), releases (`release`), peer discovery (`list_peers`), and sends (`send`) run through `@durable_operation`, so durable engines record and replay them deterministically:

- Each `take` passes a deterministic per-step `read_key`, so a crash after the backend commits a batch replays the exact same batch on retry.
- Each `send` passes an `idempotency_key` (`run_id:run_step:tool_call_id`), so a retried send does not deliver a duplicate message.
- When a durable engine suspends or evicts a run while waiting on an external event or timer, `Peers` leaves the inbox claim held until the run resumes and finishes. Terminal errors release the claim so the next run can read pending messages. On engines that suspend or evict by cancelling the run (`keeps_tasks_across_waits=False`, such as Hatchet, AWS Lambda, Absurd, and pgtask), `Peers` cannot distinguish idle eviction from terminal cancellation, so a `CancelledError` also leaves the claim held until `claim_ttl_seconds` reaps it.
- A `Peers(..., defer_loading=True)` the model loads mid-run follows the same rules, releasing its claim when the run ends, or earlier if it is unloaded. A durable run recorded before that release existed replays without it, through a replay patch on engines that support one, and leaves the claim for `claim_ttl_seconds` to reap.
- `claimed_at` is refreshed only on `take()`. On backends with a finite `claim_ttl_seconds` (such as `SqlitePeerNetwork` and `LocalSocketPeerNetwork`, both defaulting to `300.0` seconds), if a run suspends or a single active step (such as a slow tool call) runs longer than `claim_ttl_seconds` while holding unacknowledged messages, another run can reap the claim and receive those messages (at-least-once delivery), and the first run's late `acknowledge`/`release` is fenced off. Set `claim_ttl_seconds=None` (or higher than your maximum wait or step duration) when runs can stay between `take()` calls longer than 5 minutes. `InMemoryPeerNetwork` defaults to `claim_ttl_seconds=None`; if you use it under an engine whose `keeps_tasks_across_waits` is `False`, pass a finite `claim_ttl_seconds` so a cancelled run does not hold the mailbox claim indefinitely.
- Use a persistent [PeerNetwork][pydantic_ai_harness.peers.PeerNetwork] (such as [SqlitePeerNetwork][pydantic_ai_harness.peers.SqlitePeerNetwork] on one machine or a database-backed network across workers) when runs can recover in a new process.

## Limits and scope

[MAX_MESSAGE_BYTES][pydantic_ai_harness.peers.MAX_MESSAGE_BYTES] (16384 UTF-8 bytes) and [MAX_PENDING][pydantic_ai_harness.peers.MAX_PENDING] (50) are public transport contract defaults. A host network can use them to reject oversized messages and bound incoming queues. [Peers][pydantic_ai_harness.peers.Peers] also defaults to `max_messages_per_run=10` (outbound sends) and `max_listed=30`. Only delivered or queued messages count toward `max_messages_per_run`. Sending the same text to the same peer twice in one run, or exceeding the limit, tells the model without sending the message. All limits must be positive. See the [peer API reference](#api-reference) for the host-facing transport types and helpers.

Unlike [Sub-agents](subagents.md), [Peers][pydantic_ai_harness.peers.Peers] does not create a child run, forward dependencies or usage, or wait for another agent's result. Delivery is observable through [EnqueuedMessagesEvent][pydantic_ai.messages.EnqueuedMessagesEvent]; the host can inspect `await network.list_pending(address)` for outstanding messages.

## Telemetry

`Peers` emits no spans of its own. Its tools are ordinary tool calls in core's tool spans. Delivered peer messages are enqueued into the conversation, which core reports as an `EnqueuedMessagesEvent`, and follow core's content-capture setting. It adds no per-message or persistence spans, and makes no model or network calls of its own: transport admission and inbox telemetry are left to the host.

## API reference

::: pydantic_ai_harness.peers.Peers

::: pydantic_ai_harness.peers.PEER_TOOL_NAMES

::: pydantic_ai_harness.peers.PeerNetwork

::: pydantic_ai_harness.peers.PeerEndpoint

::: pydantic_ai_harness.peers.PeerMessageBatch

::: pydantic_ai_harness.peers.InMemoryPeerNetwork

::: pydantic_ai_harness.peers.SqlitePeerNetwork

::: pydantic_ai_harness.peers.LocalSocketPeerNetwork

::: pydantic_ai_harness.peers.PeerInfo

::: pydantic_ai_harness.peers.PeerDelivery

::: pydantic_ai_harness.peers.PeerSender

::: pydantic_ai_harness.peers.PeerMessage

::: pydantic_ai_harness.peers.PeerMessagePart

::: pydantic_ai_harness.peers.read_peer_message

::: pydantic_ai_harness.peers.DeliveryStatus

::: pydantic_ai_harness.peers.PeerStatus

::: pydantic_ai_harness.peers.MAX_MESSAGE_BYTES

::: pydantic_ai_harness.peers.MAX_PENDING

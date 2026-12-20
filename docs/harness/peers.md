---
title: Peers
description: "Let an agent discover and message other agent sessions without controlling their runs."
---

# Peers

Let an agent discover and message other agent sessions without controlling their runs. Use [Peers][pydantic_ai_harness.peers.Peers] when separately owned sessions need to exchange context, rather than delegate work to a child agent.

[Source](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_harness/pydantic_ai_harness/peers/)

> While Pydantic AI Harness is on 0.x releases, the API may change between minor releases; when it does, deprecation warnings and release-note migration guidance tell you (or your agent) exactly how to upgrade. See the [version policy](index.md#version-policy).

```mermaid
flowchart TB
    accTitle: Peers: discover and message another agent session
    accDescr: The sender model calls list_peers and send_message on its Peers capability. Peers sends through the host transport PeerConnection, which either delivers or queues the message into the recipient PeerInbox or refuses it if the inbox is not accepting, full, or the message is oversized. The recipient Peers capability polls the inbox before and after each model request and passes each message to the recipient model as a PeerMessagePart.
    sender(["sender model"])
    sender_peers["Peers()<br/>list_peers, send_message"]:::capability
    transport["PeerConnection<br/>host transport"]:::external
    refused["refused<br/>not accepting, full,<br/>or oversized"]:::blocked
    inbox["recipient PeerInbox"]
    recv_peers["Peers()<br/>polls inbox around<br/>each model request"]:::capability
    recipient(["recipient model"])
    sender <-->|"tool call, status"| sender_peers
    sender_peers -->|"send()"| transport
    transport -.-x refused
    transport -->|"delivered or queued"| inbox
    inbox -->|"take() / acknowledge()"| recv_peers
    recv_peers -->|"PeerMessagePart"| recipient
    classDef capability stroke:#E520E9,stroke-width:2px
    classDef external stroke:#0E9C86,stroke-width:2px
    classDef blocked stroke:#E5533D,stroke-width:2px,stroke-dasharray:4 3
```

## In-process example

[InMemoryPeerNetwork][pydantic_ai_harness.peers.InMemoryPeerNetwork] connects sessions in one application. Pass it to each agent's [Peers][pydantic_ai_harness.peers.Peers] capability: the agent joins the network under its `name` when it is built, and receives in a new [LocalPeerInbox][pydantic_ai_harness.peers.LocalPeerInbox].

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

Handles are unique within a network, and an agent with no `name` raises `UserError` when it is built. Binding `Peers(network)` to the same agent again, as a run capability or from a capability function, keeps its handle and inbox; passing another inbox raises `UserError`. Pass `Peers(network, handle='alice')` to join under another handle, or `Peers(network, inbox=LocalPeerInbox(path=...))` to keep incoming messages in a file.

The model gets `list_peers(query='')` and `send_message(to, text, reply_to=None)`. The list shows other reachable sessions, including their handle, ID, status, `waiting_for`, `status_since`, `accepts_messages`, pending-message count, title, workspace, and branch. The optional query filters by handle, title, workspace, or branch; the list is capped at `max_listed` (default `30`). Send to a listed handle or ID. The send result says whether the message was delivered to a running peer, queued for a peer with no active run, or refused, and includes the message ID for accepted messages. `reply_to` can reference an earlier message ID; it does not wait for a reply.

`Peers` reads new messages before and after each model request:

- Messages waiting when a run starts enter its first model request.
- A message arriving mid-run can trigger an additional model request before that run ends.
- Messages that have not entered conversation history stay in the inbox across runs; an agent may finish its run before a reply arrives.

[InMemoryPeerNetwork][pydantic_ai_harness.peers.InMemoryPeerNetwork] never starts a run: a message to an idle peer waits until the application starts that peer's next turn. Whether an incoming message wakes an idle recipient is the host network's policy.

With a sequential `InputGuardrail`, the guard checks the user prompt before queued peer messages are added, so a blocked run sends no request and leaves them in the inbox. With `parallel=True`, the request runs alongside the guard, so peer messages can enter history and leave the inbox even if the guard later blocks.

## Transport and persistence

To set the `workspace` or `title` that `list_peers` shows, or to join a peer that is not one agent, call `join()` yourself. It returns this peer's [PeerConnection][pydantic_ai_harness.peers.PeerConnection]; pass it to `Peers` together with the same inbox. Joining without an inbox is send-only: incoming messages are refused.

```python
from pydantic_ai import Agent
from pydantic_ai_harness import Peers
from pydantic_ai_harness.peers import InMemoryPeerNetwork, LocalPeerInbox

network = InMemoryPeerNetwork()
inbox = LocalPeerInbox()
connection = network.join(handle='alice', inbox=inbox, workspace='/work/api', title='Fix auth')
alice = Agent('{{ anthropic:large }}', capabilities=[Peers(connection, inbox=inbox)])
```

[InMemoryPeerNetwork][pydantic_ai_harness.peers.InMemoryPeerNetwork] is an in-process example, not a cross-process transport. Its members stay joined, and their handles taken, for the network's lifetime; to retire a session, set its inbox's `accepting` to `False`.

### Across processes on one machine

[LocalSocketPeerNetwork][pydantic_ai_harness.peers.LocalSocketPeerNetwork] connects agents that run as separate processes of one user on one machine. Each process calls `join()` and keeps the block open while the peer is reachable; pass the connection and the same inbox to [Peers][pydantic_ai_harness.peers.Peers]. The group is a directory the host chooses, and every process of the group passes the same one.

```python
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic_ai import Agent
from pydantic_ai_harness import Peers
from pydantic_ai_harness.peers import LocalPeerInbox, LocalSocketPeerNetwork


async def main():
    with TemporaryDirectory(prefix='peers-', dir='/tmp') as directory:
        network = LocalSocketPeerNetwork(Path(directory))
        inbox = LocalPeerInbox()
        async with network.join(handle='alice', inbox=inbox, workspace='/work/api') as connection:
            alice = Agent('{{ anthropic:large }}', name='alice', capabilities=[Peers(connection, inbox=inbox)])
            assert alice.name == 'alice' and await connection.peers() == []  # no other peer has joined


asyncio.run(main())
```

- **Group:** whoever can open the directory. It must be owned by the current user with no group or world access (mode `0700`, ignoring a setgid bit); a missing directory is created that way, and any other mode is refused with `UserError`. `join()` refuses a directory when one above it is not owned by you or root, or is writable by its group or by other users unless it has the sticky bit and is owned by root, as `/tmp` is. `join()` resolves the path one name at a time and checks every directory it passes through, including any that holds a symlink. A symlink in the path must be owned by you or root and have no other hard link. Every directory `join()` accepts is yours or root's, and sits in a directory where only you or root can rename or remove it (one closed to others, or a root-owned sticky one like /tmp), so only you or root can swap one after join. In a shared directory such as `/tmp`, another user who creates the name first makes `join()` refuse it. On macOS, every directory above the group directory must be readable by you. Keep its path short: a socket path over 103 bytes is refused. Linux and macOS only: `join()` raises `UserError` on other platforms.
- **Endpoints:** a joined peer serves a socket (`0600`) and a registration file in the directory. It owns both until the `async with` block ends, which removes them, also when the block is cancelled. A process that crashes leaves them behind, and the next listing by another peer removes a registration whose socket refuses connections or is gone. A peer that rejoins gets a new ID, so a send to its old ID raises `LookupError`.
- **Handles:** `join()` raises `UserError` while a live peer holds the handle. A handle left by a crashed peer can be taken again.
- **Delivery:** a message goes to the recipient's `LocalPeerInbox`, so the delivery statuses, `max_pending`, the size limit and the idempotent `key` are the ones [`InMemoryPeerNetwork`][pydantic_ai_harness.peers.InMemoryPeerNetwork] gives. An incoming message never starts a run: a recipient with no active run holds it as `queued`. `join()` without an inbox is send-only. A send to a peer that cannot be reached raises `LookupError` after one retry.
- **Limits:** `LocalSocketPeerNetwork(directory, max_message_bytes=..., timeout=...)` sets the message size limit (default [MAX_MESSAGE_BYTES][pydantic_ai_harness.peers.MAX_MESSAGE_BYTES]) and the per-request deadline in seconds (default `0.5`). Give every peer in the group the same `max_message_bytes` on its network and its inbox: a message above a receiver's frame limit gets no reply, so its sender sees `LookupError`. Give every peer the same `timeout` too: a receiver with a shorter deadline than its sender can refuse a message as `unknown sender` while the sender is still answering. A handle, workspace and title must total at most 512 UTF-8 bytes. `reply_to` counts toward the frame limit, which follows from `max_message_bytes`: a sender refuses a message whose frame exceeds it as `too long`, without sending it.

Each socket accepts only connections whose process runs as the same user. It checks that user ID, not which process connected, so any process of that user with access to the directory can join the group, present a live peer's handle, claim a registered peer's sender ID, and drop that peer's message by sending first under its ID and key. A receiving peer rebuilds each message's sender from the sender's registration only after that member's socket answers as the registered instance; a message whose claimed sender does not is refused as unknown. The receiver derives the stored message id from that verified sender and the send's key, so one sender cannot take another's message id. A sender whose serving loop is blocked while it sends from another loop gets `LookupError` when every peer uses the same `timeout`. A sender whose socket is gone gets its message refused as `unknown sender`. After the `join()` block ends, `peers()` and `send()` on its connection raise `LookupError`. Only separate users keep agents that must not trust each other apart: run them under separate users. Separate directories only keep cooperating groups from crossing.

For sessions on other machines, or to authenticate peers beyond the user ID, implement [PeerConnection][pydantic_ai_harness.peers.PeerConnection] in the host. The host owns peer identity, routing, authentication, and user-visible notifications; the model supplies only the recipient, text, and optional `reply_to` ID. Implement:

- [`peers()`][pydantic_ai_harness.peers.PeerConnection.peers] returns other peers as [PeerInfo][pydantic_ai_harness.peers.PeerInfo] objects.
- [`send()`][pydantic_ai_harness.peers.PeerConnection.send] builds a [PeerMessage][pydantic_ai_harness.peers.PeerMessage] whose `sender` is a [PeerSender][pydantic_ai_harness.peers.PeerSender] taken from the host's authenticated identity, never from the model's tool arguments. It delivers the message, returns a [PeerDelivery][pydantic_ai_harness.peers.PeerDelivery] (`delivered`, `queued`, or `refused`), and raises `LookupError` for a peer that disappeared.
- `send()` also receives an idempotency `key` for the sending tool call; a retried send with the same key must not deliver a second message. [InMemoryPeerNetwork][pydantic_ai_harness.peers.InMemoryPeerNetwork] derives the message ID from `key`, so [LocalPeerInbox][pydantic_ai_harness.peers.LocalPeerInbox] drops a repeat that is still pending or among its last `max_pending` acknowledged messages; custom transports pairing with `LocalPeerInbox` should derive the message ID from `key` the same way.

`LocalPeerInbox(path=...)` saves pending messages to an atomically replaced JSON file at a host-chosen per-recipient path, on the machine running the agent, not in the workspace. Use a private directory for that path. An inbox without `path` keeps messages only in memory. Use `LocalPeerInbox(accepting=False)` to refuse new messages, or change its `accepting` flag later; pending messages are retained. A file-backed inbox does not provide a network or coordinate simultaneous writers across processes. Pass the same inbox to the recipient's transport endpoint and `Peers(connection, inbox=...)`; without an inbox bound to [Peers][pydantic_ai_harness.peers.Peers], the capability provides sending tools but does not read a recipient inbox.

To hold messages in host storage instead, implement [PeerInbox][pydantic_ai_harness.peers.PeerInbox]. [Peers][pydantic_ai_harness.peers.Peers] calls `take(run_id)` before and after each model request: the first call claims the inbox for that run, and each call returns the messages the run has not taken yet. It calls `acknowledge(message_id)` once a message has entered conversation history, and `release(run_id)` when the run ends; messages taken but not acknowledged stay held for the next run. While one run holds the inbox, `take` returns nothing to another. [LocalPeerInbox][pydantic_ai_harness.peers.LocalPeerInbox] is the in-process implementation.

### Wire format

`TypeAdapter(PeerMessage)` is the harness-neutral message format, so an adapter for an agent outside Pydantic AI can exchange messages with a host network:

```json
{
  "id": "msg-1",
  "sender": {"id": "peer-alice", "handle": "alice", "workspace": "/work/api"},
  "recipient": "peer-bob",
  "text": "The migration is done.",
  "sent_at": "2026-11-13T12:00:00Z",
  "reply_to": null
}
```

`text` is limited to `MAX_MESSAGE_BYTES` UTF-8 bytes. The inbox file of `LocalPeerInbox` is not a cross-process contract: other processes reach a recipient through the host's transport, which admits each message into the recipient's inbox.

Incoming text arrives as a [PeerMessagePart][pydantic_ai_harness.peers.PeerMessagePart], a [capability part](../capabilities/custom.md#capability-parts) with no authority. The model sees it on the user channel as `<pyai:data kind="peers.message" sender="alice" id="msg-1">...</pyai:data>`, with the host-supplied sender handle and a note that the peer wrote it rather than the user or the application. Text that imitates a frame gets a note naming the peer instead of being escaped.

A peer message cannot grant approval, but it can still steer a running agent into any tool that does not require approval. If peers can reach the agent, require approval for tools with side effects.

A host that delivers peer messages itself must send each one as its own message part: merged into a user prompt, peer text loses its provenance and reads as the user's own words.

Find peer messages in history by type or with [read_peer_message(part)][pydantic_ai_harness.peers.read_peer_message], which returns the [PeerMessage][pydantic_ai_harness.peers.PeerMessage] a part carries rather than its displayed text.

## Limits and scope

[MAX_MESSAGE_BYTES][pydantic_ai_harness.peers.MAX_MESSAGE_BYTES] (16384 UTF-8 bytes) and [MAX_PENDING][pydantic_ai_harness.peers.MAX_PENDING] (50) are public transport contract defaults. A host transport can use them to reject oversized wire messages and bound incoming queues before messages reach [LocalPeerInbox.receive()][pydantic_ai_harness.peers.LocalPeerInbox.receive]. [Peers][pydantic_ai_harness.peers.Peers] also defaults to `max_messages_per_run=10` and `max_listed=30`. Only delivered or queued messages count toward `max_messages_per_run`. Sending the same text to the same peer twice in one run, or exceeding the limit, tells the model without sending the message. All limits must be positive. See the [peer API reference](#api-reference) for the host-facing transport types and helpers.

Unlike [Sub-agents](subagents.md), [Peers][pydantic_ai_harness.peers.Peers] does not create a child run, forward dependencies or usage, or wait for another agent's result. Delivery is observable through [EnqueuedMessagesEvent][pydantic_ai.messages.EnqueuedMessagesEvent]; the host can inspect [LocalPeerInbox.pending()][pydantic_ai_harness.peers.LocalPeerInbox.pending] for outstanding messages.

`Peers` does not support durable execution yet: the engine records neither inbox reads nor sends, so a replay could deliver different messages. Combining it with any [durable execution](../durable_execution/overview.md) capability raises [UserError][pydantic_ai.exceptions.UserError] when the agent is constructed, and so does wrapping the agent in a deprecated wrapper agent such as `TemporalAgent`.

## Telemetry

`Peers` emits no spans of its own. Its tools are ordinary tool calls in core's tool spans. Delivered peer messages are enqueued into the conversation, which core reports as an `EnqueuedMessagesEvent`, and follow core's content-capture setting. It adds no per-message or persistence spans, and makes no model calls of its own. `LocalSocketPeerNetwork` exchanges frames over local Unix sockets and emits no spans either: transport admission and inbox telemetry are left to the host.

## API reference

::: pydantic_ai_harness.peers.Peers

::: pydantic_ai_harness.peers.InMemoryPeerNetwork

::: pydantic_ai_harness.peers.LocalSocketPeerNetwork

::: pydantic_ai_harness.peers.PeerConnection

::: pydantic_ai_harness.peers.PeerInfo

::: pydantic_ai_harness.peers.PeerDelivery

::: pydantic_ai_harness.peers.PeerInbox

::: pydantic_ai_harness.peers.LocalPeerInbox

::: pydantic_ai_harness.peers.PeerSender

::: pydantic_ai_harness.peers.PeerMessage

::: pydantic_ai_harness.peers.PeerMessagePart

::: pydantic_ai_harness.peers.read_peer_message

::: pydantic_ai_harness.peers.DeliveryStatus

::: pydantic_ai_harness.peers.PeerStatus

::: pydantic_ai_harness.peers.MAX_MESSAGE_BYTES

::: pydantic_ai_harness.peers.MAX_PENDING

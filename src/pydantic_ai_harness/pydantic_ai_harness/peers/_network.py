"""An in-process peer network implementing `PeerNetwork` and `PeerEndpoint`."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from uuid import NAMESPACE_URL, uuid4, uuid5

import anyio
from typing_extensions import deprecated

from pydantic_ai.exceptions import UserError
from pydantic_ai_harness._warn import HarnessDeprecationWarning
from pydantic_ai_harness.peers._inbox import (
    LocalPeerInbox,  # pyright: ignore[reportDeprecated]
    _LocalPeerInbox,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai_harness.peers._types import (
    MAX_MESSAGE_BYTES,
    MAX_PENDING,
    DeliveryStatus,
    PeerConnection,  # pyright: ignore[reportDeprecated]
    PeerDelivery,
    PeerEndpoint,
    PeerInfo,
    PeerMessage,
    PeerMessageBatch,
    PeerSender,
    PeerStatus,
)


class _UnsetType:
    pass


_UNSET = _UnsetType()
_monotonic = time.monotonic


def _message_id(sender_id: str, key: str) -> str:
    """Collision-free deterministic message id scoped by `(sender_id, key)`."""
    return uuid5(NAMESPACE_URL, json.dumps([sender_id, key], separators=(',', ':'))).hex


@dataclass
class _Mailbox:
    info: PeerInfo
    inbox: _LocalPeerInbox
    registered: bool = True
    lock: anyio.Lock = field(default_factory=anyio.Lock)
    owner_run_id: str | None = None
    owner_epoch: int = 0
    claimed_at: float | None = None
    taken_by: dict[str, str] = field(default_factory=dict[str, str])
    batches: dict[tuple[str, str], tuple[str, ...]] = field(default_factory=dict[tuple[str, str], tuple[str, ...]])
    acked_ids: dict[str, None] = field(default_factory=dict[str, None])

    def expected_token(self) -> str | None:
        if self.owner_run_id is None:
            return None
        return f'{self.owner_run_id}:{self.owner_epoch}'


@dataclass(kw_only=True)
class _InMemoryEndpoint:
    """One address's bound `PeerEndpoint` on an `InMemoryPeerNetwork`."""

    network: InMemoryPeerNetwork
    address: str

    async def list_peers(self) -> Sequence[PeerInfo]:
        return await self.network._list_peers_for(self.address)  # pyright: ignore[reportPrivateUsage]

    async def send(
        self, recipient: str, text: str, *, idempotency_key: str, reply_to: str | None = None
    ) -> PeerDelivery:
        return await self.network._send_from(  # pyright: ignore[reportPrivateUsage]
            self.address, recipient, text, idempotency_key=idempotency_key, reply_to=reply_to
        )

    async def take(self, run_id: str, *, read_key: str, limit: int | None = None) -> PeerMessageBatch:
        return await self.network._take(self.address, run_id, read_key=read_key, limit=limit)  # pyright: ignore[reportPrivateUsage]

    async def acknowledge(self, run_id: str, message_ids: Sequence[str], *, claim_token: str | None = None) -> None:
        await self.network._acknowledge(self.address, run_id, message_ids, claim_token=claim_token)  # pyright: ignore[reportPrivateUsage]

    async def release(self, run_id: str, *, claim_token: str | None = None) -> None:
        await self.network._release(self.address, run_id, claim_token=claim_token)  # pyright: ignore[reportPrivateUsage]


@dataclass(kw_only=True)
class _LegacyJoinedConnection:
    """Deprecated `PeerConnection` view returned by `InMemoryPeerNetwork.join()`."""

    _endpoint: PeerEndpoint

    async def peers(self) -> Sequence[PeerInfo]:
        return await self._endpoint.list_peers()

    async def send(self, recipient: str, text: str, *, key: str, reply_to: str | None = None) -> PeerDelivery:
        return await self._endpoint.send(recipient, text, idempotency_key=key, reply_to=reply_to)


class InMemoryPeerNetwork:
    """In-process `PeerNetwork` connecting agents in one Python process.

    Supports both static agents (`Peers(network)`) and multi-tenant agents serving many addresses
    concurrently (`Peers(network, address=lambda ctx: ...)`), with optional `allow_discover` and
    `allow_send` authorization callbacks, keyed `take` batches, monotonic epoch fencing, and
    optional `claim_ttl_seconds` claim expiration.

    Deduplication by `idempotency_key` keeps up to `max_pending * 4` recent acknowledged IDs per
    mailbox while the address is registered, holds an active run claim, or has pending messages.
    Once an unregistered address is unclaimed and has no pending messages, its mailbox and dedup
    history are reclaimed so dynamic per-conversation addresses stay bounded in memory.

    `claim_ttl_seconds` defaults to `None`. When using `InMemoryPeerNetwork` with a durable engine
    that suspends or evicts by cancelling the run (`keeps_tasks_across_waits=False`, such as
    Hatchet, AWS Lambda, Absurd, or pgtask), pass a finite `claim_ttl_seconds` so a cancelled run
    does not hold a mailbox claim indefinitely.
    """

    def __init__(
        self,
        *,
        allow_discover: Callable[[str, str], bool] | None = None,
        allow_send: Callable[[str, str], bool] | None = None,
        claim_ttl_seconds: float | None = None,
        max_pending: int = MAX_PENDING,
        max_message_bytes: int = MAX_MESSAGE_BYTES,
    ) -> None:
        if max_pending < 1 or max_message_bytes < 1:
            raise UserError('Network limits must be positive.')
        if claim_ttl_seconds is not None and claim_ttl_seconds <= 0:
            raise UserError('`claim_ttl_seconds` must be positive.')
        self._members: dict[str, _Mailbox] = {}
        self._by_handle: dict[str, str] = {}
        self._next_epoch: int = 0
        self._allow_discover = allow_discover
        self._allow_send = allow_send
        self._claim_ttl_seconds = claim_ttl_seconds
        self._max_pending = max_pending
        self._max_message_bytes = max_message_bytes

    def _record_acked(self, member: _Mailbox, message_id: str) -> None:
        member.acked_ids[message_id] = None
        limit = self._max_pending * 4
        while len(member.acked_ids) > limit:
            member.acked_ids.pop(next(iter(member.acked_ids)))

    @asynccontextmanager
    async def _lock_mailbox(self, address: str, *, create: bool) -> AsyncGenerator[_Mailbox | None]:
        """Acquire the mailbox lock and revalidate that the mailbox was not pruned while waiting."""
        while True:
            member = self._ensure_mailbox(address) if create else self._members.get(address)
            if member is None:
                yield None
                return
            async with member.lock:
                if self._members.get(address) is member:  # pragma: no branch
                    yield member
                    return

    async def _prune_mailbox_if_idle(self, address: str, member: _Mailbox) -> None:
        pending = await member.inbox.pending()
        if not member.registered and member.owner_run_id is None and not pending:
            del self._members[address]

    def _new_inbox(self, *, accepting: bool = True) -> _LocalPeerInbox:
        return _LocalPeerInbox(
            max_pending=self._max_pending,
            max_message_bytes=self._max_message_bytes,
            accepting=accepting,
        )

    def _register_sync(
        self,
        address: str,
        *,
        handle: str | None = None,
        title: str = '',
        workspace: str = '',
        branch: str = '',
        status: PeerStatus = 'idle',
        waiting_for: str = '',
        status_since: datetime | None = None,
        accepting: bool = True,
        inbox: _LocalPeerInbox | None = None,
    ) -> PeerEndpoint:
        resolved_handle = address if handle is None else handle
        existing = self._members.get(address)
        if existing is not None and existing.registered:
            raise UserError(f'Peer address {address!r} is already registered.')
        if resolved_handle in self._by_handle and self._by_handle[resolved_handle] != address:
            raise UserError(f'Peer handle {resolved_handle!r} is already in use.')
        info = PeerInfo(
            id=address,
            handle=resolved_handle,
            title=title,
            workspace=workspace,
            branch=branch,
            status=status,
            waiting_for=waiting_for,
            status_since=status_since,
            accepts_messages=accepting,
        )
        if existing is not None:
            existing.info = info
            existing.registered = True
            if inbox is not None:
                existing.inbox = inbox
            else:
                existing.inbox.accepting = accepting
        else:
            box_inbox = inbox if inbox is not None else self._new_inbox(accepting=accepting)
            self._members[address] = _Mailbox(info=info, inbox=box_inbox, registered=True)
        self._by_handle[resolved_handle] = address
        return _InMemoryEndpoint(network=self, address=address)

    def _ensure_mailbox(self, address: str) -> _Mailbox:
        member = self._members.get(address)
        if member is None:
            member = _Mailbox(
                info=PeerInfo(id=address, handle=address),
                inbox=self._new_inbox(accepting=True),
                registered=False,
            )
            self._members[address] = member
        return member

    def endpoint(self, address: str) -> PeerEndpoint:
        """Return a `PeerEndpoint` bound to `address`. Pure and non-blocking; does not expose unregistered peers."""
        return _InMemoryEndpoint(network=self, address=address)

    async def register(
        self,
        address: str,
        *,
        handle: str | None = None,
        title: str = '',
        workspace: str = '',
        branch: str = '',
        status: PeerStatus = 'idle',
        waiting_for: str = '',
        status_since: datetime | None = None,
        accepts_messages: bool = True,
    ) -> PeerEndpoint:
        """Register a discoverable peer at `address` and return its `PeerEndpoint`."""
        return self._register_sync(
            address,
            handle=handle,
            title=title,
            workspace=workspace,
            branch=branch,
            status=status,
            waiting_for=waiting_for,
            status_since=status_since,
            accepting=accepts_messages,
        )

    async def update(
        self,
        address: str,
        *,
        handle: str | _UnsetType = _UNSET,
        title: str | _UnsetType = _UNSET,
        workspace: str | _UnsetType = _UNSET,
        branch: str | _UnsetType = _UNSET,
        status: PeerStatus | _UnsetType = _UNSET,
        waiting_for: str | _UnsetType = _UNSET,
        status_since: datetime | None | _UnsetType = _UNSET,
        accepts_messages: bool | _UnsetType = _UNSET,
    ) -> None:
        """Update metadata or status for a registered peer without overwriting omitted fields."""
        async with self._lock_mailbox(address, create=False) as member:
            if member is None or not member.registered:
                raise LookupError(f'No peer {address!r}.')
            new_handle = member.info.handle if isinstance(handle, _UnsetType) else handle
            if new_handle != member.info.handle:
                if new_handle in self._by_handle and self._by_handle[new_handle] != address:
                    raise UserError(f'Peer handle {new_handle!r} is already in use.')
                self._by_handle.pop(member.info.handle, None)
                self._by_handle[new_handle] = address
            new_accepting = member.inbox.accepting if isinstance(accepts_messages, _UnsetType) else accepts_messages
            member.inbox.accepting = new_accepting
            member.info = replace(
                member.info,
                handle=new_handle,
                title=member.info.title if isinstance(title, _UnsetType) else title,
                workspace=member.info.workspace if isinstance(workspace, _UnsetType) else workspace,
                branch=member.info.branch if isinstance(branch, _UnsetType) else branch,
                status=member.info.status if isinstance(status, _UnsetType) else status,
                waiting_for=member.info.waiting_for if isinstance(waiting_for, _UnsetType) else waiting_for,
                status_since=member.info.status_since if isinstance(status_since, _UnsetType) else status_since,
                accepts_messages=new_accepting,
            )

    async def unregister(self, address: str) -> None:
        """Remove a peer from discovery and release any active claim on its mailbox."""
        async with self._lock_mailbox(address, create=False) as member:
            if member is None:
                return
            if member.registered:
                self._by_handle.pop(member.info.handle, None)
                member.registered = False
            member.owner_run_id = None
            member.claimed_at = None
            member.taken_by.clear()
            member.batches.clear()
            await self._prune_mailbox_if_idle(address, member)

    @deprecated(
        '`InMemoryPeerNetwork.join()` is deprecated; pass `Peers(network, address=...)` directly '
        '(or call `await network.register(address)` / `network.endpoint(address)`). '
        'It will be removed in a future major release.',
        category=HarnessDeprecationWarning,
    )
    def join(
        self,
        *,
        handle: str,
        inbox: LocalPeerInbox | None = None,  # pyright: ignore[reportDeprecated]
        workspace: str = '',
        title: str = '',
    ) -> PeerConnection:  # pyright: ignore[reportDeprecated]
        """Deprecated: use `Peers(network, address=...)` or `network.register()` / `network.endpoint()` instead."""
        return _LegacyJoinedConnection(
            _endpoint=self._join_internal(handle=handle, inbox=inbox, workspace=workspace, title=title)
        )

    def _join_internal(
        self, *, handle: str, inbox: _LocalPeerInbox | None = None, workspace: str = '', title: str = ''
    ) -> PeerEndpoint:
        accepting = inbox is not None
        box_inbox = inbox if inbox is not None else self._new_inbox(accepting=accepting)
        return self._register_sync(
            uuid4().hex,
            handle=handle,
            inbox=box_inbox,
            workspace=workspace,
            title=title,
            accepting=accepting,
        )

    async def list_pending(self, address: str) -> list[PeerMessage]:
        """Undelivered messages waiting for `address`, oldest first."""
        member = self._members.get(address)
        if member is None:
            return []
        return await member.inbox.pending()

    async def clear_pending(self, address: str) -> int:
        """Discard pending unacknowledged messages for `address` and return how many were removed."""
        async with self._lock_mailbox(address, create=False) as member:
            if member is None:
                return 0
            waiting = await member.inbox.pending()
            for msg in waiting:
                await member.inbox.acknowledge(msg.id)
                member.taken_by.pop(msg.id, None)
                self._record_acked(member, msg.id)
            await self._prune_mailbox_if_idle(address, member)
            return len(waiting)

    async def deliver(
        self,
        *,
        sender: PeerSender,
        recipient: str,
        text: str,
        idempotency_key: str,
        reply_to: str | None = None,
    ) -> PeerDelivery:
        """Deliver a host-authenticated message (e.g. from Slack, a webhook, or CLI) to `recipient`.

        Creates a non-discoverable mailbox for `recipient` if it is not yet registered, so a host
        can queue messages before the recipient's first run without exposing unregistered addresses
        in `list_peers`.
        """
        message = PeerMessage(
            id=_message_id(sender.id, idempotency_key),
            sender=sender,
            recipient=recipient,
            text=text,
            sent_at=datetime.now(UTC),
            reply_to=reply_to,
        )
        return await self._receive(recipient, message, create=True)

    async def _receive(self, recipient: str, message: PeerMessage, *, create: bool) -> PeerDelivery:
        delivery, _ = await self._receive_checked(recipient, message, create=create)
        return delivery

    async def _receive_checked(
        self, recipient: str, message: PeerMessage, *, create: bool
    ) -> tuple[PeerDelivery, bool]:
        async with self._lock_mailbox(recipient, create=create) as member:
            if member is None or (not create and not member.registered):
                raise LookupError(f'No peer {recipient!r}.')
            if message.id in member.acked_ids:
                pending_count = len(await member.inbox.pending())
                return (
                    PeerDelivery(
                        message_id=message.id,
                        status='delivered',
                        pending=pending_count,
                    ),
                    False,
                )
            already_pending = any(m.id == message.id for m in await member.inbox.pending())
            delivery = await member.inbox.receive(message)
            if delivery.status == 'refused':
                await self._prune_mailbox_if_idle(recipient, member)
                return delivery, False
            status: DeliveryStatus = 'delivered' if member.owner_run_id is not None else 'queued'
            if delivery.status == 'delivered' and member.owner_run_id is None:
                return delivery, not already_pending
            return replace(delivery, status=status), not already_pending

    async def _listed_info(self, address: str) -> PeerInfo | None:
        member = self._members.get(address)
        if member is None:  # pragma: no cover -- callers look up existing members
            return None
        running = member.owner_run_id is not None or member.inbox.running
        if member.info.status == 'waiting':
            effective_status: PeerStatus = 'waiting'
        elif member.info.status == 'running' or running:
            effective_status = 'running'
        else:
            effective_status = 'idle'
        return replace(
            member.info,
            status=effective_status,
            pending=len(await member.inbox.pending()),
            accepts_messages=member.inbox.accepting,
        )

    async def _list_peers_for(self, address: str) -> list[PeerInfo]:
        peers: list[PeerInfo] = []
        for peer_addr, member in tuple(self._members.items()):
            if peer_addr == address or not member.registered:
                continue
            if self._allow_discover is not None and not self._allow_discover(address, peer_addr):
                continue
            info = await self._listed_info(peer_addr)
            if info is not None:  # pragma: no branch
                peers.append(info)
        return peers

    async def _send_from(
        self, sender_address: str, recipient: str, text: str, *, idempotency_key: str, reply_to: str | None = None
    ) -> PeerDelivery:
        # Check authorization BEFORE looking up the target so unauthorized senders cannot probe existence or queue depth.
        if self._allow_send is not None and not self._allow_send(sender_address, recipient):
            return PeerDelivery(
                message_id='',
                status='refused',
                reason='not authorized to message this peer',
                pending=0,
            )
        me_member = self._members.get(sender_address)
        me = me_member.info if me_member is not None else PeerInfo(id=sender_address, handle=sender_address)
        sender = PeerSender(id=me.id, handle=me.handle, workspace=me.workspace)
        message = PeerMessage(
            id=_message_id(sender.id, idempotency_key),
            sender=sender,
            recipient=recipient,
            text=text,
            sent_at=datetime.now(UTC),
            reply_to=reply_to,
        )
        return await self._receive(recipient, message, create=False)

    def _is_claim_expired(self, member: _Mailbox, now: float) -> bool:
        return (
            self._claim_ttl_seconds is not None
            and member.claimed_at is not None
            and (now - member.claimed_at) >= self._claim_ttl_seconds
        )

    def _select_batch(
        self, member: _Mailbox, run_id: str, read_key: str, limit: int | None, pending_list: list[PeerMessage]
    ) -> tuple[PeerMessage, ...]:
        batch_key = (run_id, read_key)
        if batch_key in member.batches:
            by_id = {m.id: m for m in pending_list}
            return tuple(by_id[mid] for mid in member.batches[batch_key] if mid in by_id)
        untaken = [m for m in pending_list if m.id not in member.taken_by]
        if limit is not None:
            untaken = untaken[:limit]
        batch = tuple(untaken)
        for m in batch:
            member.taken_by[m.id] = run_id
        member.batches[batch_key] = tuple(m.id for m in batch)
        return batch

    async def _take(self, address: str, run_id: str, *, read_key: str, limit: int | None = None) -> PeerMessageBatch:
        async with self._lock_mailbox(address, create=True) as member:
            assert member is not None
            expired = False
            if member.owner_run_id is not None and member.owner_run_id != run_id:
                expired = self._is_claim_expired(member, _monotonic())
                if not expired:
                    return PeerMessageBatch(messages=(), claim_token=None)

            # Perform the cancellable read BEFORE publishing claim ownership or mutating state,
            # so a cancellation mid-await never leaves a leaked `owner_run_id`.
            pending_list = await member.inbox.pending()

            if expired:
                member.taken_by.clear()
                member.batches.clear()
                member.owner_run_id = None
                member.claimed_at = None

            if member.owner_run_id is None:
                member.owner_run_id = run_id
                self._next_epoch += 1
                member.owner_epoch = self._next_epoch
            # Refresh `claimed_at` after the awaited read so lock/IO wait never pre-ages the claim TTL.
            member.claimed_at = _monotonic()

            token = member.expected_token()
            batch = self._select_batch(member, run_id, read_key, limit, pending_list)
            return PeerMessageBatch(messages=batch, claim_token=token)

    async def _acknowledge(
        self, address: str, run_id: str, message_ids: Sequence[str], *, claim_token: str | None = None
    ) -> None:
        if not message_ids:
            return
        async with self._lock_mailbox(address, create=False) as member:
            if member is None:
                return
            expected = member.expected_token()
            if member.owner_run_id != run_id or claim_token != expected:
                return
            for mid in message_ids:
                await member.inbox.acknowledge(mid)
                member.taken_by.pop(mid, None)
                self._record_acked(member, mid)

    async def _release(self, address: str, run_id: str, *, claim_token: str | None = None) -> None:
        async with self._lock_mailbox(address, create=False) as member:
            if member is None:
                return
            expected = member.expected_token()
            if member.owner_run_id != run_id or claim_token != expected:
                return
            member.owner_run_id = None
            member.claimed_at = None
            for mid in [mid for mid, owner in member.taken_by.items() if owner == run_id]:
                member.taken_by.pop(mid, None)
            for bk in [bk for bk in member.batches if bk[0] == run_id]:
                member.batches.pop(bk, None)
            await self._prune_mailbox_if_idle(address, member)

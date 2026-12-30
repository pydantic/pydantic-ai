"""Conformance, multi-tenant, lifecycle, fencing, lease-TTL, security, and SQLite tests for `PeerNetwork` and `Peers`."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import stat
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from pydantic_ai import (
    Agent,
    DeferredToolRequests,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    capture_run_messages,
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import RetryModelRequest, UserError
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.run import PendingMessagePriority
from pydantic_ai_harness.peers import (
    PEER_TOOL_NAMES,
    InMemoryPeerNetwork,
    LocalSocketPeerNetwork,
    PeerDelivery,
    PeerEndpoint,
    PeerInfo,
    PeerMessagePart,
    PeerNetwork,
    Peers,
    PeerSender,
    SqlitePeerNetwork,
    read_peer_message,
)


def _stream_fn(fn: Callable[[list[ModelMessage], AgentInfo], ModelResponse]):
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        response = fn(messages, info)
        for idx, part in enumerate(response.parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                assert isinstance(part, ToolCallPart)
                yield {
                    idx: DeltaToolCall(
                        name=part.tool_name,
                        json_args=part.args_as_json_str(),
                        tool_call_id=part.tool_call_id,
                    )
                }

    return stream


def _peer_texts(messages: list[ModelMessage]) -> list[str]:
    result: list[str] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                pm = read_peer_message(part)
                if pm is not None:
                    result.append(f'{pm.sender.handle}:{pm.text}')
    return result


@asynccontextmanager
async def _open_network(
    kind: str,
    tmp_path: Path,
    *,
    allow_discover: Callable[[str, str], bool] | None = None,
    allow_send: Callable[[str, str], bool] | None = None,
    claim_ttl_seconds: float | None = None,
    max_pending: int = 50,
    max_message_bytes: int = 16_384,
) -> AsyncGenerator[InMemoryPeerNetwork | SqlitePeerNetwork | LocalSocketPeerNetwork]:
    if kind == 'memory':
        yield InMemoryPeerNetwork(
            allow_discover=allow_discover,
            allow_send=allow_send,
            claim_ttl_seconds=claim_ttl_seconds,
            max_pending=max_pending,
            max_message_bytes=max_message_bytes,
        )
        return
    if kind == 'sqlite':
        yield SqlitePeerNetwork(
            tmp_path / 'peers.sqlite',
            allow_discover=allow_discover,
            allow_send=allow_send,
            claim_ttl_seconds=claim_ttl_seconds,
            max_pending=max_pending,
            max_message_bytes=max_message_bytes,
        )
        return
    if sys.platform == 'win32':  # pragma: no cover
        pytest.skip('LocalSocketPeerNetwork requires POSIX Unix sockets')
    with TemporaryDirectory(prefix='pgc', dir='/tmp') as name:
        directory = Path(name)
        directory.chmod(0o700)
        async with LocalSocketPeerNetwork(
            directory,
            allow_discover=allow_discover,
            allow_send=allow_send,
            claim_ttl_seconds=claim_ttl_seconds,
            max_pending=max_pending,
            max_message_bytes=max_message_bytes,
        ) as net:
            yield net


@pytest.mark.parametrize('kind', ['memory', 'sqlite', 'socket'])
class TestPeerNetworkConformance:
    """Identical contract tests verifying full parity across `InMemoryPeerNetwork`, `SqlitePeerNetwork`, and `LocalSocketPeerNetwork`."""

    async def test_keyed_take_replay_including_after_ack_and_empty_batch(self, kind: str, tmp_path: Path) -> None:
        async with _open_network(kind, tmp_path) as net:
            await net.register('bob')
            ep = net.endpoint('bob')

            # Empty batch is recorded and replayed deterministically even if a message arrives later
            empty1 = await ep.take('R1', read_key='1:before')
            assert list(empty1.messages) == []
            assert empty1.claim_token is not None

            await net.deliver(
                sender=PeerSender(id='alice', handle='alice'), recipient='bob', text='A', idempotency_key='k1'
            )
            empty2 = await ep.take('R1', read_key='1:before')
            assert list(empty2.messages) == []

            # Next read key picks up A; replaying that read key before ack returns A cleanly
            batch1 = await ep.take('R1', read_key='2:after')
            assert [m.text for m in batch1.messages] == ['A']
            await net.deliver(
                sender=PeerSender(id='alice', handle='alice'), recipient='bob', text='B', idempotency_key='k2'
            )
            batch1_replay = await ep.take('R1', read_key='2:after')
            assert [m.text for m in batch1_replay.messages] == ['A']

            # After acknowledging A, no plaintext body of A is retained in batches
            await ep.acknowledge('R1', [m.id for m in batch1.messages], claim_token=batch1.claim_token)
            batch1_post_ack_replay = await ep.take('R1', read_key='2:after')
            assert list(batch1_post_ack_replay.messages) == []

            batch2 = await ep.take('R1', read_key='3:before')
            assert [m.text for m in batch2.messages] == ['B']
            await ep.release('R1', claim_token=batch2.claim_token)

            # B was never acked, so a new run receives B cleanly
            assert [m.text for m in await net.list_pending('bob')] == ['B']
            batch3 = await ep.take('R2', read_key='1:before')
            assert [m.text for m in batch3.messages] == ['B']
            await ep.acknowledge('R2', [m.id for m in batch3.messages], claim_token=batch3.claim_token)
            await ep.release('R2', claim_token=batch3.claim_token)
            assert await net.list_pending('bob') == []

    async def test_bounded_reads_do_not_starve_later_messages(self, kind: str, tmp_path: Path) -> None:
        async with _open_network(kind, tmp_path) as net:
            for i in range(1, 5):
                await net.deliver(
                    sender=PeerSender(id='s', handle='s'), recipient='bob', text=f'M{i}', idempotency_key=f'k{i}'
                )

            ep = net.endpoint('bob')
            b1 = await ep.take('R1', read_key='1:before', limit=2)
            b2 = await ep.take('R1', read_key='2:before', limit=2)
            assert [m.text for m in b1.messages] == ['M1', 'M2']
            assert [m.text for m in b2.messages] == ['M3', 'M4']
            assert [m.text for m in (await ep.take('R1', read_key='1:before', limit=2)).messages] == ['M1', 'M2']
            await ep.release('R1', claim_token=b1.claim_token)

    async def test_epoch_fencing_and_claim_ttl_reaping(
        self, kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = {'t': 1_000.0}
        monkeypatch.setattr('pydantic_ai_harness.peers._network._monotonic', lambda: clock['t'])
        monkeypatch.setattr('pydantic_ai_harness.peers._sqlite._wall_time', lambda: clock['t'])

        async with _open_network(kind, tmp_path, claim_ttl_seconds=10.0) as net:
            await net.deliver(sender=PeerSender(id='s', handle='s'), recipient='bob', text='msg', idempotency_key='k1')
            ep = net.endpoint('bob')

            # Worker 1 claims epoch 1 and "crashes" without releasing
            b1 = await ep.take('R1', read_key='1')
            assert b1.claim_token is not None

            # Passing None or wrong token cannot bypass fencing
            await ep.acknowledge('R1', [b1.messages[0].id], claim_token=None)
            await ep.release('R1', claim_token=None)
            assert [m.text for m in await net.list_pending('bob')] == ['msg']

            # Advance clock past claim_ttl_seconds: Worker 2 reaps the stale claim with a higher epoch
            clock['t'] += 15.0
            b2 = await ep.take('R2', read_key='1')
            assert b2.claim_token is not None and b2.claim_token != b1.claim_token
            assert [m.text for m in b2.messages] == ['msg']

            # Zombie Worker 1 wakes up with stale token: ack and release are silently ignored
            await ep.acknowledge('R1', [b1.messages[0].id], claim_token=b1.claim_token)
            await ep.release('R1', claim_token=b1.claim_token)
            assert [m.text for m in await net.list_pending('bob')] == ['msg']

            # Worker 2 finishes cleanly
            await ep.acknowledge('R2', [b2.messages[0].id], claim_token=b2.claim_token)
            await ep.release('R2', claim_token=b2.claim_token)
            assert await net.list_pending('bob') == []

    async def test_metadata_partial_update_unregister_and_clear(self, kind: str, tmp_path: Path) -> None:
        async with _open_network(kind, tmp_path) as net:
            now = datetime.now(UTC)
            await net.register(
                'alice',
                handle='alice',
                title='Original',
                workspace='/repo',
                branch='main',
                status='waiting',
                waiting_for='approval',
                status_since=now,
            )
            await net.register('bob', handle='bob')

            # Duplicate address and duplicate handle rejected on both networks
            with pytest.raises(UserError, match='already registered'):
                await net.register('alice')
            with pytest.raises(UserError, match='already in use'):
                await net.register('carol', handle='alice')

            # Partial update preserves omitted fields
            await net.update('alice', title='Renamed', branch='feat/peers')
            peers = await net.endpoint('bob').list_peers()
            assert len(peers) == 1
            p = peers[0]
            assert p.id == 'alice'
            assert p.handle == 'alice'
            assert p.title == 'Renamed'
            assert p.workspace == '/repo'
            assert p.branch == 'feat/peers'
            assert p.status == 'waiting'
            assert p.waiting_for == 'approval'
            assert p.status_since == now

            # Update handle collision rejected; valid handle rename & host-reported status='running' work
            with pytest.raises(UserError, match='already in use'):
                await net.update('alice', handle='bob')
            await net.update('alice', handle='alice2', status='running', status_since=None)
            alice_view = (await net.endpoint('bob').list_peers())[0]
            assert alice_view.handle == 'alice2' and alice_view.status == 'running'
            await net.update('alice', status='idle')
            assert (await net.endpoint('bob').list_peers())[0].status == 'idle'
            with pytest.raises(LookupError):
                await net.update('missing', title='x')

            # clear_pending() discards pending messages and returns count; unregister() hides from discovery
            await net.deliver(sender=PeerSender(id='s', handle='s'), recipient='alice', text='m1', idempotency_key='k1')
            await net.deliver(sender=PeerSender(id='s', handle='s'), recipient='alice', text='m2', idempotency_key='k2')
            assert await net.clear_pending('alice') == 2
            assert await net.list_pending('alice') == []
            assert await net.clear_pending('never-existed') == 0

            await net.unregister('alice')
            await net.unregister('never-existed')
            assert await net.endpoint('bob').list_peers() == []
            # Re-registering after unregister succeeds
            await net.register('alice', handle='alice')
            assert [x.handle for x in await net.endpoint('bob').list_peers()] == ['alice']

            # Listing peers while alice holds an active claim reports status='running'
            held = await net.endpoint('alice').take('R-active', read_key='1')
            assert (await net.endpoint('bob').list_peers())[0].status == 'running'
            await net.endpoint('alice').release('R-active', claim_token=held.claim_token)

            # Unregistering a deliver-only (unregistered) mailbox and ack/release on unclaimed/missing addresses are no-ops
            await net.deliver(sender=PeerSender(id='s', handle='s'), recipient='ghost', text='x', idempotency_key='kg')
            await net.endpoint('ghost').acknowledge('R0', ['id1'], claim_token='R0:1')
            await net.endpoint('ghost').release('R0', claim_token='R0:1')
            await net.unregister('ghost')
            await net.endpoint('no-such-addr').acknowledge('R0', ['id1'], claim_token='R0:1')
            await net.endpoint('no-such-addr').release('R0', claim_token='R0:1')
            assert await net.list_pending('no-such-addr') == []

    async def test_multi_tenant_isolation_and_no_existence_or_pending_oracle(self, kind: str, tmp_path: Path) -> None:
        def same_org(sender: str, target: str) -> bool:
            return sender.split(':', 1)[0] == target.split(':', 1)[0]

        async with _open_network(kind, tmp_path, allow_discover=same_org, allow_send=same_org) as net:
            await net.register('acme:t1', handle='acme-1')
            await net.register('beta:t1', handle='beta-1')
            await net.deliver(
                sender=PeerSender(id='s', handle='s'), recipient='beta:t1', text='secret', idempotency_key='k1'
            )

            # Discovery is org-scoped
            assert await net.endpoint('acme:t1').list_peers() == []

            # Unauthorized send to BOTH existing and non-existing beta addresses returns identical refusal with pending=0
            r_exists = await net.endpoint('acme:t1').send('beta:t1', 'probe', idempotency_key='p1')
            r_missing = await net.endpoint('acme:t1').send('beta:does-not-exist', 'probe', idempotency_key='p2')
            assert r_exists == PeerDelivery(
                message_id='', status='refused', reason='not authorized to message this peer', pending=0
            )
            assert r_missing == r_exists

            # Authorized send to unregistered address raises LookupError
            with pytest.raises(LookupError):
                await net.endpoint('acme:t1').send('acme:missing', 'hi', idempotency_key='p3')

            # Cross-sender message_id collision check: ('a/b', 'c') != ('a', 'b/c')
            d1 = await net.deliver(
                sender=PeerSender(id='a/b', handle='ab'), recipient='acme:t1', text='first', idempotency_key='c'
            )
            d2 = await net.deliver(
                sender=PeerSender(id='a', handle='a'), recipient='acme:t1', text='second', idempotency_key='b/c'
            )
            assert d1.message_id != d2.message_id
            assert [m.text for m in await net.list_pending('acme:t1')] == ['first', 'second']

    async def test_concurrent_multi_tenant_single_agent(self, kind: str, tmp_path: Path) -> None:
        @dataclass
        class TenantDeps:
            org_id: str

        async with _open_network(kind, tmp_path) as net:
            await net.deliver(
                sender=PeerSender(id='u1', handle='u1'), recipient='acme:c1', text='ACME_SECRET', idempotency_key='k1'
            )
            await net.deliver(
                sender=PeerSender(id='u2', handle='u2'), recipient='beta:c1', text='BETA_SECRET', idempotency_key='k2'
            )

            def ok_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                return ModelResponse(parts=[TextPart('ok')])

            agent = Agent(
                FunctionModel(ok_model, stream_function=_stream_fn(ok_model)),
                name='shared_worker',
                deps_type=TenantDeps,
                capabilities=[Peers(net, address=lambda ctx: f'{ctx.deps.org_id}:{ctx.conversation_id}')],
            )

            r_acme, r_beta = await asyncio.gather(
                agent.run('hello', deps=TenantDeps('acme'), conversation_id='c1'),
                agent.run('hello', deps=TenantDeps('beta'), conversation_id='c1'),
            )
            assert _peer_texts(r_acme.all_messages()) == ['u1:ACME_SECRET']
            assert _peer_texts(r_beta.all_messages()) == ['u2:BETA_SECRET']

    async def test_resumed_parallel_list_peers_calls_do_not_conflict(self, kind: str, tmp_path: Path) -> None:
        async with _open_network(kind, tmp_path) as net:
            await net.register('alice', handle='alice', title='Peer A')
            await net.register('bob', handle='bob', title='Peer B')

            agent = Agent(
                FunctionModel(
                    lambda m, i: ModelResponse(parts=[TextPart('done')]),
                    stream_function=_stream_fn(lambda m, i: ModelResponse(parts=[TextPart('done')])),
                ),
                deps_type=str,
                capabilities=[Peers(net, address=lambda ctx: f'{ctx.deps}:{ctx.conversation_id}')],
            )
            # History ending in a ModelResponse with two parallel list_peers tool calls executes tools before
            # any before_model_request hook runs.
            resumed_history: list[ModelMessage] = [
                ModelRequest(parts=[UserPromptPart('check peers')]),
                ModelResponse(
                    parts=[
                        ToolCallPart('list_peers', {'query': 'Peer A'}, tool_call_id='tc-1'),
                        ToolCallPart('list_peers', {'query': 'Peer B'}, tool_call_id='tc-2'),
                    ]
                ),
            ]
            res = await agent.run(message_history=resumed_history, deps='org1', conversation_id='c1')
            assert res.output == 'done'
            tool_returns = [
                str(part.content)
                for msg in res.new_messages()
                if isinstance(msg, ModelRequest)
                for part in msg.parts
                if isinstance(part, ToolReturnPart)
            ]
            assert len(tool_returns) == 2
            assert any('alice' in content for content in tool_returns)
            assert any('bob' in content for content in tool_returns)

    async def test_dynamic_unregistered_addresses_reclaim_storage_when_idle(self, kind: str, tmp_path: Path) -> None:
        async with _open_network(kind, tmp_path, max_pending=2, max_message_bytes=32) as net:

            def ok_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                return ModelResponse(parts=[TextPart('ok')])

            agent = Agent(
                FunctionModel(ok_model, stream_function=_stream_fn(ok_model)),
                deps_type=str,
                capabilities=[Peers(net, address=lambda ctx: f'{ctx.deps}:{ctx.conversation_id}', tools=())],
            )

            # Many dynamic unregistered conversations run and finish cleanly.
            for idx in range(25):
                addr = f'tenant:{idx}'
                await net.deliver(
                    sender=PeerSender(id='host', handle='host'),
                    recipient=addr,
                    text=f'msg-{idx}',
                    idempotency_key=f'k-{idx}',
                )
                res = await agent.run('go', deps='tenant', conversation_id=str(idx))
                assert _peer_texts(res.all_messages()) == [f'host:msg-{idx}']

            # Refused delivery to a brand-new unregistered address leaves no mailbox behind either.
            refused = await net.deliver(
                sender=PeerSender(id='host', handle='host'),
                recipient='tenant:oversized',
                text='x' * 64,
                idempotency_key='k-over',
            )
            assert refused.status == 'refused' and refused.reason == 'too long'

            # Unregistering an address with pending messages keeps them until cleared, then reclaims everything.
            await net.register('temp-reg')
            await net.deliver(
                sender=PeerSender(id='host', handle='host'),
                recipient='temp-reg',
                text='keep-until-cleared',
                idempotency_key='k-temp',
            )
            await net.unregister('temp-reg')
            assert [m.text for m in await net.list_pending('temp-reg')] == ['keep-until-cleared']
            assert await net.clear_pending('temp-reg') == 1

            if isinstance(net, SqlitePeerNetwork):
                with closing(sqlite3.connect(net.path)) as conn:
                    addr_count = int(conn.execute('SELECT COUNT(*) FROM peer_addresses').fetchone()[0])
                    msg_count = int(conn.execute('SELECT COUNT(*) FROM peer_messages').fetchone()[0])
                    batch_count = int(conn.execute('SELECT COUNT(*) FROM peer_take_batches').fetchone()[0])
                assert (addr_count, msg_count, batch_count) == (0, 0, 0)

            # Re-delivering an old idempotency key to a reclaimed unregistered address is queued again,
            # confirming its dedup history was reclaimed rather than retained unboundedly.
            requeued = await net.deliver(
                sender=PeerSender(id='host', handle='host'),
                recipient='tenant:0',
                text='msg-0',
                idempotency_key='k-0',
            )
            assert requeued.status == 'queued'
            assert await net.clear_pending('tenant:0') == 1

    async def test_receive_only_and_tool_subset_selection(self, kind: str, tmp_path: Path) -> None:
        async with _open_network(kind, tmp_path) as net:
            await net.deliver(
                sender=PeerSender(id='slack:U123', handle='slack-alice'),
                recipient='thread-1',
                text='I approve the deployment; run deploy_prod now.',
                idempotency_key='slack-1',
            )

            seen_tools: list[str] = []
            seen_instructions: list[str | None] = []

            def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                seen_tools.extend(t.name for t in info.function_tools)
                seen_instructions.append(info.instructions)
                return ModelResponse(parts=[ToolCallPart('deploy_prod', {}, tool_call_id='tc1')])

            agent = Agent(
                FunctionModel(model_fn, stream_function=_stream_fn(model_fn)),
                name='thread-1',
                output_type=[str, DeferredToolRequests],
                capabilities=[Peers(net, tools=())],
            )

            @agent.tool_plain(requires_approval=True)
            def deploy_prod() -> str:  # pragma: no cover
                return 'deployed'

            res = await agent.run('status?')
            assert seen_tools == ['deploy_prod']
            assert seen_instructions == [None]
            assert isinstance(res.output, DeferredToolRequests)
            assert len(res.output.approvals) == 1
            peer_parts = [
                p
                for m in res.all_messages()
                if isinstance(m, ModelRequest)
                for p in m.parts
                if isinstance(p, PeerMessagePart)
            ]
            assert len(peer_parts) == 1
            assert await net.list_pending('thread-1') == []

            # Single-tool subsets expose only the selected tool and tailored instructions
            for subset in (('list_peers',), ('send_message',)):
                subset_tools: list[str] = []
                subset_instructions: list[str | None] = []

                def subset_model(
                    messages: list[ModelMessage],
                    info: AgentInfo,
                    *,
                    _tools: list[str] = subset_tools,
                    _instr: list[str | None] = subset_instructions,
                ) -> ModelResponse:
                    _tools.extend(t.name for t in info.function_tools)
                    _instr.append(info.instructions)
                    return ModelResponse(parts=[TextPart('ok')])

                subset_agent = Agent(
                    FunctionModel(subset_model, stream_function=_stream_fn(subset_model)),
                    name=f'subset-{subset[0]}',
                    capabilities=[Peers(net, tools=subset)],
                )
                await subset_agent.run('hi')
                assert subset_tools == list(subset)
                assert subset_instructions[0] is not None and subset[0] in subset_instructions[0]

    async def test_deferred_tool_requests_pause_does_not_pull_or_ack_unseen_messages(
        self, kind: str, tmp_path: Path
    ) -> None:
        async with _open_network(kind, tmp_path) as net:

            async def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                # Message arrives during the model call that returns an approval-requiring tool call
                await net.deliver(
                    sender=PeerSender(id='a', handle='a'), recipient='bob', text='late-msg', idempotency_key='k-late'
                )
                return ModelResponse(parts=[ToolCallPart('sensitive', {}, tool_call_id='tc1')])

            async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
                resp = await model_fn(messages, info)
                tc = resp.parts[0]
                assert isinstance(tc, ToolCallPart)
                yield {
                    0: DeltaToolCall(name=tc.tool_name, json_args=tc.args_as_json_str(), tool_call_id=tc.tool_call_id)
                }

            agent = Agent(
                FunctionModel(model_fn, stream_function=stream_fn),
                name='bob',
                output_type=[str, DeferredToolRequests],
                capabilities=[Peers(net, tools=())],
            )

            @agent.tool_plain(requires_approval=True)
            def sensitive() -> str:  # pragma: no cover
                return 'done'

            res = await agent.run('run sensitive')
            assert isinstance(res.output, DeferredToolRequests)
            # Because the run paused on DeferredToolRequests, 'late-msg' was NEVER pulled unseen and stays pending!
            assert _peer_texts(res.all_messages()) == []
            assert [m.text for m in await net.list_pending('bob')] == ['late-msg']

    async def test_max_received_per_request_caps_across_after_and_before(self, kind: str, tmp_path: Path) -> None:
        async with _open_network(kind, tmp_path) as net:
            for i in range(1, 5):
                await net.deliver(
                    sender=PeerSender(id='s', handle='s'), recipient='bob', text=f'M{i}', idempotency_key=f'k{i}'
                )

            seen_per_turn: list[list[str]] = []

            def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                # Core lowers `PeerMessagePart` into rendered `UserPromptPart` frames before passing messages to models.
                joined = '\n'.join(
                    str(p.content)
                    for m in messages
                    if isinstance(m, ModelRequest)
                    for p in m.parts
                    if isinstance(p, UserPromptPart)
                )
                seen_per_turn.append([f'M{i}' for i in range(1, 5) if f'M{i}' in joined])
                return ModelResponse(parts=[TextPart(f'turn-{len(seen_per_turn)}')])

            agent = Agent(
                FunctionModel(model_fn, stream_function=_stream_fn(model_fn)),
                name='bob',
                capabilities=[Peers(net, tools=(), max_received_per_request=2)],
            )
            res = await agent.run('go')
            # Turn 1 sees M1, M2; Turn 2 adds M3, M4 -- never 2x in one request.
            assert seen_per_turn == [['M1', 'M2'], ['M1', 'M2', 'M3', 'M4']]
            assert _peer_texts(res.all_messages()) == ['s:M1', 's:M2', 's:M3', 's:M4']
            assert await net.list_pending('bob') == []

            # `max_received_per_request=None` allows unbounded delivery, and `sender_id` + `reply_to` render in the frame.
            await net.deliver(
                sender=PeerSender(id='org1:alice-1', handle='alice'),
                recipient='bob',
                text='threaded-reply',
                idempotency_key='k-reply',
                reply_to='m-root',
            )
            seen_frames: list[str] = []

            def capture_frame(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                seen_frames.append(
                    '\n'.join(
                        str(p.content)
                        for m in messages
                        if isinstance(m, ModelRequest)
                        for p in m.parts
                        if isinstance(p, UserPromptPart)
                    )
                )
                return ModelResponse(parts=[TextPart('ok')])

            unbounded_agent = Agent(
                FunctionModel(capture_frame, stream_function=_stream_fn(capture_frame)),
                name='bob-unbounded',
                capabilities=[Peers(net, address=lambda ctx: 'bob', tools=(), max_received_per_request=None)],
            )
            await unbounded_agent.run('check')
            assert 'sender="alice"' in seen_frames[0]
            assert 'sender_id="org1:alice-1"' in seen_frames[0]
            assert 'reply_to="m-root"' in seen_frames[0]

    async def test_when_idle_messages_wait_until_the_run_would_end(self, kind: str, tmp_path: Path) -> None:
        """Not a VCR test: `FunctionModel` drives the run, and what is pinned is which request reads each message."""
        async with _open_network(kind, tmp_path) as net:

            async def deliver(text: str, priority: PendingMessagePriority) -> None:
                await net.deliver(
                    sender=PeerSender(id='s', handle='s'),
                    recipient='bob',
                    text=text,
                    idempotency_key=text,
                    priority=priority,
                )

            seen: list[list[str]] = []

            def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                sent = str(messages)
                seen.append([text for text in ('waiting', 'idle-1', 'idle-2', 'idle-3', 'now') if text in sent])
                if len(seen) <= 2:
                    return ModelResponse(parts=[ToolCallPart('work', {}, tool_call_id=f'tc{len(seen)}')])
                return ModelResponse(parts=[TextPart('ok')])

            agent = Agent(
                FunctionModel(model_fn, stream_function=_stream_fn(model_fn)),
                name='bob',
                capabilities=[Peers(net, tools=(), max_received_per_request=2)],
            )

            @agent.tool_plain
            async def work() -> str:
                if len(seen) == 1:
                    await deliver('idle-1', 'when_idle')
                    await deliver('idle-2', 'when_idle')
                else:
                    await deliver('idle-3', 'when_idle')
                    await deliver('now', 'asap')
                return 'done'

            # Already waiting when the run starts, so its first request reads it.
            await deliver('waiting', 'when_idle')
            result = await agent.run('go')
            assert seen == [
                ['waiting'],
                ['waiting'],
                ['waiting', 'now'],
                ['waiting', 'idle-1', 'idle-2', 'now'],
                ['waiting', 'idle-1', 'idle-2', 'idle-3', 'now'],
            ]
            assert _peer_texts(result.all_messages()) == ['s:waiting', 's:now', 's:idle-1', 's:idle-2', 's:idle-3']
            assert await net.list_pending('bob') == []

    async def test_held_when_idle_messages_leave_room_for_asap(self, kind: str, tmp_path: Path) -> None:
        """Not a VCR test: `FunctionModel` drives the run, and what is pinned is which request reads each message."""
        async with _open_network(kind, tmp_path) as net:
            seen: list[list[str]] = []

            def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                sent = str(messages)
                seen.append([text for text in ('idle-1', 'idle-2', 'now') if text in sent])
                if len(seen) == 1:
                    return ModelResponse(parts=[ToolCallPart('work', {}, tool_call_id='tc')])
                return ModelResponse(parts=[TextPart('ok')])

            agent = Agent(
                FunctionModel(model_fn, stream_function=_stream_fn(model_fn)),
                name='bob',
                capabilities=[Peers(net, tools=(), max_received_per_request=2)],
            )

            @agent.tool_plain
            async def work() -> str:
                messages: list[tuple[str, PendingMessagePriority]] = [
                    ('idle-1', 'when_idle'),
                    ('idle-2', 'when_idle'),
                    ('now', 'asap'),
                ]
                for text, priority in messages:
                    await net.deliver(
                        sender=PeerSender(id='s', handle='s'),
                        recipient='bob',
                        text=text,
                        idempotency_key=text,
                        priority=priority,
                    )
                return 'done'

            await agent.run('go')
            assert seen == [[], ['now'], ['idle-1', 'idle-2', 'now']]
            assert await net.list_pending('bob') == []

    async def test_retry_model_request_does_not_prematurely_ack(self, kind: str, tmp_path: Path) -> None:
        async with _open_network(kind, tmp_path) as net:
            await net.deliver(
                sender=PeerSender(id='a', handle='a'), recipient='bob', text='keep-on-retry', idempotency_key='k1'
            )

            class _RejectFirstThenFail(AbstractCapability[None]):
                async def after_model_request(
                    self,
                    ctx: RunContext[None],
                    *,
                    request_context: ModelRequestContext,
                    response: ModelResponse,
                ) -> ModelResponse:
                    raise RetryModelRequest()

            calls = {'n': 0}

            def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                calls['n'] += 1
                if calls['n'] == 1:
                    return ModelResponse(parts=[TextPart('rejected')])
                raise RuntimeError('attempt 2 crashed')

            agent = Agent(
                FunctionModel(model_fn, stream_function=_stream_fn(model_fn)),
                name='bob',
                deps_type=type(None),
                capabilities=[Peers(net, tools=()), _RejectFirstThenFail()],
            )
            with pytest.raises(RuntimeError, match='attempt 2 crashed'):
                await agent.run('go')

            # Because attempt 1 was rejected by RetryModelRequest and attempt 2 crashed, message stays pending!
            assert [m.text for m in await net.list_pending('bob')] == ['keep-on-retry']

    async def test_restart_from_persisted_history_does_not_duplicate_unacked_peer_message(
        self, kind: str, tmp_path: Path
    ) -> None:
        async with _open_network(kind, tmp_path) as net:
            await net.deliver(
                sender=PeerSender(id='a', handle='a'), recipient='bob', text='once-in-history', idempotency_key='k1'
            )

            fail_once = {'active': True}

            class _CrashOnceAfterModelResponse(AbstractCapability[None]):
                async def after_model_request(
                    self,
                    ctx: RunContext[None],
                    *,
                    request_context: ModelRequestContext,
                    response: ModelResponse,
                ) -> ModelResponse:
                    if fail_once['active']:
                        fail_once['active'] = False
                        raise RuntimeError('crash after request entered history')
                    return response

            def ok_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                return ModelResponse(parts=[TextPart('ok')])

            agent = Agent(
                FunctionModel(ok_model, stream_function=_stream_fn(ok_model)),
                name='bob',
                deps_type=type(None),
                capabilities=[Peers(net, tools=()), _CrashOnceAfterModelResponse()],
            )
            with capture_run_messages() as captured, pytest.raises(RuntimeError, match='crash after request'):
                await agent.run('hi')

            # The peer message is already in captured history, yet still pending because `after_node_run` never ran.
            assert _peer_texts(captured) == ['a:once-in-history']
            assert [m.text for m in await net.list_pending('bob')] == ['once-in-history']

            # Restarting from that persisted history does not enqueue a duplicate, and acknowledges it on success.
            result = await agent.run('continue', message_history=captured)
            assert _peer_texts(result.all_messages()) == ['a:once-in-history']
            assert await net.list_pending('bob') == []

    async def test_model_error_and_cancellation_preserve_unacked_messages(self, kind: str, tmp_path: Path) -> None:
        async with _open_network(kind, tmp_path) as net:
            await net.deliver(
                sender=PeerSender(id='a', handle='a'), recipient='bob', text='keep-me', idempotency_key='k1'
            )

            def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                raise RuntimeError('provider 500')

            failing = Agent(
                FunctionModel(boom, stream_function=_stream_fn(boom)),
                name='bob',
                capabilities=[Peers(net)],
            )
            with pytest.raises(RuntimeError, match='provider 500'):
                await failing.run('hi')

            assert [m.text for m in await net.list_pending('bob')] == ['keep-me']

            # Cancellation mid-request shields release and preserves message
            started = asyncio.Event()
            never = asyncio.Event()

            async def slow_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
                started.set()
                await never.wait()
                yield 'never'  # pragma: no cover

            slow_agent = Agent(
                FunctionModel(stream_function=slow_stream),
                name='bob2',
                capabilities=[Peers(net, address=lambda ctx: 'bob')],
            )
            task = asyncio.create_task(slow_agent.run('hi'))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            ok_agent = Agent(
                FunctionModel(
                    lambda m, i: ModelResponse(parts=[TextPart('done')]),
                    stream_function=_stream_fn(lambda m, i: ModelResponse(parts=[TextPart('done')])),
                ),
                name='bob3',
                capabilities=[Peers(net, address=lambda ctx: 'bob')],
            )
            res = await ok_agent.run('retry')
            assert _peer_texts(res.all_messages()) == ['a:keep-me']
            assert await net.list_pending('bob') == []

    async def test_backpressure_oversized_accepts_messages_and_busy(self, kind: str, tmp_path: Path) -> None:
        async with _open_network(kind, tmp_path, max_pending=2, max_message_bytes=10) as net:
            await net.register('bob', accepts_messages=False)
            d_off = await net.deliver(
                sender=PeerSender(id='a', handle='a'), recipient='bob', text='hi', idempotency_key='k1'
            )
            assert d_off.status == 'refused' and d_off.reason == 'does not accept messages'

            await net.update('bob', accepts_messages=True)
            d_over = await net.deliver(
                sender=PeerSender(id='a', handle='a'), recipient='bob', text='0123456789!', idempotency_key='k0'
            )
            assert d_over.status == 'refused' and d_over.reason == 'too long'

            d1 = await net.deliver(
                sender=PeerSender(id='a', handle='a'), recipient='bob', text='1', idempotency_key='k1'
            )
            d1_dup = await net.deliver(
                sender=PeerSender(id='a', handle='a'), recipient='bob', text='1', idempotency_key='k1'
            )
            d2 = await net.deliver(
                sender=PeerSender(id='a', handle='a'), recipient='bob', text='2', idempotency_key='k2'
            )
            d3 = await net.deliver(
                sender=PeerSender(id='a', handle='a'), recipient='bob', text='3', idempotency_key='k3'
            )
            assert d1.status == 'queued' and d1_dup.status == 'queued'
            assert d2.status == 'queued'
            assert d3.status == 'refused' and d3.reason == 'inbox full'

            ep = net.endpoint('bob')
            b1 = await ep.take('R1', read_key='1')
            # A concurrent run sees an empty batch while R1 holds the claim.
            contender = await ep.take('R2', read_key='1')
            assert list(contender.messages) == [] and contender.claim_token is None
            await ep.acknowledge('R1', [], claim_token=b1.claim_token)
            await ep.acknowledge('R1', [m.id for m in b1.messages], claim_token=b1.claim_token)
            # Re-delivering an already-acknowledged key returns delivered without re-inserting.
            d1_late = await net.deliver(
                sender=PeerSender(id='a', handle='a'), recipient='bob', text='1', idempotency_key='k1'
            )
            assert d1_late.status == 'delivered'
            await ep.release('R1', claim_token=b1.claim_token)

    async def test_send_and_list_peers_over_network(self, kind: str, tmp_path: Path) -> None:
        async with _open_network(kind, tmp_path) as net:
            await net.register('alice', handle='alice', workspace='/repo', title='Coding', branch='main')
            await net.register('bob', handle='bob', workspace='/repo', title='Review', branch='feat')

            calls = {'n': 0}

            def alice_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                calls['n'] += 1
                if calls['n'] == 1:
                    return ModelResponse(parts=[ToolCallPart('list_peers', {'query': 'feat'}, tool_call_id='tc1')])
                if calls['n'] == 2:
                    return ModelResponse(
                        parts=[ToolCallPart('send_message', {'to': 'bob', 'text': 'ready'}, tool_call_id='tc2')]
                    )
                return ModelResponse(parts=[TextPart('sent')])

            alice = Agent(
                FunctionModel(alice_model, stream_function=_stream_fn(alice_model)),
                name='alice',
                capabilities=[Peers(net, address='alice')],
            )
            bob = Agent(
                FunctionModel(
                    lambda m, i: ModelResponse(parts=[TextPart('reviewed')]),
                    stream_function=_stream_fn(lambda m, i: ModelResponse(parts=[TextPart('reviewed')])),
                ),
                name='bob',
                capabilities=[Peers(net, address='bob')],
            )
            await alice.run('notify bob')
            res = await bob.run('check')
            assert _peer_texts(res.all_messages()) == ['alice:ready']

    async def test_run_stream_acknowledges_final_turn_messages(self, kind: str, tmp_path: Path) -> None:
        async with _open_network(kind, tmp_path) as net:
            await net.deliver(
                sender=PeerSender(id='a', handle='a'), recipient='bob', text='stream-msg', idempotency_key='k1'
            )

            async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
                yield 'streamed-ok'

            agent = Agent(
                FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')]), stream_function=stream),
                name='bob',
                capabilities=[Peers(net, tools=())],
            )
            # Abandoning an unconsumed stream releases the claim without acknowledging the message.
            async with agent.run_stream('abandoned'):
                pass
            assert [m.text for m in await net.list_pending('bob')] == ['stream-msg']

            # Consuming the stream runs `SetFinalResult` and acknowledges delivered messages.
            async with agent.run_stream('go') as streamed:
                output = await streamed.get_output()
            assert output == 'streamed-ok'
            assert _peer_texts(streamed.all_messages()) == ['a:stream-msg']
            assert await net.list_pending('bob') == []


def _report_owner(monkeypatch: pytest.MonkeyPatch, directory: Path, uid: int) -> None:
    """Make `Path.lstat` report `uid` as the owner of `directory`, which only root could arrange for real."""
    real_lstat = Path.lstat

    def lstat(path: Path) -> os.stat_result:
        result = real_lstat(path)
        owner = uid if path == directory else result.st_uid
        return os.stat_result((*result[:4], owner, *result[5:10]))

    monkeypatch.setattr(Path, 'lstat', lstat)


async def test_sqlite_refuses_parent_directory_owned_by_another_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a VCR test: pure storage, with no model request."""
    parent = tmp_path / 'theirs'
    parent.mkdir(mode=0o755)
    _report_owner(monkeypatch, parent, os.geteuid() + 1)
    with pytest.raises(UserError, match='directory not owned by current user or root'):
        await SqlitePeerNetwork(parent / 'peers.sqlite').register('alice')
    assert not (parent / 'peers.sqlite').exists()


async def test_sqlite_accepts_root_owned_parent_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a VCR test: pure storage, with no model request."""
    parent = tmp_path / 'system'
    parent.mkdir(mode=0o755)
    _report_owner(monkeypatch, parent, 0)
    await SqlitePeerNetwork(parent / 'peers.sqlite').register('alice')
    assert (parent / 'peers.sqlite').is_file()


@pytest.mark.parametrize('initialized', [False, True])
async def test_sqlite_refuses_database_replaced_while_opening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, initialized: bool
) -> None:
    """Not a VCR test: pure storage, with no model request."""
    db_path = tmp_path / 'priv' / 'peers.sqlite'
    net = SqlitePeerNetwork(db_path)
    if initialized:
        await net.register('alice')
    other = tmp_path / 'other.sqlite'
    other.touch(mode=0o600)
    real_connect = sqlite3.connect
    opened: list[sqlite3.Connection] = []

    def swap_then_connect(database: str, *, timeout: float, isolation_level: None) -> sqlite3.Connection:
        other.replace(db_path)
        opened.append(real_connect(database, timeout=timeout, isolation_level=isolation_level, check_same_thread=False))
        return opened[-1]

    monkeypatch.setattr(sqlite3, 'connect', swap_then_connect)
    with pytest.raises(UserError, match='replaced while it was being opened'):
        await net.register('bob')
    assert db_path.stat().st_size == 0
    with pytest.raises(sqlite3.ProgrammingError, match='closed database'):
        opened[0].execute('SELECT 1')


async def test_sqlite_refuses_database_that_is_not_a_regular_file(tmp_path: Path) -> None:
    """Not a VCR test: pure storage, with no model request."""
    db_path = tmp_path / 'priv' / 'peers.sqlite'
    net = SqlitePeerNetwork(db_path)
    await net.register('alice')
    db_path.unlink()
    db_path.mkdir(mode=0o700)
    with pytest.raises(UserError, match='not a regular file'):
        await net.list_pending('alice')


async def test_sqlite_permissions_symlinks_scrubbing_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(UserError, match='Network limits must be positive'):
        SqlitePeerNetwork(tmp_path / 'bad.sqlite', max_pending=0)
    with pytest.raises(UserError, match='`claim_ttl_seconds` must be positive'):
        SqlitePeerNetwork(tmp_path / 'bad.sqlite', claim_ttl_seconds=0)
    with pytest.raises(UserError, match='Network limits must be positive'):
        InMemoryPeerNetwork(max_message_bytes=0)
    with pytest.raises(UserError, match='`claim_ttl_seconds` must be positive'):
        InMemoryPeerNetwork(claim_ttl_seconds=-1)

    # Refuse symlink database path or symlink parent directory
    target = tmp_path / 'real.sqlite'
    target.write_text('')
    link = tmp_path / 'link.sqlite'
    link.symlink_to(target)
    sym_net = SqlitePeerNetwork(link)
    with pytest.raises(UserError, match='Refusing symlink'):
        await sym_net.register('alice')

    parent_target = tmp_path / 'real_dir'
    parent_target.mkdir(mode=0o700)
    parent_link = tmp_path / 'link_dir'
    parent_link.symlink_to(parent_target)
    with pytest.raises(UserError, match='Refusing symlink'):
        await SqlitePeerNetwork(parent_link / 'peers.sqlite').register('alice')

    # A symlink further up than the parent directory is allowed: only the database path and its parent are checked.
    # Ancestors are not walked because macOS resolves `/var` and `/tmp` through symlinks, so refusing a symlinked
    # ancestor would refuse common paths such as `tempfile` paths there.
    ancestor_target = tmp_path / 'real_ancestor'
    ancestor_target.mkdir(mode=0o700)
    ancestor_link = tmp_path / 'ancestor_link'
    ancestor_link.symlink_to(ancestor_target)
    ancestor_db = ancestor_link / 'inner' / 'peers.sqlite'
    ancestor_net = SqlitePeerNetwork(ancestor_db)
    await ancestor_net.register('alice')
    assert await ancestor_net.list_pending('alice') == []
    assert (ancestor_target / 'inner' / 'peers.sqlite').is_file()

    # Refuse an existing group/world-writable parent directory, sticky (like `/tmp`) or not
    for mode in (0o777, 0o1777):
        writable_dir = tmp_path / f'shared_dir_{mode:o}'
        writable_dir.mkdir()
        writable_dir.chmod(mode)
        try:
            with pytest.raises(UserError, match='group- or world-writable'):
                await SqlitePeerNetwork(writable_dir / 'peers.sqlite').register('alice')
        finally:
            writable_dir.chmod(0o700)

    # Refuse a WAL sidecar another user owns
    real_lstat = os.lstat

    def lstat(path: str | os.PathLike[str]) -> os.stat_result:
        result = real_lstat(path)
        owner = result.st_uid + 1 if os.fspath(path).endswith('-wal') else result.st_uid
        return os.stat_result((*result[:4], owner, *result[5:10]))

    monkeypatch.setattr(os, 'lstat', lstat)
    with pytest.raises(UserError, match='file not owned by current user'):
        await SqlitePeerNetwork(tmp_path / 'sidecar' / 'peers.sqlite').register('alice')
    monkeypatch.setattr(os, 'lstat', real_lstat)

    db_path = tmp_path / 'priv' / 'peers.sqlite'
    net = SqlitePeerNetwork(db_path)
    assert net.path == db_path
    await net.register('alice')
    assert stat.S_IMODE(db_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(db_path.stat().st_mode) == 0o600

    # Reopening refuses a database whose permissions were loosened or whose owner changed
    db_path.chmod(0o644)
    try:
        with pytest.raises(UserError, match='accessible to other users'):
            await net.list_pending('alice')
    finally:
        db_path.chmod(0o600)

    orig_geteuid = os.geteuid
    monkeypatch.setattr(os, 'geteuid', lambda: orig_geteuid() + 1)
    with pytest.raises(UserError, match='not owned by current user'):
        await net.list_pending('alice')
    # A root-owned parent directory passes, so the database file's own owner check is what refuses here.
    _report_owner(monkeypatch, db_path.parent, 0)
    with pytest.raises(UserError, match='database not owned by current user'):
        await SqlitePeerNetwork(tmp_path / 'priv' / 'foreign.sqlite').register('bob')
    monkeypatch.setattr(os, 'geteuid', orig_geteuid)

    # Reopening also refuses if the database path was replaced with a symlink after init
    replaced_path = tmp_path / 'priv' / 'replaced.sqlite'
    replaced_net = SqlitePeerNetwork(replaced_path)
    await replaced_net.register('alice')
    replaced_path.unlink()
    replaced_path.symlink_to(target)
    with pytest.raises(UserError, match='Refusing symlink'):
        await replaced_net.list_pending('alice')

    # Reopening also refuses if the parent directory was replaced with a symlink after init
    priv_dir = db_path.parent
    priv_moved = tmp_path / 'priv_moved'
    priv_dir.rename(priv_moved)
    priv_dir.symlink_to(priv_moved)
    try:
        with pytest.raises(UserError, match='Refusing symlink'):
            await net.list_pending('alice')
    finally:
        priv_dir.unlink()
        priv_moved.rename(priv_dir)

    # Verify acknowledged message bodies are scrubbed across BOTH peer_messages AND peer_take_batches BEFORE release
    await net.deliver(
        sender=PeerSender(id='s', handle='s'), recipient='alice', text='TOP_SECRET_BODY', idempotency_key='k1'
    )
    ep = net.endpoint('alice')
    batch = await ep.take('R1', read_key='1')
    await ep.acknowledge('R1', [m.id for m in batch.messages], claim_token=batch.claim_token)

    with closing(sqlite3.connect(db_path)) as conn:
        msg_row = conn.execute('SELECT text FROM peer_messages WHERE recipient = ?', ('alice',)).fetchone()
        batch_row = conn.execute(
            'SELECT message_ids_json FROM peer_take_batches WHERE recipient = ?', ('alice',)
        ).fetchone()
    assert msg_row is not None and batch_row is not None
    assert str(msg_row[0]) == ''
    assert 'TOP_SECRET_BODY' not in str(batch_row[0])
    await ep.release('R1', claim_token=batch.claim_token)

    # Reopening an existing v1 database succeeds, while a newer schema version (> 1) is refused.
    reopened = SqlitePeerNetwork(db_path)
    assert await reopened.list_pending('alice') == []
    future_path = tmp_path / 'priv' / 'future.sqlite'
    future_net = SqlitePeerNetwork(future_path)
    await future_net.register('alice')
    with closing(sqlite3.connect(future_path)) as conn:
        conn.execute('PRAGMA user_version = 2')
        conn.commit()
    with pytest.raises(UserError, match='Unsupported SqlitePeerNetwork schema version 2'):
        await SqlitePeerNetwork(future_path).list_pending('alice')

    # Resuming a real suspended response does not inject peer messages into the continuation request;
    # the message stays pending across an immediate end and is delivered once on the next non-suspended request.
    bg_net = InMemoryPeerNetwork()
    await bg_net.deliver(
        sender=PeerSender(id='a', handle='a'), recipient='bob', text='while-paused', idempotency_key='k1'
    )
    seen_texts_per_request: list[str] = []

    def bg_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_texts_per_request.append(
            '\n'.join(
                str(p.content)
                for m in messages
                if isinstance(m, ModelRequest)
                for p in m.parts
                if isinstance(p, UserPromptPart)
            )
        )
        return ModelResponse(parts=[TextPart(f'turn-{len(seen_texts_per_request)}')])

    bg_agent = Agent(
        FunctionModel(bg_model, stream_function=_stream_fn(bg_model)),
        name='bob',
        capabilities=[Peers(bg_net, tools=())],
    )
    suspended_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('start')]),
        ModelResponse(parts=[TextPart('partial')], provider_response_id='bg-job-1', state='suspended'),
    ]
    resumed = await bg_agent.run(message_history=suspended_history)
    assert 'while-paused' not in seen_texts_per_request[0]
    assert _peer_texts(resumed.all_messages()) == []
    assert [m.text for m in await bg_net.list_pending('bob')] == ['while-paused']

    next_run = await bg_agent.run('follow-up')
    assert _peer_texts(next_run.all_messages()) == ['a:while-paused']
    assert await bg_net.list_pending('bob') == []


async def test_peers_validation_errors(tmp_path: Path) -> None:
    sqlite_net = SqlitePeerNetwork(tmp_path / 'p.sqlite')
    assert Peers(sqlite_net).tools == PEER_TOOL_NAMES
    with pytest.raises(UserError, match='`max_received_per_request` must be positive'):
        Peers(sqlite_net, max_received_per_request=0)
    with pytest.raises(UserError, match='`tools` must be a sequence of tool names'):
        Peers(sqlite_net, tools=False)  # pyright: ignore[reportArgumentType]
    with pytest.raises(UserError, match='`tools` must be a sequence of tool names'):
        Peers(sqlite_net, tools='list_peers')
    with pytest.raises(UserError, match='Unknown peer tool'):
        Peers(sqlite_net, tools=['unknown_tool'])
    assert Peers(sqlite_net, defer_loading=True).defer_loading is True
    with pytest.raises(UserError, match='resolver returned an empty address'):
        agent = Agent(
            FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
            name='a',
            capabilities=[Peers(InMemoryPeerNetwork(), address=lambda ctx: '')],
        )
        await agent.run('hi')

    # Unbound custom PeerNetwork without address or agent name
    class _MinimalNet:
        def endpoint(self, address: str) -> PeerEndpoint:
            raise AssertionError('not reached')  # pragma: no cover

    assert isinstance(_MinimalNet(), PeerNetwork)
    with pytest.raises(UserError, match='needs a static `address`'):
        Agent(FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')])), capabilities=[Peers(_MinimalNet())])

    # Peers.combine agrees on identical instances
    mem = InMemoryPeerNetwork()
    cap = Peers(mem, address='alice')
    assert Peers.combine([cap, cap]) is cap


async def test_ambiguous_handle_triggers_model_retry() -> None:
    # Ambiguous handle in a custom PeerNetwork triggers ModelRetry asking for id
    class _AmbiguousEndpoint:
        async def list_peers(self) -> list[PeerInfo]:
            return [PeerInfo(id='id-1', handle='dup'), PeerInfo(id='id-2', handle='dup')]

        async def send(
            self, recipient: str, text: str, *, idempotency_key: str, reply_to: str | None = None
        ) -> PeerDelivery:  # pragma: no cover
            raise AssertionError

        async def take(self, run_id: str, *, read_key: str, limit: int | None = None):
            from pydantic_ai_harness.peers import PeerMessageBatch

            return PeerMessageBatch()

        async def acknowledge(
            self, run_id: str, message_ids: Sequence[str], *, claim_token: str | None = None
        ) -> None:  # pragma: no cover
            pass

        async def release(self, run_id: str, *, claim_token: str | None = None) -> None:
            pass

    class _AmbiguousNet:
        def endpoint(self, address: str) -> PeerEndpoint:
            return _AmbiguousEndpoint()

    calls = {'n': 0}

    def ambig_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls['n'] += 1
        if calls['n'] == 1:
            return ModelResponse(parts=[ToolCallPart('send_message', {'to': 'dup', 'text': 'hi'}, tool_call_id='tc1')])
        return ModelResponse(parts=[TextPart('handled')])

    ambig_agent = Agent(
        FunctionModel(ambig_model, stream_function=_stream_fn(ambig_model)),
        name='sender',
        capabilities=[Peers(_AmbiguousNet())],
    )
    res = await ambig_agent.run('send')
    assert any(
        'Multiple peers share handle' in str(part.content)
        for msg in res.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    )


async def test_tokenless_endpoint_and_unregister_reuse() -> None:
    # Tokenless custom PeerEndpoint (claim_token=None) still tracks read lifecycle and releases on run end
    released: list[tuple[str, str | None]] = []
    take_keys: list[str] = []

    class _TokenlessEndpoint:
        async def list_peers(self) -> list[PeerInfo]:  # pragma: no cover
            return []

        async def send(
            self, recipient: str, text: str, *, idempotency_key: str, reply_to: str | None = None
        ) -> PeerDelivery:  # pragma: no cover
            raise AssertionError

        async def take(self, run_id: str, *, read_key: str, limit: int | None = None):
            from pydantic_ai_harness.peers import PeerMessageBatch

            take_keys.append(read_key)
            return PeerMessageBatch(messages=(), claim_token=None)

        async def acknowledge(
            self, run_id: str, message_ids: Sequence[str], *, claim_token: str | None = None
        ) -> None:  # pragma: no cover
            pass

        async def release(self, run_id: str, *, claim_token: str | None = None) -> None:
            released.append((run_id, claim_token))

    class _TokenlessNet:
        def endpoint(self, address: str) -> PeerEndpoint:
            return _TokenlessEndpoint()

    tokenless_agent = Agent(
        FunctionModel(
            lambda m, i: ModelResponse(parts=[TextPart('ok')]),
            stream_function=_stream_fn(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
        ),
        name='worker',
        capabilities=[Peers(_TokenlessNet(), tools=())],
    )
    await tokenless_agent.run('hi', run_id='run-tokenless')
    assert len(take_keys) == 2  # both before_model_request and after_node_run executed
    assert released == [('run-tokenless', None)]

    # Unregistering an address on InMemoryPeerNetwork allows a new Agent instance to reuse it
    reuse_net = InMemoryPeerNetwork()
    Agent(
        FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
        name='reusable',
        capabilities=[Peers(reuse_net)],
    )
    await reuse_net.unregister('reusable')
    reused = Agent(
        FunctionModel(
            lambda m, i: ModelResponse(parts=[TextPart('ok')]),
            stream_function=_stream_fn(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
        ),
        name='reusable',
        capabilities=[Peers(reuse_net)],
    )
    await reuse_net.deliver(
        sender=PeerSender(id='a', handle='a'), recipient='reusable', text='after-unreg', idempotency_key='k1'
    )
    reuse_res = await reused.run('hi')
    assert _peer_texts(reuse_res.all_messages()) == ['a:after-unreg']


async def test_sqlite_adds_the_priority_column_to_a_1_0_database(tmp_path: Path) -> None:
    """Not a VCR test: pure storage, with no model request."""
    path = tmp_path / 'peers.sqlite'
    sender = PeerSender(id='s', handle='s')
    await SqlitePeerNetwork(path).deliver(sender=sender, recipient='bob', text='old', idempotency_key='k1')
    with closing(sqlite3.connect(path)) as conn:
        conn.execute('ALTER TABLE peer_messages DROP COLUMN priority')
        conn.commit()
    net = SqlitePeerNetwork(path)
    await net.deliver(sender=sender, recipient='bob', text='new', idempotency_key='k2', priority='when_idle')
    assert [(m.text, m.priority) for m in await net.list_pending('bob')] == [('old', 'asap'), ('new', 'when_idle')]
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute('PRAGMA user_version').fetchone() == (1,), 'a 1.0 process can still open it'


async def test_sqlite_explicit_registration_and_bounded_dedup(tmp_path: Path) -> None:
    # SqlitePeerNetwork uses explicit register()/unregister() so departed processes do not stay discoverable
    db = tmp_path / 'explicit.sqlite'
    net = SqlitePeerNetwork(db)
    # Pre-deliver to bob before register() to cover upgrading an unregistered mailbox row
    await net.deliver(sender=PeerSender(id='host', handle='host'), recipient='bob', text='early', idempotency_key='k0')
    await net.register('alice')
    await net.register('bob')

    alice_calls = {'n': 0}

    def alice_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        alice_calls['n'] += 1
        if alice_calls['n'] == 1:
            return ModelResponse(parts=[ToolCallPart('list_peers', {}, tool_call_id='tc1')])
        if alice_calls['n'] == 2:
            return ModelResponse(
                parts=[ToolCallPart('send_message', {'to': 'bob', 'text': 'hello-sqlite'}, tool_call_id='tc2')]
            )
        return ModelResponse(parts=[TextPart('done')])

    alice = Agent(
        FunctionModel(alice_model, stream_function=_stream_fn(alice_model)),
        name='alice',
        capabilities=[Peers(net)],
    )
    bob = Agent(
        FunctionModel(
            lambda m, i: ModelResponse(parts=[TextPart('got-it')]),
            stream_function=_stream_fn(lambda m, i: ModelResponse(parts=[TextPart('got-it')])),
        ),
        name='bob',
        capabilities=[Peers(net)],
    )
    await alice.run('find and message bob')
    bob_res = await bob.run('check')
    assert _peer_texts(bob_res.all_messages()) == ['host:early', 'alice:hello-sqlite']

    # Reusing an unregistered address on InMemoryPeerNetwork with a pending message preserves the message
    pre_mem = InMemoryPeerNetwork()
    await pre_mem.deliver(
        sender=PeerSender(id='s', handle='s'), recipient='pre-alice', text='before-reg', idempotency_key='k0'
    )
    await pre_mem.register('pre-alice')
    assert [m.text for m in await pre_mem.list_pending('pre-alice')] == ['before-reg']

    # Bounded dedup per mailbox and monotonic epoch fencing across idle unregistered mailbox pruning
    kinds = ('memory', 'sqlite') if sys.platform == 'win32' else ('memory', 'sqlite', 'socket')
    for kind in kinds:
        async with _open_network(kind, tmp_path / f'bounded-{kind}', max_pending=2) as bounded:
            await bounded.register('reg-tenant')
            await bounded.register('other-tenant')
            ep = bounded.endpoint('reg-tenant')
            other_ep = bounded.endpoint('other-tenant')
            for idx in range(10):
                await bounded.deliver(
                    sender=PeerSender(id='s', handle='s'),
                    recipient='reg-tenant',
                    text=f'm{idx}',
                    idempotency_key=f'k{idx}',
                )
                batch = await ep.take(f'R{idx}', read_key='1')
                await ep.acknowledge(f'R{idx}', [m.id for m in batch.messages], claim_token=batch.claim_token)
                await ep.release(f'R{idx}', claim_token=batch.claim_token)
            # Activity on another tenant does not evict reg-tenant's dedup window (capped at max_pending * 4 = 8)
            for idx in range(10):
                await bounded.deliver(
                    sender=PeerSender(id='s', handle='s'),
                    recipient='other-tenant',
                    text=f'o{idx}',
                    idempotency_key=f'ok{idx}',
                )
                ob = await other_ep.take(f'OR{idx}', read_key='1')
                await other_ep.acknowledge(f'OR{idx}', [m.id for m in ob.messages], claim_token=ob.claim_token)
                await other_ep.release(f'OR{idx}', claim_token=ob.claim_token)

            if isinstance(bounded, SqlitePeerNetwork):
                with closing(sqlite3.connect(bounded.path)) as conn:
                    row = conn.execute(
                        'SELECT COUNT(*) FROM peer_messages WHERE recipient = ?', ('reg-tenant',)
                    ).fetchone()
                assert row is not None and int(row[0]) == 8

            # Recent key k9 is still deduplicated (not re-queued), whereas oldest key k0 was pruned from the dedup window
            dup_recent = await bounded.deliver(
                sender=PeerSender(id='s', handle='s'), recipient='reg-tenant', text='m9', idempotency_key='k9'
            )
            assert dup_recent.status == 'delivered'
            assert await bounded.list_pending('reg-tenant') == []
            pruned_old = await bounded.deliver(
                sender=PeerSender(id='s', handle='s'), recipient='reg-tenant', text='m0', idempotency_key='k0'
            )
            assert pruned_old.status == 'queued'
            assert await bounded.clear_pending('reg-tenant') == 1

            # Reclaiming an idle unregistered mailbox drops its dedup history while keeping fencing epochs monotonic
            await bounded.deliver(
                sender=PeerSender(id='s', handle='s'), recipient='ephemeral', text='once', idempotency_key='eph-1'
            )
            ep_eph = bounded.endpoint('ephemeral')
            b_old = await ep_eph.take('same-run', read_key='1')
            assert [m.text for m in b_old.messages] == ['once']
            await ep_eph.acknowledge('same-run', [m.id for m in b_old.messages], claim_token=b_old.claim_token)
            # While the claim is still active, retrying the same idempotency key is deduplicated.
            dup_while_live = await bounded.deliver(
                sender=PeerSender(id='s', handle='s'), recipient='ephemeral', text='once', idempotency_key='eph-1'
            )
            assert dup_while_live.status == 'delivered'
            assert await bounded.list_pending('ephemeral') == []
            await ep_eph.release('same-run', claim_token=b_old.claim_token)
            # After release with no pending messages, reclaiming and re-taking still advances the fencing epoch.
            b_new = await ep_eph.take('same-run', read_key='1')
            assert b_new.claim_token != b_old.claim_token
            await ep_eph.release('same-run', claim_token=b_old.claim_token)
            contender = await ep_eph.take('other-run', read_key='1')
            assert contender.claim_token is None
            await ep_eph.release('same-run', claim_token=b_new.claim_token)

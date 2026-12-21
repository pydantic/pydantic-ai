"""Conformance, multi-tenant, lifecycle, fencing, lease-TTL, security, and SQLite tests for `PeerNetwork` and `Peers`."""

from __future__ import annotations

import asyncio
import os
import stat
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import anyio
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
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import RetryModelRequest, UserError
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness._warn import HarnessDeprecationWarning
from pydantic_ai_harness.peers import (
    InMemoryPeerNetwork,
    LocalPeerInbox,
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


def _make_network(
    kind: str,
    tmp_path: Path,
    *,
    allow_discover: Callable[[str, str], bool] | None = None,
    allow_send: Callable[[str, str], bool] | None = None,
    claim_ttl_seconds: float | None = None,
    max_pending: int = 50,
    max_message_bytes: int = 16_384,
) -> InMemoryPeerNetwork | SqlitePeerNetwork:
    if kind == 'memory':
        return InMemoryPeerNetwork(
            allow_discover=allow_discover,
            allow_send=allow_send,
            claim_ttl_seconds=claim_ttl_seconds,
            max_pending=max_pending,
            max_message_bytes=max_message_bytes,
        )
    return SqlitePeerNetwork(
        tmp_path / 'peers.sqlite',
        allow_discover=allow_discover,
        allow_send=allow_send,
        claim_ttl_seconds=claim_ttl_seconds,
        max_pending=max_pending,
        max_message_bytes=max_message_bytes,
    )


@pytest.mark.parametrize('kind', ['memory', 'sqlite'])
class TestPeerNetworkConformance:
    """Identical contract tests verifying full parity between `InMemoryPeerNetwork` and `SqlitePeerNetwork`."""

    async def test_keyed_take_replay_including_after_ack_and_empty_batch(self, kind: str, tmp_path: Path) -> None:
        net = _make_network(kind, tmp_path)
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
        net = _make_network(kind, tmp_path)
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

        net = _make_network(kind, tmp_path, claim_ttl_seconds=10.0)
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
        net = _make_network(kind, tmp_path)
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

        net = _make_network(kind, tmp_path, allow_discover=same_org, allow_send=same_org)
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

    async def test_concurrent_multi_tenant_single_agent_and_endpoint_factory(self, kind: str, tmp_path: Path) -> None:
        @dataclass
        class TenantDeps:
            org_id: str

        net = _make_network(kind, tmp_path)
        await net.deliver(
            sender=PeerSender(id='u1', handle='u1'), recipient='acme:c1', text='ACME_SECRET', idempotency_key='k1'
        )
        await net.deliver(
            sender=PeerSender(id='u2', handle='u2'), recipient='beta:c1', text='BETA_SECRET', idempotency_key='k2'
        )

        def ok_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('ok')])

        # Both address= resolver AND direct endpoint factory work cleanly with concurrent tenants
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

        # Endpoint factory form: Peers(lambda ctx: net.endpoint(...))
        await net.deliver(
            sender=PeerSender(id='u3', handle='u3'), recipient='gamma:c9', text='FACTORY_MSG', idempotency_key='k3'
        )
        factory_agent = Agent(
            FunctionModel(ok_model, stream_function=_stream_fn(ok_model)),
            deps_type=TenantDeps,
            capabilities=[Peers(lambda ctx: net.endpoint(f'{ctx.deps.org_id}:{ctx.conversation_id}'), tools=())],
        )
        r_gamma = await factory_agent.run('hi', deps=TenantDeps('gamma'), conversation_id='c9')
        assert _peer_texts(r_gamma.all_messages()) == ['u3:FACTORY_MSG']

    async def test_receive_only_and_tool_subset_selection(self, kind: str, tmp_path: Path) -> None:
        net = _make_network(kind, tmp_path)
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
        net = _make_network(kind, tmp_path)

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
            yield {0: DeltaToolCall(name=tc.tool_name, json_args=tc.args_as_json_str(), tool_call_id=tc.tool_call_id)}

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
        net = _make_network(kind, tmp_path)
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

    async def test_retry_model_request_does_not_prematurely_ack(self, kind: str, tmp_path: Path) -> None:
        net = _make_network(kind, tmp_path)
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

    async def test_model_error_and_cancellation_preserve_unacked_messages(self, kind: str, tmp_path: Path) -> None:
        net = _make_network(kind, tmp_path)
        await net.deliver(sender=PeerSender(id='a', handle='a'), recipient='bob', text='keep-me', idempotency_key='k1')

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
        net = _make_network(kind, tmp_path, max_pending=2, max_message_bytes=10)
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

        d1 = await net.deliver(sender=PeerSender(id='a', handle='a'), recipient='bob', text='1', idempotency_key='k1')
        d1_dup = await net.deliver(
            sender=PeerSender(id='a', handle='a'), recipient='bob', text='1', idempotency_key='k1'
        )
        d2 = await net.deliver(sender=PeerSender(id='a', handle='a'), recipient='bob', text='2', idempotency_key='k2')
        d3 = await net.deliver(sender=PeerSender(id='a', handle='a'), recipient='bob', text='3', idempotency_key='k3')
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
        net = _make_network(kind, tmp_path)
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
        net = _make_network(kind, tmp_path)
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

    # Refuse an existing group/world-writable non-sticky parent directory
    writable_dir = tmp_path / 'shared_dir'
    writable_dir.mkdir()
    writable_dir.chmod(0o777)
    try:
        with pytest.raises(UserError, match='group- or world-writable'):
            await SqlitePeerNetwork(writable_dir / 'peers.sqlite').register('alice')
    finally:
        writable_dir.chmod(0o700)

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
    with pytest.raises(UserError, match='not owned by current user'):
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

    # Verify acknowledged message bodies are scrubbed across BOTH peer_messages AND peer_take_batches BEFORE release
    await net.deliver(
        sender=PeerSender(id='s', handle='s'), recipient='alice', text='TOP_SECRET_BODY', idempotency_key='k1'
    )
    ep = net.endpoint('alice')
    batch = await ep.take('R1', read_key='1')
    await ep.acknowledge('R1', [m.id for m in batch.messages], claim_token=batch.claim_token)

    def _read_scrubbed_before_release() -> tuple[str, str]:
        with net._open_conn() as conn:  # pyright: ignore[reportPrivateUsage]
            msg_row = conn.execute('SELECT text FROM peer_messages WHERE recipient = ?', ('alice',)).fetchone()
            batch_row = conn.execute(
                'SELECT message_ids_json FROM peer_take_batches WHERE recipient = ?', ('alice',)
            ).fetchone()
            assert msg_row is not None and batch_row is not None
            return str(msg_row['text']), str(batch_row['message_ids_json'])

    msg_text, batch_payload = await anyio.to_thread.run_sync(_read_scrubbed_before_release)
    assert msg_text == ''
    assert 'TOP_SECRET_BODY' not in batch_payload
    await ep.release('R1', claim_token=batch.claim_token)

    # Sidecar chmod on a path without -wal/-shm, and with a symlink sidecar, are safe no-ops
    from pydantic_ai_harness.peers._sqlite import _chmod_sidecars  # pyright: ignore[reportPrivateUsage]

    no_sc = tmp_path / 'no_sidecars.sqlite'
    await anyio.to_thread.run_sync(_chmod_sidecars, no_sc)
    wal_link = Path(f'{no_sc}-wal')
    wal_link.symlink_to(target)
    await anyio.to_thread.run_sync(_chmod_sidecars, no_sc)

    # Resuming a suspended background response skips taking peer messages
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.usage import RunUsage

    skip_net = InMemoryPeerNetwork()
    await skip_net.deliver(sender=PeerSender(id='a', handle='a'), recipient='bob', text='wait', idempotency_key='k1')
    skip_cap = Peers(skip_net, address='bob', tools=())
    fake_ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='r-skip')
    suspended_rc = ModelRequestContext(
        model=TestModel(),
        messages=[],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )

    def _always_true(_rc: ModelRequestContext) -> bool:
        return True

    monkeypatch.setattr('pydantic_ai_harness.peers._capability.resumes_suspended_response', _always_true)
    await skip_cap.before_model_request(fake_ctx, suspended_rc)
    assert [m.text for m in await skip_net.list_pending('bob')] == ['wait']


async def test_peers_validation_errors_and_ambiguous_handle(tmp_path: Path) -> None:
    sqlite_net = SqlitePeerNetwork(tmp_path / 'p.sqlite')
    with pytest.raises(UserError, match='`max_received_per_request` must be positive'):
        Peers(sqlite_net, max_received_per_request=0)
    with pytest.raises(UserError, match='`tools` must be a sequence of tool names'):
        Peers(sqlite_net, tools=False)  # type: ignore[call-overload]
    with pytest.raises(UserError, match='`tools` must be a sequence of tool names'):
        Peers(sqlite_net, tools='list_peers')
    with pytest.raises(UserError, match='Unknown peer tool'):
        Peers(sqlite_net, tools=['unknown_tool'])
    with pytest.raises(UserError, match='`inbox=` cannot be passed with a `PeerNetwork`'):
        Peers(sqlite_net, inbox=LocalPeerInbox())  # type: ignore[call-overload]
    assert Peers(sqlite_net, defer_loading=True).defer_loading is True
    with pytest.raises(UserError, match='endpoint factory already resolves'):
        Peers(lambda ctx: sqlite_net.endpoint('a'), address='a')  # type: ignore[call-overload]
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

    # Custom PeerConnection rejects address=, max_received_per_request=, tools=() without inbox
    class _ConnOnly:
        async def peers(self) -> list[PeerInfo]:  # pragma: no cover
            return []

        async def send(
            self, recipient: str, text: str, *, key: str, reply_to: str | None = None
        ) -> PeerDelivery:  # pragma: no cover
            raise AssertionError

    with pytest.raises(UserError, match=r'`Peers\(address=\.\.\.\)` requires a `PeerNetwork`'):
        Peers(_ConnOnly(), address='a')  # type: ignore[call-overload]
    with pytest.raises(UserError, match='`max_received_per_request` requires a `PeerNetwork`'):
        Peers(_ConnOnly(), max_received_per_request=1)  # type: ignore[call-overload]
    with pytest.raises(UserError, match=r'`Peers\(connection, tools=\(\)\)` requires an `inbox=`'):
        Peers(_ConnOnly(), tools=())  # type: ignore[call-overload]

    # Peers.combine agrees on identical instances
    mem = InMemoryPeerNetwork()
    cap = Peers(mem, address='alice')
    assert Peers.combine([cap, cap]) is cap

    # Dynamic address resolver cannot combine with deprecated inbox=
    with pytest.warns(HarnessDeprecationWarning), pytest.raises(UserError, match='cannot be combined with a dynamic'):
        Agent(
            FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
            name='a',
            capabilities=[
                Peers(InMemoryPeerNetwork(), address=lambda ctx: 'a', inbox=LocalPeerInbox())  # pyright: ignore[reportDeprecated]
            ],
        )

    # Pre-registered InMemoryPeerNetwork member rejects a different deprecated inbox=
    pre_net = InMemoryPeerNetwork()
    await pre_net.register('existing')
    with pytest.warns(HarnessDeprecationWarning), pytest.raises(UserError, match='already in use'):
        Agent(
            FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
            name='existing',
            capabilities=[Peers(pre_net, inbox=LocalPeerInbox())],  # pyright: ignore[reportDeprecated]
        )


async def test_ambiguous_handle_tokenless_endpoint_and_cancel_safety() -> None:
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

    calls = {'n': 0}

    def ambig_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls['n'] += 1
        if calls['n'] == 1:
            return ModelResponse(parts=[ToolCallPart('send_message', {'to': 'dup', 'text': 'hi'}, tool_call_id='tc1')])
        return ModelResponse(parts=[TextPart('handled')])

    def _ambig_ep(ctx: RunContext[None]) -> PeerEndpoint:
        return _AmbiguousEndpoint()

    ambig_agent = Agent(
        FunctionModel(ambig_model, stream_function=_stream_fn(ambig_model)),
        deps_type=type(None),
        capabilities=[Peers(_ambig_ep)],
    )
    res = await ambig_agent.run('send')
    assert any(
        'Multiple peers share handle' in str(part.content)
        for msg in res.all_messages()
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    )


async def test_tokenless_endpoint_and_cancel_safety(monkeypatch: pytest.MonkeyPatch) -> None:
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

    def _tokenless_ep(ctx: RunContext[None]) -> PeerEndpoint:
        return _TokenlessEndpoint()

    tokenless_agent = Agent(
        FunctionModel(
            lambda m, i: ModelResponse(parts=[TextPart('ok')]),
            stream_function=_stream_fn(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
        ),
        deps_type=type(None),
        capabilities=[Peers(_tokenless_ep, tools=())],
    )
    await tokenless_agent.run('hi', run_id='run-tokenless')
    assert len(take_keys) == 2  # both before_model_request and after_node_run executed
    assert released == [('run-tokenless', None)]

    # Cancelling InMemoryPeerNetwork._take during await does not leak owner_run_id
    cancel_net = InMemoryPeerNetwork()
    await cancel_net.register('bob')
    member = cancel_net._members['bob']  # pyright: ignore[reportPrivateUsage]

    async def _cancelling_pending() -> list[object]:
        raise asyncio.CancelledError('cancelled during pending read')

    monkeypatch.setattr(member.inbox, 'pending', _cancelling_pending)
    with pytest.raises(asyncio.CancelledError):
        await cancel_net.endpoint('bob').take('R-cancel', read_key='1')
    assert member.owner_run_id is None

    # Passing a PeerEndpoint directly to Peers(endpoint) receives messages and rejects extra address/inbox args
    direct_net = InMemoryPeerNetwork()
    bob_ep = await direct_net.register('bob')
    with pytest.raises(UserError, match='already bound to an address'):
        Peers(bob_ep, address='bob')  # type: ignore[call-overload]
    await direct_net.deliver(
        sender=PeerSender(id='a', handle='a'), recipient='bob', text='direct-ep', idempotency_key='k1'
    )
    direct_agent = Agent(
        FunctionModel(
            lambda m, i: ModelResponse(parts=[TextPart('ok')]),
            stream_function=_stream_fn(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
        ),
        capabilities=[Peers(bob_ep, tools=())],
    )
    direct_res = await direct_agent.run('hi')
    assert _peer_texts(direct_res.all_messages()) == ['a:direct-ep']
    assert await direct_net.list_pending('bob') == []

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


async def test_sqlite_static_auto_registration_custom_network_dispatch_and_bounded_dedup(tmp_path: Path) -> None:
    # Two agents built with Peers(SqlitePeerNetwork(...)) without manual register() discover and message each other
    db = tmp_path / 'auto.sqlite'
    net = SqlitePeerNetwork(db)
    # Pre-deliver to bob before Agent('bob') is built to cover upgrading an unregistered mailbox row
    await net.deliver(sender=PeerSender(id='host', handle='host'), recipient='bob', text='early', idempotency_key='k0')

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
    # Re-building an agent for an already-registered static address preserves host metadata
    await net.update('alice', title='Keep title')
    Agent(FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')])), name='alice', capabilities=[Peers(net)])
    assert (await net.endpoint('bob').list_peers())[0].title == 'Keep title'

    # Static registration queued before explicit register() lets explicit register() apply its metadata
    explicit_net = SqlitePeerNetwork(tmp_path / 'explicit.sqlite')
    Agent(
        FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
        name='quiet-peer',
        capabilities=[Peers(explicit_net)],
    )
    await explicit_net.register('quiet-peer', title='Explicit', accepts_messages=False)
    await explicit_net.register('observer')
    seen = await explicit_net.endpoint('observer').list_peers()
    assert [(p.id, p.title, p.accepts_messages) for p in seen] == [('quiet-peer', 'Explicit', False)]

    # Static registration failure is isolated per address: a conflicting queued address does not block later addresses
    await net.register('other-id', handle='taken-handle')
    Agent(
        FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
        name='taken-handle',
        capabilities=[Peers(net)],
    )
    Agent(
        FunctionModel(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
        name='after-conflict',
        capabilities=[Peers(net)],
    )
    # Unrelated peer's call succeeds and registers `after-conflict` while keeping `taken-handle` queued for itself
    assert any(p.id == 'after-conflict' for p in await net.endpoint('alice').list_peers())
    with pytest.raises(UserError, match='already in use'):
        await net.list_pending('taken-handle')

    await alice.run('find and message bob')
    bob_res = await bob.run('check')
    assert _peer_texts(bob_res.all_messages()) == ['host:early', 'alice:hello-sqlite']

    # Shape-based dispatch: a PeerNetwork that also exposes a host-level `peers()` method is not treated as legacy
    class _HostNetworkWithPeersMethod:
        def __init__(self, inner: InMemoryPeerNetwork) -> None:
            self._inner = inner

        def endpoint(self, address: str) -> PeerEndpoint:
            return self._inner.endpoint(address)

        async def peers(self) -> list[PeerInfo]:  # pragma: no cover
            return []

    inner = InMemoryPeerNetwork()
    await inner.deliver(
        sender=PeerSender(id='s', handle='s'), recipient='worker', text='ok-dispatch', idempotency_key='k1'
    )
    wrapped_agent = Agent(
        FunctionModel(
            lambda m, i: ModelResponse(parts=[TextPart('ok')]),
            stream_function=_stream_fn(lambda m, i: ModelResponse(parts=[TextPart('ok')])),
        ),
        name='worker',
        capabilities=[Peers(_HostNetworkWithPeersMethod(inner), tools=())],
    )
    wrapped_res = await wrapped_agent.run('go')
    assert _peer_texts(wrapped_res.all_messages()) == ['s:ok-dispatch']

    # Invalid object raises UserError instead of silently falling back to legacy
    with pytest.raises(UserError, match='`Peers` requires a `PeerNetwork`'):
        Peers(object())  # type: ignore[call-overload]

    # Reusing an unregistered address on InMemoryPeerNetwork with a pending message preserves the message
    pre_mem = InMemoryPeerNetwork()
    await pre_mem.deliver(
        sender=PeerSender(id='s', handle='s'), recipient='pre-alice', text='before-reg', idempotency_key='k0'
    )
    await pre_mem.register('pre-alice')
    assert [m.text for m in await pre_mem.list_pending('pre-alice')] == ['before-reg']

    # Bounded dedup per mailbox, epoch monotonicity across pruning, and detached-mailbox lock revalidation
    for kind in ('memory', 'sqlite'):
        bounded = _make_network(kind, tmp_path / f'bounded-{kind}', max_pending=2)
        await bounded.register('reg-tenant')
        ep = bounded.endpoint('reg-tenant')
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
        if isinstance(bounded, InMemoryPeerNetwork):
            # Per-mailbox bounded dedup: tenant B never evicts tenant A's entries
            assert len(bounded._members['reg-tenant'].acked_ids) == 8  # pyright: ignore[reportPrivateUsage]
            # Unregistered mailbox is reclaimed on release, AND recreating it advances the fencing epoch
            ep_eph = bounded.endpoint('ephemeral')
            b_old = await ep_eph.take('same-run', read_key='1')
            await ep_eph.release('same-run', claim_token=b_old.claim_token)
            assert 'ephemeral' not in bounded._members  # pyright: ignore[reportPrivateUsage]
            b_new = await ep_eph.take('same-run', read_key='1')
            assert b_new.claim_token != b_old.claim_token
            # Delayed release with the old token cannot release the recreated mailbox's claim
            await ep_eph.release('same-run', claim_token=b_old.claim_token)
            assert bounded._members['ephemeral'].owner_run_id == 'same-run'  # pyright: ignore[reportPrivateUsage]
            # Concurrent deliver() waiting on a mailbox pruned by release() revalidates and delivers to the new mailbox
            stale_box = bounded._members['ephemeral']  # pyright: ignore[reportPrivateUsage]

            async def _delayed_deliver() -> PeerDelivery:
                return await bounded.deliver(
                    sender=PeerSender(id='s', handle='s'),
                    recipient='ephemeral',
                    text='after-prune',
                    idempotency_key='k-race',
                )

            async with stale_box.lock:
                deliver_task = asyncio.create_task(_delayed_deliver())
                await anyio.lowlevel.checkpoint()
                stale_box.owner_run_id = None
                await bounded._prune_mailbox_if_idle('ephemeral', stale_box)  # pyright: ignore[reportPrivateUsage]
            race_delivery = await deliver_task
            assert race_delivery.status == 'queued'
            assert [m.text for m in await bounded.list_pending('ephemeral')] == ['after-prune']
        else:

            def _count_rows(sqlite_net: SqlitePeerNetwork = bounded) -> int:
                with sqlite_net._open_conn() as conn:  # pyright: ignore[reportPrivateUsage]
                    row = conn.execute(
                        'SELECT COUNT(*) AS c FROM peer_messages WHERE recipient = ?', ('reg-tenant',)
                    ).fetchone()
                    return int(row['c'])

            assert await anyio.to_thread.run_sync(_count_rows) == 8

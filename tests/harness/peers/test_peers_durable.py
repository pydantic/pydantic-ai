"""Durable execution tests for `Peers` (durable operations, suspension/eviction/teardown guards, DBOS)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import pytest

from pydantic_ai import Agent, ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.capabilities import CombinedCapability
from pydantic_ai.durable_exec import JSON_CODEC, DurabilityEngineSpec
from pydantic_ai.durable_exec._toolset import CallToolResult
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.peers import (
    InMemoryPeerNetwork,
    OutboundPeers,
    PeerDelivery,
    PeerEndpoint,
    PeerInfo,
    PeerOutbox,
    Peers,
    PeerSender,
    PeerSendRequest,
    SqlitePeerNetwork,
    read_peer_message,
)
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN
from tests.harness._legacy_durable_wrappers import (
    LEGACY_DURABLE_WRAPPERS,
    LegacyDurableWrapper,
    wrap_in_legacy_durable_agent,
)
from tests.harness._recording_durability import RecordingDurability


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


class _FakeSuspendError(Exception):
    pass


class _FakeNondeterminismError(Exception):
    pass


class _SuspendingDurability(RecordingDurability):
    engine_spec = DurabilityEngineSpec(
        engine_name='FakeSuspend',
        durable_unit_noun='step',
        durable_container_noun='workflow',
        control_flow_error_types=(_FakeSuspendError,),
        nondeterminism_error_types=(_FakeNondeterminismError,),
        _suspends_by_ending_run=True,
    )


class _HatchetLikeEvictingDurability(RecordingDurability):
    """Mirrors Hatchet: `_suspends_by_ending_run=True` with empty `control_flow_error_types`."""

    engine_spec = DurabilityEngineSpec(
        engine_name='FakeHatchet',
        durable_unit_noun='task',
        durable_container_noun='task',
        control_flow_error_types=(),
        _suspends_by_ending_run=True,
    )


async def test_peers_records_durable_operations_and_guards_suspension(tmp_path: Path) -> None:
    net = SqlitePeerNetwork(tmp_path / 'durable.sqlite')
    await net.register('bob')
    await net.register('alice')
    await net.deliver(
        sender=PeerSender(id='alice', handle='alice'), recipient='bob', text='hello-durable', idempotency_key='k1'
    )

    calls = {'n': 0}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls['n'] += 1
        if calls['n'] == 1:
            return ModelResponse(
                parts=[ToolCallPart('send_message', {'to': 'alice', 'text': 'ack-durable'}, tool_call_id='tc1')]
            )
        return ModelResponse(parts=[TextPart('done')])

    durability = RecordingDurability()
    agent = Agent(
        FunctionModel(model_fn, stream_function=_stream_fn(model_fn)),
        name='bob',
        capabilities=[Peers(net, address='bob'), durability],
    )
    result = await agent.run('work')
    assert _peer_texts(result.all_messages()) == ['alice:hello-durable']
    assert [m.text for m in await net.list_pending('alice')] == ['ack-durable']
    assert await net.list_pending('bob') == []
    op_names = [name for name, _ in durability.calls]
    assert any('peers.take' in name for name in op_names)
    assert any('peers.list_peers' in name for name in op_names)
    assert any('peers.send' in name for name in op_names)
    assert any('peers.acknowledge' in name for name in op_names)
    assert any('peers.release' in name for name in op_names)


async def test_control_flow_suspension_preserves_inbox_claim_while_terminal_error_releases() -> None:
    net = InMemoryPeerNetwork()
    await net.deliver(sender=PeerSender(id='a', handle='a'), recipient='bob', text='held', idempotency_key='k1')

    def suspend_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise _FakeSuspendError('parked waiting for external event')

    susp_dur = _SuspendingDurability()
    agent = Agent(
        FunctionModel(suspend_model, stream_function=_stream_fn(suspend_model)),
        name='bob',
        capabilities=[Peers(net, address='bob', tools=()), susp_dur],
    )
    with pytest.raises(_FakeSuspendError):
        await agent.run('go', run_id='run-suspended')

    # Claim must still be held while suspended: another run cannot take the mailbox, and the message stays pending.
    blocked = await net.endpoint('bob').take('other-run', read_key='1')
    assert list(blocked.messages) == [] and blocked.claim_token is None
    assert [m.text for m in await net.list_pending('bob')] == ['held']

    # By contrast, a terminal error releases the claim so the next run takes the message immediately.
    err_net = InMemoryPeerNetwork()
    await err_net.deliver(sender=PeerSender(id='a', handle='a'), recipient='bob', text='held', idempotency_key='k1')

    def terminal_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ValueError('bad request 400')

    err_agent = Agent(
        FunctionModel(terminal_model, stream_function=_stream_fn(terminal_model)),
        name='bob2',
        capabilities=[Peers(err_net, address=lambda ctx: 'bob', tools=()), _SuspendingDurability()],
    )
    with pytest.raises(ValueError, match='bad request 400'):
        await err_agent.run('go', run_id='run-terminal')

    next_batch = await err_net.endpoint('bob').take('next-run', read_key='1')
    assert next_batch.claim_token is not None
    assert [m.text for m in next_batch.messages] == ['held']
    await err_net.endpoint('bob').release('next-run', claim_token=next_batch.claim_token)


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_a_copy_loaded_mid_run_keeps_its_claim_through_an_eviction() -> None:
    """`on_deactivate` leaves a mid-run copy's claim held when the engine evicts the run by cancelling it.

    Core doesn't deactivate on an engine's suspension error, but it does on the `CancelledError` an engine that
    doesn't keep tasks across waits evicts a run with, which `Peers` can't tell from a terminal cancellation.
    """
    net = InMemoryPeerNetwork()
    await net.deliver(sender=PeerSender(id='a', handle='a'), recipient='bob', text='held', idempotency_key='k1')
    started = asyncio.Event()
    never = asyncio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if not any(isinstance(message, ModelResponse) for message in messages):
            yield {0: DeltaToolCall(name='load_capability', json_args='{"id":"peers"}', tool_call_id='load')}
            return
        # The request after the load claimed the mailbox before reaching the model.
        started.set()
        await never.wait()
        yield 'unreachable'  # pragma: no cover

    # Receive-only, as the eviction test below: the claim is what's under test.
    peers = Peers(net, address='bob', tools=(), defer_loading=True, description='Receive messages.')
    agent = Agent(
        FunctionModel(stream_function=stream), name='bob', capabilities=[peers, _HatchetLikeEvictingDurability()]
    )
    task = asyncio.create_task(agent.run('go', run_id='run-evicted'))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    blocked = await net.endpoint('bob').take('other-run', read_key='1')
    assert list(blocked.messages) == [] and blocked.claim_token is None
    assert [m.text for m in await net.list_pending('bob')] == ['held']


async def _cancel_mid_request(
    build_agent: Callable[[FunctionModel], Agent[None, str]], *, run_id: str | None = None
) -> None:
    started = asyncio.Event()
    never = asyncio.Event()

    async def waiting_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await never.wait()
        yield 'unreachable'  # pragma: no cover

    agent = build_agent(FunctionModel(stream_function=waiting_stream))
    task = asyncio.create_task(agent.run('go', run_id=run_id))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_hatchet_eviction_cancelled_error_preserves_claim_until_claim_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = {'t': 1_000.0}
    monkeypatch.setattr('pydantic_ai_harness.peers._network._monotonic', lambda: clock['t'])

    # With default `claim_ttl_seconds=None`, a real task cancel on a `keeps_tasks_across_waits=False` engine
    # keeps the claim indefinitely (the engine cannot distinguish eviction from terminal cancellation).
    no_ttl_net = InMemoryPeerNetwork()
    await no_ttl_net.deliver(sender=PeerSender(id='a', handle='a'), recipient='bob', text='held', idempotency_key='k1')
    await _cancel_mid_request(
        lambda model: Agent(
            model,
            name='bob',
            capabilities=[Peers(no_ttl_net, address='bob', tools=()), _HatchetLikeEvictingDurability()],
        ),
        run_id='run-evicted',
    )

    clock['t'] += 10_000.0
    still_blocked = await no_ttl_net.endpoint('bob').take('other-run', read_key='1')
    assert list(still_blocked.messages) == [] and still_blocked.claim_token is None
    assert [m.text for m in await no_ttl_net.list_pending('bob')] == ['held']

    # With a finite `claim_ttl_seconds`, the claim stays held while within TTL and is reaped once TTL elapses.
    ttl_net = InMemoryPeerNetwork(claim_ttl_seconds=10.0)
    await ttl_net.deliver(sender=PeerSender(id='a', handle='a'), recipient='bob', text='held', idempotency_key='k1')
    await _cancel_mid_request(
        lambda model: Agent(
            model,
            name='bob',
            capabilities=[Peers(ttl_net, address='bob', tools=()), _HatchetLikeEvictingDurability()],
        ),
        run_id='run-cancelled',
    )

    early = await ttl_net.endpoint('bob').take('next-run', read_key='1')
    assert list(early.messages) == [] and early.claim_token is None

    clock['t'] += 15.0
    reaped = await ttl_net.endpoint('bob').take('next-run', read_key='1')
    assert reaped.claim_token is not None
    assert [m.text for m in reaped.messages] == ['held']
    await ttl_net.endpoint('bob').acknowledge('next-run', [reaped.messages[0].id], claim_token=reaped.claim_token)
    await ttl_net.endpoint('bob').release('next-run', claim_token=reaped.claim_token)
    assert await ttl_net.list_pending('bob') == []


async def test_abandoned_orchestration_cleanup_error_does_not_mask_cancellation_but_nondeterminism_surfaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mirrors Azure Durable Task teardown: `release` raising `UserError` during cancellation must not mask it."""

    class _AbandonedReleaseEndpoint:
        def __init__(self, fail_with: BaseException) -> None:
            self._fail_with = fail_with

        async def list_peers(self) -> list[object]:  # pragma: no cover
            return []

        async def send(
            self, recipient: str, text: str, *, idempotency_key: str, reply_to: str | None = None
        ):  # pragma: no cover
            raise AssertionError

        async def take(self, run_id: str, *, read_key: str, limit: int | None = None):
            from pydantic_ai_harness.peers import PeerMessageBatch

            return PeerMessageBatch(messages=(), claim_token=f'{run_id}:1')

        async def acknowledge(
            self, run_id: str, message_ids: list[str], *, claim_token: str | None = None
        ) -> None:  # pragma: no cover
            pass

        async def release(self, run_id: str, *, claim_token: str | None = None) -> None:
            raise self._fail_with

    class _AbandonedReleaseNetwork:
        def __init__(self, fail_with: BaseException) -> None:
            self._ep = _AbandonedReleaseEndpoint(fail_with)

        def endpoint(self, address: str) -> _AbandonedReleaseEndpoint:
            return self._ep

    # Ordinary cleanup error (e.g. Azure `loop.abandoned`) must NOT mask the propagating CancelledError
    await _cancel_mid_request(
        lambda model: Agent(
            model,
            name='abandoned_agent',
            capabilities=[
                Peers(
                    _AbandonedReleaseNetwork(UserError('orchestration was abandoned')),  # type: ignore[arg-type]
                    tools=(),
                ),
                RecordingDurability(),
            ],
        )
    )

    # On normal completion, a release failure (e.g. replay nondeterminism) MUST surface
    def ok_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('ok')])

    nd_agent = Agent(
        FunctionModel(ok_model, stream_function=_stream_fn(ok_model)),
        name='nd_agent',
        capabilities=[
            _SuspendingDurability(),
            Peers(
                _AbandonedReleaseNetwork(_FakeNondeterminismError('diverged')),  # type: ignore[arg-type]
                tools=(),
            ),
        ],
    )
    with pytest.raises(_FakeNondeterminismError, match='diverged'):
        await nd_agent.run('go')


async def test_suspended_claim_exceeding_claim_ttl_fences_resumed_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a durable suspension outlasts `claim_ttl_seconds`, a second run can reap the claim and fence the resumed run."""
    clock = {'t': 1_000.0}
    monkeypatch.setattr('pydantic_ai_harness.peers._sqlite._wall_time', lambda: clock['t'])

    net = SqlitePeerNetwork(tmp_path / 'lease_suspend.sqlite', claim_ttl_seconds=10.0)
    await net.deliver(sender=PeerSender(id='s', handle='s'), recipient='bob', text='durable-msg', idempotency_key='k1')

    def suspend_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise _FakeSuspendError('waiting for hours')

    sus_agent = Agent(
        FunctionModel(suspend_model, stream_function=_stream_fn(suspend_model)),
        name='bob',
        capabilities=[_SuspendingDurability(), Peers(net, address='bob', tools=())],
    )
    with pytest.raises(_FakeSuspendError):
        await sus_agent.run('hi', run_id='run-suspended')

    # Immediately after suspension, claim is held: another worker cannot take the message.
    assert list((await net.endpoint('bob').take('run-early', read_key='1')).messages) == []

    # After `claim_ttl_seconds` elapses while run-suspended is still parked, run-reaper reaps the expired claim.
    clock['t'] += 15.0
    reaped = await net.endpoint('bob').take('run-reaper', read_key='1')
    assert [m.text for m in reaped.messages] == ['durable-msg']
    assert reaped.claim_token is not None

    # Resumed worker's stale token cannot acknowledge or release run-reaper's claim.
    await net.endpoint('bob').acknowledge('run-suspended', [reaped.messages[0].id], claim_token='run-suspended:1')
    await net.endpoint('bob').release('run-suspended', claim_token='run-suspended:1')
    assert [m.text for m in await net.list_pending('bob')] == ['durable-msg']

    # Reaper finishes and acknowledges cleanly.
    await net.endpoint('bob').acknowledge('run-reaper', [reaped.messages[0].id], claim_token=reaped.claim_token)
    await net.endpoint('bob').release('run-reaper', claim_token=reaped.claim_token)
    assert await net.list_pending('bob') == []


@pytest.mark.parametrize('wrapper', LEGACY_DURABLE_WRAPPERS)
def test_legacy_durable_wrappers_accept_a_peer_network(wrapper: LegacyDurableWrapper) -> None:
    network_agent = Agent(
        TestModel(), name=f'peers_network_{wrapper}_{uuid.uuid4().hex}', capabilities=[Peers(InMemoryPeerNetwork())]
    )
    wrap_in_legacy_durable_agent(wrapper, network_agent)


async def test_inline_function_durability_marks_tools_sequential() -> None:
    class _InlineFunctionDurability(RecordingDurability):
        engine_spec = DurabilityEngineSpec(
            engine_name='InlineFn',
            durable_unit_noun='step',
            durable_container_noun='workflow',
            wrapped_toolset_kinds=frozenset({'mcp', 'dynamic'}),
        )

    inline_net = InMemoryPeerNetwork()
    inline_cap = Peers(inline_net, address='alice')
    inline_dur = _InlineFunctionDurability()
    seen_sequential: list[bool] = []

    def inspect_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for td in info.function_tools:
            if td.name == 'list_peers':
                seen_sequential.append(td.sequential)
        return ModelResponse(parts=[TextPart('ok')])

    inline_agent = Agent(
        FunctionModel(inspect_model, stream_function=_stream_fn(inspect_model)),
        name='alice',
        capabilities=[inline_cap, inline_dur],
    )
    await inline_agent.run('hi')
    assert seen_sequential == [True]


@pytest.mark.xdist_group(name='harness-dbos')
@pytest.mark.skipif(find_spec('dbos') is None, reason='`dbos` not installed')
async def test_peers_with_dbos_durability_multi_tenant(tmp_path: Path) -> None:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability

    dbos_db = tmp_path / 'dbos.sqlite'
    peers_db = tmp_path / 'peers.sqlite'
    net = SqlitePeerNetwork(peers_db)
    await net.register('acme:c1')
    await net.register('beta:c1')
    await net.deliver(sender=PeerSender(id='s', handle='s'), recipient='acme:c1', text='ACME', idempotency_key='k1')
    await net.deliver(sender=PeerSender(id='s', handle='s'), recipient='beta:c1', text='BETA', idempotency_key='k2')

    def ok_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('ok')])

    agent = Agent(
        FunctionModel(ok_model, stream_function=_stream_fn(ok_model)),
        name='dbos_peers_agent',
        deps_type=str,
        capabilities=[
            Peers(net, address=lambda ctx: f'{ctx.deps}:{ctx.conversation_id}', tools=()),
            DBOSDurability(),
        ],
    )

    @DBOS.workflow(name=f'test_peers_dbos_run_tenant_{uuid.uuid4().hex}')
    async def run_tenant(tenant: str, conv_id: str) -> list[str]:
        res = await agent.run('hi', deps=tenant, conversation_id=conv_id)
        return _peer_texts(res.all_messages())

    cfg: DBOSConfig = {'name': 'test_peers_dbos', 'system_database_url': f'sqlite:///{dbos_db}'}
    DBOS(config=cfg)
    DBOS.launch()
    try:
        with SetWorkflowID(f'wf-peers-acme-{uuid.uuid4().hex}'):
            r1 = await run_tenant('acme', 'c1')
        with SetWorkflowID(f'wf-peers-beta-{uuid.uuid4().hex}'):
            r2 = await run_tenant('beta', 'c1')
    finally:
        DBOS.destroy()

    assert r1 == ['s:ACME']
    assert r2 == ['s:BETA']
    assert await net.list_pending('acme:c1') == []
    assert await net.list_pending('beta:c1') == []


async def test_default_peers_calls_endpoint_only_inside_durable_ops_with_v1_payload() -> None:
    inner = InMemoryPeerNetwork()
    await inner.register('alice')
    await inner.register('bob')

    endpoint_calls: list[str] = []

    class _CountingNetwork:
        def endpoint(self, address: str) -> PeerEndpoint:
            endpoint_calls.append(address)
            return inner.endpoint(address)

    calls = [
        ToolCallPart('list_peers', {}, tool_call_id='tc1'),
        ToolCallPart('send_message', {'to': 'bob', 'text': 'hi'}, tool_call_id='tc2'),
    ]

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(isinstance(m, ModelResponse) for m in messages)
        return ModelResponse(parts=[calls[step]]) if step < len(calls) else ModelResponse(parts=[TextPart('done')])

    durability = RecordingDurability()
    agent = Agent(
        FunctionModel(model_fn, stream_function=_stream_fn(model_fn)),
        name='alice',
        capabilities=[Peers(_CountingNetwork(), address='alice'), durability],
    )
    res = await agent.run('go')
    assert res.output == 'done'
    peer_ops = [(name, args) for name, args in durability.calls if '__capability__peers.' in name]
    # Every `network.endpoint(address)` call happened strictly inside a `@durable_operation` (zero in workflow hooks).
    assert len(endpoint_calls) == len(peer_ops)
    send_calls = [args[1] for name, args in peer_ops if name.endswith('.send')]
    assert send_calls == [
        {
            'address': 'alice',
            'recipient': 'bob',
            'text': 'hi',
            'key': f'{res.run_id}:2:tc2',
            'reply_to': None,
        }
    ]

    # Pin the durable capability-state key recorded across a wrapped tool unit (as Temporal/Prefect record it)
    # so existing v1.0.0 runs with `peers:Peers._send_state` in their journal replay without breaking.
    class _WrappedToolsDurability(RecordingDurability):
        engine_spec = replace(RecordingDurability.engine_spec, wrapped_toolset_kinds=frozenset({'function'}))

    wrapped = _WrappedToolsDurability()
    wrapped_agent = Agent(
        FunctionModel(model_fn, stream_function=_stream_fn(model_fn)),
        name='alice',
        capabilities=[Peers(inner, address='alice'), wrapped],
    )
    assert (await wrapped_agent.run('go')).output == 'done'
    state_keys = [
        key
        for name, result in wrapped.results
        if 'call_tool' in name
        for effects in [JSON_CODEC.load(CallToolResult, result).side_effects]
        if effects is not None
        for key in effects.capability_state
    ]
    assert state_keys == ['peers:Peers._send_state']


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
async def test_send_only_records_only_outbox_durable_ops_and_never_calls_outbox_outside_ops() -> None:
    outbox_calls: list[str] = []

    class _CountingOutbox:
        async def search(self, query: str, *, limit: int) -> list[PeerInfo]:
            return [PeerInfo(id='bob', handle='bob')][:limit]

        async def resolve(self, to: str, *, limit: int) -> list[PeerInfo]:
            return [PeerInfo(id='bob', handle='bob')][:limit]

        async def send(self, request: PeerSendRequest) -> PeerDelivery:
            return PeerDelivery(message_id='m1', status='queued', pending=1)

    class _CountingOutboxNet:
        def outbox(self, address: str) -> PeerOutbox:
            outbox_calls.append(address)
            return _CountingOutbox()

    calls = [
        ToolCallPart('load_capability', {'id': 'paxies'}, tool_call_id='tc0'),
        ToolCallPart('list_peers', {'query': 'b'}, tool_call_id='tc1'),
        ToolCallPart('send_message', {'to': 'bob', 'text': 'hi', 'reply_to': 'm0'}, tool_call_id='tc2'),
    ]

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(isinstance(m, ModelResponse) for m in messages)
        return ModelResponse(parts=[calls[step]]) if step < len(calls) else ModelResponse(parts=[TextPart('done')])

    durability = RecordingDurability()
    group = CombinedCapability(
        [OutboundPeers(_CountingOutboxNet(), address='alice')],
        id='paxies',
        description='Peer tools.',
        defer_loading=True,
    )
    agent = Agent(
        FunctionModel(model_fn, stream_function=_stream_fn(model_fn)),
        name='alice',
        capabilities=[group, durability],
    )
    res = await agent.run('go')
    assert res.output == 'done'
    peer_ops = [(name, args) for name, args in durability.calls if '__capability__outbound_peers.' in name]
    assert [name.rsplit('.', 1)[-1] for name, _ in peer_ops] == ['search_peers', 'resolve_peer', 'send_request']
    # Every `network.outbox(address)` call happened strictly inside those 3 durable operations.
    assert len(outbox_calls) == 3
    assert peer_ops[0][1][1] == {'address': 'alice', 'query': 'b', 'limit': 31}
    assert peer_ops[1][1][1] == {'address': 'alice', 'to': 'bob', 'limit': 31}
    assert peer_ops[2][1][1] == {
        'address': 'alice',
        'request': PeerSendRequest(
            recipient='bob',
            text='hi',
            idempotency_key=f'{res.run_id}:3:tc2',
            reply_to='m0',
        ),
    }

    # A custom `PeerNetwork` without `outbox()` is adapted inside durable operations too (zero `endpoint()` calls outside ops).
    inner = InMemoryPeerNetwork()
    await inner.register('alice')
    await inner.register('bob')
    endpoint_calls: list[str] = []

    class _EndpointOnlyCountingNet:
        def endpoint(self, address: str) -> PeerEndpoint:
            endpoint_calls.append(address)
            return inner.endpoint(address)

    ep_durability = RecordingDurability()
    ep_calls = [
        ToolCallPart('list_peers', {'query': 'b'}, tool_call_id='tc1'),
        ToolCallPart('send_message', {'to': 'bob', 'text': 'hi'}, tool_call_id='tc2'),
    ]

    def ep_model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(isinstance(m, ModelResponse) for m in messages)
        return (
            ModelResponse(parts=[ep_calls[step]]) if step < len(ep_calls) else ModelResponse(parts=[TextPart('done')])
        )

    ep_agent = Agent(
        FunctionModel(ep_model_fn, stream_function=_stream_fn(ep_model_fn)),
        name='alice',
        capabilities=[OutboundPeers(_EndpointOnlyCountingNet(), address='alice'), ep_durability],
    )
    assert (await ep_agent.run('go')).output == 'done'
    ep_ops = [name for name, _ in ep_durability.calls if '__capability__outbound_peers.' in name]
    assert [name.rsplit('.', 1)[-1] for name in ep_ops] == ['search_peers', 'resolve_peer', 'send_request']
    assert len(endpoint_calls) == 3

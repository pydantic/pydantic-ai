"""`user_id`: the end user a run is for, set by the application and inherited by the runs it starts."""

from __future__ import annotations

import asyncio

from pydantic_ai import Agent, RunContext
from pydantic_ai.agent import WrapperAgent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel


def _recording_agent(seen: list[str | None]) -> Agent[None, str]:
    agent = Agent(TestModel(call_tools=['read_user']), name='recorder')

    @agent.tool
    def read_user(ctx: RunContext[None]) -> str:
        seen.append(ctx.user_id)
        return 'ok'

    return agent


async def test_user_id_defaults_to_none():
    seen: list[str | None] = []
    await _recording_agent(seen).run('hi')
    assert seen == [None]


async def test_run_user_id():
    seen: list[str | None] = []
    await _recording_agent(seen).run('hi', user_id='u-1')
    assert seen == ['u-1']


def test_run_sync_user_id():
    seen: list[str | None] = []
    _recording_agent(seen).run_sync('hi', user_id='u-2')
    assert seen == ['u-2']


async def test_iter_user_id():
    seen: list[str | None] = []
    async with _recording_agent(seen).iter('hi', user_id='u-3') as agent_run:
        async for _ in agent_run:
            pass
    assert seen == ['u-3']


async def test_run_stream_user_id():
    seen: list[str | None] = []
    async with _recording_agent(seen).run_stream('hi', user_id='u-4') as result:
        await result.get_output()
    assert seen == ['u-4']


async def test_run_stream_events_user_id():
    seen: list[str | None] = []
    async with _recording_agent(seen).run_stream_events('hi', user_id='u-5') as events:
        async for _ in events:
            pass
    assert seen == ['u-5']


def _delegating_agents(seen: list[tuple[str, str | None]], *, delegate_user_id: str | None = None) -> Agent[None, str]:
    inner = Agent(TestModel(call_tools=['read_user']), name='inner')

    @inner.tool
    def read_user(ctx: RunContext[None]) -> str:
        seen.append(('inner', ctx.user_id))
        return 'ok'

    outer = Agent(TestModel(call_tools=['delegate']), name='outer')

    @outer.tool
    async def delegate(ctx: RunContext[None]) -> str:
        seen.append(('outer', ctx.user_id))
        result = await inner.run('delegated', user_id=delegate_user_id)
        return result.output

    return outer


async def test_nested_run_inherits_user_id():
    seen: list[tuple[str, str | None]] = []
    await _delegating_agents(seen).run('hi', user_id='u-1')
    assert seen == [('outer', 'u-1'), ('inner', 'u-1')]


async def test_nested_run_explicit_user_id_wins():
    seen: list[tuple[str, str | None]] = []
    await _delegating_agents(seen, delegate_user_id='u-2').run('hi', user_id='u-1')
    assert seen == [('outer', 'u-1'), ('inner', 'u-2')]


async def test_nested_run_without_outer_user_id_has_none():
    seen: list[tuple[str, str | None]] = []
    await _delegating_agents(seen).run('hi')
    assert seen == [('outer', None), ('inner', None)]


async def test_user_id_does_not_leak_to_later_runs():
    seen: list[str | None] = []
    agent = _recording_agent(seen)
    await agent.run('hi', user_id='u-1')
    await agent.run('hi')
    assert seen == ['u-1', None]


async def test_user_id_is_not_read_from_message_history_or_metadata():
    seen: list[str | None] = []
    agent = Agent(TestModel(), name='recorder')

    @agent.instructions
    def record(ctx: RunContext[None]) -> str:
        seen.append(ctx.user_id)
        return ''

    first = await agent.run('hi', user_id='u-1', metadata={'user_id': 'u-meta'})
    await agent.run('again', message_history=first.all_messages(), metadata={'user_id': 'u-meta'})
    assert seen == ['u-1', None]


async def test_concurrent_runs_keep_their_own_user_id():
    seen: list[tuple[str, str | None]] = []
    gate = asyncio.Event()
    inner = Agent(TestModel(call_tools=['read_user']), name='inner')

    @inner.tool
    def read_user(ctx: RunContext[None]) -> str:
        seen.append(('inner', ctx.user_id))
        return 'ok'

    outer = Agent(TestModel(call_tools=['delegate']), name='outer')

    @outer.tool
    async def delegate(ctx: RunContext[None]) -> str:
        # Both outer runs are active before either starts its inner run.
        if ctx.user_id == 'u-1':
            await gate.wait()
        else:
            gate.set()
        await inner.run('delegated')
        return str(ctx.user_id)

    first, second = await asyncio.gather(outer.run('hi', user_id='u-1'), outer.run('hi', user_id='u-2'))

    assert (first.output, second.output) == ('{"delegate":"u-1"}', '{"delegate":"u-2"}')
    assert sorted(seen) == [('inner', 'u-1'), ('inner', 'u-2')]


def test_run_stream_sync_user_id():
    seen: list[str | None] = []
    result = _recording_agent(seen).run_stream_sync('hi', user_id='u-6')
    result.get_output()
    assert seen == ['u-6']


async def test_wrapper_agent_forwards_user_id():
    seen: list[str | None] = []
    wrapper = WrapperAgent(_recording_agent(seen))
    await wrapper.run('hi', user_id='u-w')
    async with wrapper.iter('hi', user_id='u-w') as agent_run:
        async for _ in agent_run:
            pass
    assert seen == ['u-w', 'u-w']


async def test_user_id_never_reaches_the_model_request():
    """The model gets neither the user ID nor an end-user setting derived from it unless the application adds one."""
    seen: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(repr((messages, info.model_settings, info.model_request_parameters)))
        return ModelResponse(parts=[TextPart('done')])

    await Agent(FunctionModel(model)).run('hi', user_id='user-42')

    assert seen
    assert all('user-42' not in request for request in seen)

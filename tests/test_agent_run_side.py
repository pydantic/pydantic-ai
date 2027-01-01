"""Tests for `Agent.run_side`.

Not VCR tests: what is checked is usage accounting and what each local model is given, which no recording can show.
"""

from __future__ import annotations

from collections.abc import AsyncIterable

import pytest

from pydantic_ai import (
    Agent,
    AgentStreamEvent,
    FunctionToolCallEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSettings,
    RunContext,
    TextPart,
    ToolCallPart,
    UsageLimitExceeded,
    UserPromptPart,
)
from pydantic_ai.agent import AgentRunResult, WrapperAgent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model, ModelRequestContext, ModelResolutionContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage, UsageLimits

from ._inline_snapshot import snapshot
from .conftest import try_import

with try_import() as imports_successful:
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.realtime.openai import OpenAIRealtimeModel


def _calls_ask_once(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart('ask', {})] if len(messages) == 1 else [TextPart('done')])


async def test_parent_request_limit_covers_the_side_run() -> None:
    sends: list[str] = []

    def parent_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sends.append('parent')
        return _calls_ask_once(messages, info)

    def child_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sends.append('child')
        return ModelResponse(parts=[TextPart('ok')])

    child = Agent(FunctionModel(child_model))
    parent = Agent(FunctionModel(parent_model), deps_type=type(None))

    @parent.tool
    async def ask(ctx: RunContext[None]) -> str:
        return (await child.run_side(ctx, 'question')).output

    with pytest.raises(UsageLimitExceeded, match='request_limit of 2'):
        await parent.run('go', usage_limits=UsageLimits(request_limit=2))
    assert sends == ['parent', 'child']


async def test_side_run_gets_its_own_instructions_and_only_the_history_it_is_given() -> None:
    seen: list[ModelMessage] = []

    def child_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(messages)
        return ModelResponse(parts=[TextPart('ok')])

    child = Agent(FunctionModel(child_model), instructions='child instructions')
    parent = Agent(FunctionModel(_calls_ask_once), deps_type=type(None), instructions='parent instructions')
    side: list[AgentRunResult[str]] = []

    @parent.tool
    async def ask(ctx: RunContext[None]) -> str:
        history = [ModelRequest(parts=[UserPromptPart('given history')])]
        side.append(await child.run_side(ctx, 'question', message_history=history))
        return side[0].output

    result = await parent.run('parent prompt')

    assert [part.content for message in seen for part in message.parts if isinstance(part, UserPromptPart)] == [
        'given history',
        'question',
    ]
    request = seen[-1]
    assert isinstance(request, ModelRequest)
    assert request.instructions == 'child instructions'
    assert side[0].conversation_id != result.conversation_id
    assert side[0].usage.requests == 3 and result.usage.requests == 3


class _ConversationLog(AbstractCapability[None]):
    """A persistence capability that files each run's messages under its conversation."""

    def __init__(self) -> None:
        self.stored: dict[str, list[ModelMessage]] = {}

    async def after_run(self, ctx: RunContext[None], *, result: AgentRunResult[object]) -> AgentRunResult[object]:
        assert ctx.conversation_id is not None
        self.stored.setdefault(ctx.conversation_id, []).extend(result.new_messages())
        return result


async def test_side_run_is_not_stored_in_the_parents_conversation() -> None:
    log = _ConversationLog()
    child = Agent(TestModel(custom_output_text='side answer'), deps_type=type(None), capabilities=[log])
    parent = Agent(FunctionModel(_calls_ask_once), deps_type=type(None), capabilities=[log])

    @parent.tool
    async def ask(ctx: RunContext[None]) -> str:
        return (await child.run_side(ctx, 'side question')).output

    result = await parent.run('go')

    assert len(log.stored) == 2
    assert log.stored[result.conversation_id] == result.all_messages()


class _ChildModel(AbstractCapability[None]):
    def get_model(self) -> TestModel:
        return TestModel(custom_output_text='capability')


async def test_the_parents_model_is_only_the_fallback() -> None:
    parent_model = TestModel(call_tools=[], custom_output_text='parent')
    outputs: list[str] = []

    class _Capture(AbstractCapability[None]):
        async def before_run(self, ctx: RunContext[None]) -> None:
            without: Agent[None, str] = Agent(deps_type=type(None))
            own = Agent(TestModel(custom_output_text='own'), deps_type=type(None))
            capability = Agent(deps_type=type(None), capabilities=[_ChildModel()])
            for child in (without, WrapperAgent(without), own, capability):
                outputs.append((await child.run_side(ctx, 'question')).output)
            outputs.append((await own.run_side(ctx, 'question', model=parent_model)).output)

    await Agent(parent_model, deps_type=type(None), capabilities=[_Capture()]).run('go')

    assert outputs == ['parent', 'parent', 'own', 'capability', 'parent']


@pytest.mark.skipif(not imports_successful(), reason='openai not installed')
async def test_side_run_from_a_realtime_run_needs_a_model() -> None:
    model = OpenAIRealtimeModel('gpt-realtime', provider=OpenAIProvider(api_key='test'))
    ctx = RunContext(deps=None, model=model, usage=RunUsage())
    child: Agent[None, str] = Agent(deps_type=type(None))

    with pytest.raises(UserError, match='needs a `model`'):
        await child.run_side(ctx, 'question')


async def test_a_side_run_from_a_hook_gets_the_parents_resolved_request_settings() -> None:
    """The parent's static settings stay on the parent; what its capabilities resolve per request is added."""
    seen: list[ModelSettings | None] = []

    def child_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info.model_settings)
        return ModelResponse(parts=[TextPart('ok')])

    child = Agent(FunctionModel(child_model))

    class SideRun(AbstractCapability[None]):
        async def resolve_model_settings(self, ctx: ModelResolutionContext[None], *, model: Model) -> ModelSettings:
            return {'extra_headers': {'x-route': 'parent'}}

        async def before_run(self, ctx: RunContext[None]) -> None:
            await child.run_side(ctx, 'question')

    parent = Agent(TestModel(), deps_type=type(None), model_settings={'temperature': 0.5}, capabilities=[SideRun()])
    await parent.run('go')

    assert seen == snapshot([{'extra_headers': {'x-route': 'parent'}}])


async def test_a_side_run_over_the_parents_history_starts_its_own_conversation() -> None:
    child = Agent(TestModel())
    ids: list[tuple[list[str | None], str]] = []

    class SideRun(AbstractCapability[None]):
        async def before_model_request(
            self, ctx: RunContext[None], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            side = await child.run_side(ctx, 'question', message_history=ctx.messages)
            ids.append(([m.conversation_id for m in ctx.messages], side.conversation_id))
            return request_context

    parent = Agent(TestModel(), deps_type=type(None), capabilities=[SideRun()])
    await parent.run('go', conversation_id='parent')

    [(history_ids, side_id)] = ids
    assert history_ids == ['parent']
    assert side_id != 'parent'


async def test_side_run_takes_its_own_deps_settings_and_event_handler() -> None:
    seen: list[tuple[str, object]] = []
    parent_calls: list[str] = []
    child_calls: list[str] = []

    async def parent_handler(ctx: RunContext[None], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if isinstance(event, FunctionToolCallEvent):
                parent_calls.append(event.part.tool_name)

    async def child_handler(ctx: RunContext[str], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if isinstance(event, FunctionToolCallEvent):
                child_calls.append(event.part.tool_name)

    child = Agent(TestModel(), deps_type=str)
    parent = Agent(TestModel(), deps_type=type(None), model_settings={'temperature': 0.5})

    @child.tool
    async def look(ctx: RunContext[str]) -> str:
        seen.append((ctx.deps, ctx.model_settings))
        return 'seen'

    @parent.tool
    async def ask(ctx: RunContext[None]) -> str:
        result = await child.run_side(
            ctx,
            'question',
            deps='child deps',
            model_settings={'temperature': 0.1},
            event_stream_handler=child_handler,
        )
        return result.output

    await parent.run('go', event_stream_handler=parent_handler)

    assert seen == snapshot([('child deps', {'temperature': 0.1})])
    assert (parent_calls, child_calls) == (['ask'], ['look'])


class _ThirdPartyAgent(WrapperAgent[None, str]):
    """An agent that, like any `AbstractAgent` outside this package, says whether it has a model through `model`."""

    def _has_own_model(self) -> bool:
        return super(WrapperAgent, self)._has_own_model()


@pytest.mark.parametrize(
    ('child', 'expected'),
    [
        (Agent(TestModel(custom_output_text='child')), 'child'),
        (Agent(), 'parent'),
    ],
    ids=['its_own_model', 'the_parents_model'],
)
async def test_which_model_a_third_party_agents_side_run_uses(child: Agent[None, str], expected: str) -> None:
    parent = Agent(TestModel(custom_output_text='parent'), deps_type=type(None))
    outputs: list[str] = []

    @parent.output_validator
    async def side_run(ctx: RunContext[None], output: str) -> str:
        outputs.append((await _ThirdPartyAgent(child).run_side(ctx, 'question')).output)
        return output

    await parent.run('go')
    assert outputs == [expected]

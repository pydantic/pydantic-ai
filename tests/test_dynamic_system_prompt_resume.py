"""Dynamic system prompts in runs that start by running tool calls left by an earlier run.

`FunctionModel` rather than a cassette: what's under test is the history a resumed run builds, which no provider decides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, get_args

import pytest
from inline_snapshot import snapshot

from pydantic_ai import (
    Agent,
    ApprovalRequired,
    DeferredToolRequests,
    DeferredToolResults,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    RunContext,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    capture_run_messages,
)
from pydantic_ai.capabilities import Capability, Hooks
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.run import AgentRunResult
from pydantic_ai.toolsets import FunctionToolset

# The three ways a run starts with calls to run:
# - `deferred`: `deferred_tool_results` approve the call.
# - `unprocessed`: the history ends on the response that made the call.
# - `paused`: the history ends on what a run wrote when it paused, after a sibling call ran.
ResumePath = Literal['deferred', 'unprocessed', 'paused']
PATHS: tuple[ResumePath, ...] = get_args(ResumePath)


@dataclass
class Shop:
    path: ResumePath
    on_change: Literal['rewrite', 'append'] = 'rewrite'
    dynamic: bool = True
    quote: int = 40
    needs_approval: bool = True
    steps_after_resume: int = 0
    prompt_fails: bool = False
    prompt_runs: int = 0
    prompts_seen_by_tools: list[list[str]] = field(default_factory=list[list[str]])
    prompts_seen_by_model: list[list[str]] = field(default_factory=list[list[str]])
    agent: Agent[None, str | DeferredToolRequests] = field(init=False)

    def __post_init__(self) -> None:
        self.agent = Agent(FunctionModel(self.model), deps_type=type(None), output_type=[str, DeferredToolRequests])

        @self.agent.system_prompt(dynamic=self.dynamic, on_change=self.on_change)
        def current_quote() -> str:
            self.prompt_runs += 1
            if self.prompt_fails:
                raise RuntimeError('no quote')
            return f'QUOTE={self.quote}'

        @self.agent.tool
        def record_order(ctx: RunContext[None]) -> str:
            if self.needs_approval and not ctx.tool_call_approved:
                raise ApprovalRequired()
            self.prompts_seen_by_tools.append(system_prompts(ctx.messages))
            return 'recorded'

        @self.agent.tool_plain
        def check_stock() -> str:
            return 'in stock'

    def model(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.prompts_seen_by_model.append(system_prompts(messages))
        returned = [
            part.tool_name
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        if 'record_order' not in returned:
            calls = [ToolCallPart('record_order', {}, tool_call_id='order')]
            if self.path == 'paused':
                calls.append(ToolCallPart('check_stock', {}, tool_call_id='stock'))
            return ModelResponse(parts=calls)
        # Not counting `stock`, the sibling call of the `paused` path.
        steps = sum(
            isinstance(part, ToolReturnPart) and part.tool_call_id.startswith('stock-')
            for message in messages
            for part in message.parts
        )
        if steps < self.steps_after_resume:
            return ModelResponse(parts=[ToolCallPart('check_stock', {}, tool_call_id=f'stock-{steps}')])
        return ModelResponse(parts=[TextPart('done')])

    async def history(self) -> list[ModelMessage]:
        """A history a run left with `record_order` still to run, after which the quote changed."""
        paused = await self.agent.run('Order two.')
        messages = paused.all_messages()
        if self.path == 'unprocessed':
            messages = messages[:2]
        self.quote = 25
        self.needs_approval = self.path == 'deferred'
        self.prompt_runs = 0
        self.prompts_seen_by_model.clear()
        return messages

    async def resume(self, history: list[ModelMessage]) -> AgentRunResult[str | DeferredToolRequests]:
        results = DeferredToolResults(approvals={'order': True}) if self.path == 'deferred' else None
        return await self.agent.run(message_history=history, deferred_tool_results=results)


def system_prompts(messages: list[ModelMessage]) -> list[str]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, SystemPromptPart)
    ]


def message_shape(messages: list[ModelMessage]) -> list[tuple[str, list[tuple[str, object]]]]:
    """Which messages and parts there are, leaving out system prompt text, timestamps and ids."""
    return [
        (
            type(message).__name__,
            [
                (type(part).__name__, part.content if isinstance(part, ToolReturnPart | UserPromptPart) else None)
                for part in message.parts
            ],
        )
        for message in messages
    ]


@pytest.mark.moves_cache_prefix(reason='a rewrite-mode dynamic system prompt changes the start of the history')
@pytest.mark.parametrize('path', PATHS)
async def test_resumed_run_has_the_same_messages_as_without_the_rerun(path: ResumePath):
    """A static system prompt isn't re-run, so it shows which messages the run has without the re-run."""
    results: dict[bool, AgentRunResult[str | DeferredToolRequests]] = {}
    for dynamic in (False, True):
        shop = Shop(path, dynamic=dynamic, steps_after_resume=1)
        results[dynamic] = await shop.resume(await shop.history())

    static, rerun = results[False], results[True]
    assert message_shape(rerun.all_messages()) == message_shape(static.all_messages())
    assert message_shape(rerun.new_messages()) == message_shape(static.new_messages())
    assert system_prompts(rerun.new_messages()) == []
    assert system_prompts(rerun.all_messages()) == ['QUOTE=25']


@pytest.mark.moves_cache_prefix(reason='a rewrite-mode dynamic system prompt changes the start of the history')
@pytest.mark.parametrize('path', ['deferred', 'unprocessed'])
async def test_resumed_run_recording_an_unload_has_the_same_messages(path: Literal['deferred', 'unprocessed']):
    """An unload queued in `before_run` is recorded ahead of the resumed calls, before the prompt is re-run."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(isinstance(message, ModelResponse) for message in messages)
        if step == 0:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'orders'}, tool_call_id='load')])
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('record_order', {}, tool_call_id='order')])
        return ModelResponse(parts=[TextPart('done')])

    async def resume(dynamic: bool) -> AgentRunResult[str | DeferredToolRequests]:
        quote = 40
        toolset = FunctionToolset[None]()

        # The unload refuses the call, so it never runs.
        @toolset.tool_plain(requires_approval=True)
        def record_order() -> str:  # pragma: no cover
            return 'recorded'

        orders = Capability[None](id='orders', description='Orders.', toolsets=[toolset], defer_loading=True)
        hooks = Hooks[None]()
        resuming = False

        @hooks.on.before_run
        async def revoke(ctx: RunContext[None]) -> None:
            if resuming:
                ctx.unload_capability('orders')

        agent = Agent(
            FunctionModel(respond),
            deps_type=type(None),
            capabilities=[orders, hooks],
            output_type=[str, DeferredToolRequests],
        )

        @agent.system_prompt(dynamic=dynamic)
        def current_quote() -> str:
            return f'QUOTE={quote}'

        paused = await agent.run('Order two.')
        quote, resuming = 25, True
        results = DeferredToolResults(approvals={'order': True}) if path == 'deferred' else None
        history = paused.all_messages()
        return await agent.run(message_history=history, deferred_tool_results=results)

    static, rerun = await resume(False), await resume(True)

    assert message_shape(rerun.all_messages()) == message_shape(static.all_messages())
    assert message_shape(rerun.new_messages()) == message_shape(static.new_messages())
    assert [type(part).__name__ for part in rerun.new_messages()[0].parts] == snapshot(
        ['CapabilityLoadDeltaPart', 'ToolAvailabilityDeltaPart']
    )
    assert system_prompts(rerun.all_messages()) == ['QUOTE=25']
    # Recording the unload copied the history into the run's conversation, which gets the new prompt too.
    assert system_prompts(rerun.conversation.messages) == ['QUOTE=25']


@pytest.mark.moves_cache_prefix(reason='a rewrite-mode dynamic system prompt changes the start of the history')
async def test_prompt_rerun_reads_deps_the_resumed_tool_changed():
    """The re-run reuses the context the tool step built before the tools ran, whose `deps` are live.

    A prompt function sees what the resumed tool changed in `deps`, not a value from before the call.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert system_prompts(messages) == ['QUOTE=25']
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(respond), deps_type=list[int])

    @agent.system_prompt(dynamic=True)
    def current_quote(ctx: RunContext[list[int]]) -> str:
        return f'QUOTE={ctx.deps[-1]}'

    @agent.tool
    def reprice(ctx: RunContext[list[int]]) -> str:
        ctx.deps.append(25)
        return 'repriced'

    result = await agent.run(
        message_history=[
            ModelRequest(parts=[SystemPromptPart('QUOTE=40', dynamic_ref=current_quote.__qualname__)]),
            ModelResponse(parts=[ToolCallPart('reprice', {}, tool_call_id='reprice')]),
        ],
        deps=[40],
    )

    assert result.output == 'done'


@pytest.mark.moves_cache_prefix(reason='a rewrite-mode dynamic system prompt changes the start of the history')
@pytest.mark.parametrize('path', PATHS)
async def test_resumed_run_sends_new_prompt(path: ResumePath):
    shop = Shop(path)
    original_history = await shop.history()
    stored = ModelMessagesTypeAdapter.dump_json(original_history)
    history = ModelMessagesTypeAdapter.validate_json(stored)
    assert history == original_history

    result = await shop.resume(history)

    assert result.output == 'done'
    assert shop.prompts_seen_by_model == [['QUOTE=25']]
    assert system_prompts(result.all_messages()) == ['QUOTE=25']
    # The resumed tool ran before the re-run.
    assert shop.prompts_seen_by_tools == [['QUOTE=40']]
    assert ModelMessagesTypeAdapter.dump_json(history) == stored


@pytest.mark.parametrize('path', PATHS)
async def test_resumed_run_appends_changed_prompt_once(path: ResumePath):
    shop = Shop(path, on_change='append', steps_after_resume=2)
    history = await shop.history()

    result = await shop.resume(history)

    assert shop.prompt_runs == 1
    assert system_prompts(result.all_messages()) == ['QUOTE=40', 'QUOTE=25']
    (request,) = [
        message
        for message in result.new_messages()
        if isinstance(message, ModelRequest) and any(isinstance(part, SystemPromptPart) for part in message.parts)
    ]
    assert [type(part).__name__ for part in request.parts] == snapshot(['SystemPromptPart', 'ToolReturnPart'])


@pytest.mark.moves_cache_prefix(reason='a rewrite-mode dynamic system prompt changes the start of the history')
@pytest.mark.parametrize('path', PATHS)
async def test_resumed_run_reruns_prompt_once(path: ResumePath):
    shop = Shop(path, steps_after_resume=2)
    history = await shop.history()

    await shop.resume(history)

    assert shop.prompt_runs == 1
    assert shop.prompts_seen_by_model == [['QUOTE=25']] * 3


@pytest.mark.moves_cache_prefix(reason='a rewrite-mode dynamic system prompt changes the start of the history')
async def test_streamed_nodes_get_new_prompt():
    """A caller that drives `node.stream()` itself gets the re-run too."""
    shop = Shop('deferred')
    history = await shop.history()

    async with shop.agent.iter(
        message_history=history, deferred_tool_results=DeferredToolResults(approvals={'order': True})
    ) as run:
        async for node in run:
            if Agent.is_call_tools_node(node):
                async with node.stream(run.ctx) as events:
                    async for _ in events:
                        pass

    assert shop.prompts_seen_by_model == [['QUOTE=25']]


async def test_prompt_not_rerun_when_run_ends_with_the_calls():
    shop = Shop('paused')
    history = await shop.history()
    shop.needs_approval = True

    result = await shop.resume(history)

    assert isinstance(result.output, DeferredToolRequests)
    assert shop.prompt_runs == 0


async def test_failing_prompt_keeps_results_of_calls_that_ran():
    shop = Shop('deferred')
    history = await shop.history()
    shop.prompt_fails = True

    with capture_run_messages() as messages, pytest.raises(RuntimeError, match='no quote'):
        await shop.resume(history)

    last = messages[-1]
    assert isinstance(last, ModelRequest)
    assert [part.content for part in last.parts if isinstance(part, ToolReturnPart)] == ['recorded']
    assert not any(isinstance(part, UserPromptPart) for part in last.parts)


@pytest.mark.parametrize('history_has_prompt', [True, False])
async def test_resume_calls_validation_context_factory_no_more(history_has_prompt: bool):
    """Registering a dynamic system prompt doesn't call the factory again, whether or not it is re-run."""

    async def factory_calls(dynamic_prompt: bool) -> tuple[int, int]:
        calls: list[None] = []
        calls_at_tool: list[int] = []

        def validation_context(ctx: RunContext[None]) -> None:
            calls.append(None)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(respond), deps_type=type(None), validation_context=validation_context)

        def current_quote() -> str:
            return 'QUOTE=40'

        if dynamic_prompt:
            agent.system_prompt(dynamic=True)(current_quote)

        @agent.tool_plain
        def record_order() -> str:
            calls_at_tool.append(len(calls))
            return 'recorded'

        parts: list[ModelRequestPart] = [UserPromptPart('Order two.')]
        if history_has_prompt:
            parts.insert(0, SystemPromptPart('QUOTE=40', dynamic_ref=current_quote.__qualname__))
        await agent.run(
            message_history=[
                ModelRequest(parts=parts),
                ModelResponse(parts=[ToolCallPart('record_order', {}, tool_call_id='order')]),
            ]
        )
        return calls_at_tool[0], len(calls)

    at_tool, total = await factory_calls(dynamic_prompt=False)
    assert await factory_calls(dynamic_prompt=True) == (at_tool, total)

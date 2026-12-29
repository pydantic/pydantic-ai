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
    ModelResponse,
    RunContext,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    capture_run_messages,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.run import AgentRunResult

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

        @self.agent.system_prompt(dynamic=True, on_change=self.on_change)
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


@pytest.mark.moves_cache_prefix(reason='a rewrite-mode dynamic system prompt changes the start of the history')
@pytest.mark.parametrize('path', PATHS)
async def test_resumed_run_sends_new_prompt(path: ResumePath):
    shop = Shop(path)
    history = await shop.history()
    stored = ModelMessagesTypeAdapter.dump_json(history)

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

"""Compaction keeps the turn the model is answering when more requests trail it (#20268).

`ctx.enqueue()` in `before_model_request` appends a request after the one being answered. The tool result, or the
opening prompt, in front of it has not been read by the model yet.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelContextWindowExceededError
from pydantic_ai.messages import (
    CompactionPart,
    CompactionReason,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import Tool
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.compaction import (
    ClearToolResults,
    ResetCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
)
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLog
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY
from tests.harness.compaction._compact import handled

pytestmark = pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)


_SUMMARIZER = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('SUMMARY')]))


def _reset() -> list[AbstractCapability[None]]:
    work_log = WorkLog[None](InMemoryWorkLogStore())
    return [work_log, ResetCompaction(work_log, keep_messages=1)]


STRATEGIES: dict[str, Callable[[], list[AbstractCapability[None]]]] = {
    'sliding_window': lambda: [SlidingWindowCompaction(keep_messages=1)],
    'sliding_window_tokens': lambda: [SlidingWindowCompaction(keep_tokens=1, preserve_first_user_message=False)],
    'summarizing': lambda: [SummarizingCompaction(model=_SUMMARIZER, keep_messages=1)],
    'summarizing_tokens': lambda: [SummarizingCompaction(model=_SUMMARIZER, keep_tokens=1)],
    'summarizing_user_messages': lambda: [
        SummarizingCompaction(model=_SUMMARIZER, keep_messages=2, keep_user_messages=True)
    ],
    'reset': _reset,
    'clear_tool_results': lambda: [ClearToolResults(keep_turns=0)],
}


@dataclass
class _EnqueueAndCompact(AbstractCapability[None]):
    """Enqueues, unless `enqueue` is false, and requests compaction before the first request `when` accepts."""

    when: Callable[[RunContext[None], ModelRequestContext], bool]
    enqueue: bool = True
    reason: CompactionReason | None = 'manual'
    done: bool = False

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if not self.done and self.when(ctx, request_context):
            self.done = True
            if self.enqueue:
                ctx.enqueue('REMINDER')
            if self.reason is not None:
                ctx.request_compaction(reason=self.reason)
        return request_context


def _after_tool(ctx: RunContext[None], request_context: ModelRequestContext) -> bool:
    return any(isinstance(part, ToolReturnPart) for part in request_context.messages[-1].parts)


def _first_step(ctx: RunContext[None], request_context: ModelRequestContext) -> bool:
    return True


def _second_step(ctx: RunContext[None], request_context: ModelRequestContext) -> bool:
    return ctx.run_step > 1


def _render(messages: list[ModelMessage]) -> str:
    """Each message as its parts, with what tells them apart."""

    def part_name(part: ModelRequestPart | ModelResponsePart) -> str:
        name = type(part).__name__.removesuffix('Part')
        if isinstance(part, ToolCallPart | ToolReturnPart):
            return f'{name}:{part.tool_name}'
        if isinstance(part, UserPromptPart):
            return f'{name}:{str(part.content)[:12]}'
        return name

    return ' '.join(
        f'{"Req" if isinstance(message, ModelRequest) else "Resp"}[{",".join(map(part_name, message.parts))}]'
        for message in messages
    )


@dataclass
class _Script:
    """A model that answers from `responses` by call number, recording what it receives."""

    responses: list[Callable[[AgentInfo], list[ModelResponsePart]]]
    requests: list[list[ModelMessage]] = field(default_factory=list[list[ModelMessage]])

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.requests.append(list(messages))
        return ModelResponse(parts=self.responses[min(len(self.requests), len(self.responses)) - 1](info))


def _text(info: AgentInfo) -> list[ModelResponsePart]:
    return [TextPart('done')]


def _final(info: AgentInfo) -> list[ModelResponsePart]:
    return [ToolCallPart(info.output_tools[0].name, {'x': 'OUT'}, tool_call_id='output')]


def _invalid_final(info: AgentInfo) -> list[ModelResponsePart]:
    return [ToolCallPart(info.output_tools[0].name, {}, tool_call_id='invalid')]


def _calls(*names: str) -> Callable[[AgentInfo], list[ModelResponsePart]]:
    return lambda info: [ToolCallPart(name, {}, tool_call_id=f'call_{name}') for name in names]


class _Output(BaseModel):
    x: str


def _a() -> str:
    return 'RESULT_A'


def _b() -> str:
    return 'RESULT_B'


def _retry() -> str:
    raise ModelRetry('again')


async def _submit(ctx: RunContext[None]) -> str:
    await ctx.submit_output('final_result', {'response': 'SUBMITTED'})
    return 'SUBMIT_RETURN'


_TOOLS = FunctionToolset[None](
    tools=[
        Tool(_a, name='a'),
        Tool(_b, name='b', requires_approval=True),
        Tool(_retry, name='retry'),
        Tool(_submit, name='submit'),
    ]
)


Shape = Literal[
    'tool step',
    'first step',
    'earlier output',
    'earlier output without tool kind',
    'earlier submitted output',
    'when idle',
    'deferred',
    'retry wins',
    'output retry',
]
SHAPES: tuple[Shape, ...] = Shape.__args__


class _QueueWhenIdle(AbstractCapability[None]):
    done = False

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if not self.done:
            self.done = True
            ctx.enqueue('IDLE', priority='when_idle')
        return request_context


async def _sent(shape: Shape, strategy: str, *, enqueue: bool) -> str:
    """The last request the model receives in *shape*, compacted by *strategy* on the step under test."""
    capabilities = STRATEGIES[strategy]()

    def compacting(when: Callable[[RunContext[None], ModelRequestContext], bool]) -> _EnqueueAndCompact:
        return _EnqueueAndCompact(when, enqueue)

    if shape in ('tool step', 'first step'):
        first = shape == 'first step'
        script = _Script([_text] if first else [_calls('a'), _text])
        agent = Agent(
            FunctionModel(script),
            deps_type=type(None),
            toolsets=[_TOOLS],
            capabilities=[compacting(_first_step if first else _after_tool), *capabilities],
        )
        await agent.run('OPENING')
    elif shape.startswith('earlier'):
        submitted = shape == 'earlier submitted output'
        earlier = _Script([_calls('submit') if submitted else _final])
        first_agent = Agent(
            FunctionModel(earlier), deps_type=type(None), toolsets=[_TOOLS], output_type=str if submitted else _Output
        )
        history = (await first_agent.run('FIRST')).all_messages()
        if shape == 'earlier output without tool kind':
            for message in history:
                for part in message.parts:
                    if type(part) is ToolReturnPart:
                        part.tool_kind = None
        script = _Script([_text])
        agent = Agent(
            FunctionModel(script),
            deps_type=type(None),
            capabilities=[compacting(_first_step), *capabilities],
        )
        await agent.run('SECOND', message_history=history)
    elif shape == 'when idle':
        script = _Script([_final, _final])
        agent = Agent(
            FunctionModel(script),
            deps_type=type(None),
            output_type=_Output,
            capabilities=[_QueueWhenIdle(), compacting(_second_step), *capabilities],
        )
        await agent.run('OPENING')
    elif shape == 'deferred':
        script = _Script([_calls('a', 'b')])
        first_agent = Agent(
            FunctionModel(script), deps_type=type(None), toolsets=[_TOOLS], output_type=[str, DeferredToolRequests]
        )
        history = (await first_agent.run('OPENING')).all_messages()
        script = _Script([_text])
        agent = Agent(
            FunctionModel(script),
            deps_type=type(None),
            toolsets=[_TOOLS],
            capabilities=[compacting(_first_step), *capabilities],
        )
        await agent.run(message_history=history, deferred_tool_results=DeferredToolResults(approvals={'call_b': True}))
    elif shape == 'retry wins':
        script = _Script([lambda info: [*_calls('retry')(info), *_final(info)], _final])
        agent = Agent(
            FunctionModel(script),
            deps_type=type(None),
            toolsets=[_TOOLS],
            output_type=_Output,
            capabilities=[compacting(_after_tool), *capabilities],
        )
        await agent.run('OPENING')
    else:
        script = _Script([_invalid_final, _final])
        agent = Agent(
            FunctionModel(script),
            deps_type=type(None),
            output_type=_Output,
            capabilities=[compacting(_second_step), *capabilities],
        )
        await agent.run('OPENING')
    return _render(script.requests[-1])


@pytest.mark.parametrize('strategy', STRATEGIES)
async def test_an_enqueued_request_keeps_the_unread_tool_result(strategy: str) -> None:
    script = _Script([_calls('a'), _text])
    agent = Agent(
        FunctionModel(script),
        deps_type=type(None),
        toolsets=[_TOOLS],
        capabilities=[_EnqueueAndCompact(_after_tool), *STRATEGIES[strategy]()],
    )

    await agent.run('OPENING')

    assert 'RESULT_A' in repr(script.requests[-1])


@pytest.mark.parametrize('strategy', STRATEGIES)
async def test_an_enqueued_request_keeps_the_unread_opening_prompt(strategy: str) -> None:
    script = _Script([_text])
    agent = Agent(
        FunctionModel(script),
        deps_type=type(None),
        capabilities=[_EnqueueAndCompact(_first_step), *STRATEGIES[strategy]()],
    )
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('earlier question')]),
        ModelResponse(parts=[TextPart('earlier answer')]),
    ]

    await agent.run('OPENING', message_history=history)

    assert 'OPENING' in repr(script.requests[-1])


async def _earlier_result_with_one_turn_kept(reason: CompactionReason) -> object:
    """The earlier turn's tool result after `ClearToolResults(keep_turns=1)`, with a request enqueued behind the prompt."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('FIRST')], run_id='earlier'),
        ModelResponse(parts=[ToolCallPart('a', {}, tool_call_id='earlier')], run_id='earlier'),
        ModelRequest(parts=[ToolReturnPart('a', 'RESULT_EARLIER', tool_call_id='earlier')], run_id='earlier'),
        ModelRequest(parts=[UserPromptPart('SECOND')], run_id='new'),
        ModelRequest(parts=[UserPromptPart('REMINDER')], run_id='new'),
    ]

    compacted = await handled(ClearToolResults[None](keep_turns=1), history, reason=reason)

    earlier = compacted[-3].parts[0]
    assert isinstance(earlier, ToolReturnPart)
    return earlier.content


async def test_an_enqueued_request_does_not_count_as_a_turn() -> None:
    assert await _earlier_result_with_one_turn_kept('manual') == 'RESULT_EARLIER'


async def test_an_enqueued_request_counts_as_a_turn_after_an_overflow() -> None:
    assert await _earlier_result_with_one_turn_kept('context_overflow') == '[tool result cleared]'


async def test_an_enqueued_request_keeps_the_unread_tool_result_with_no_token_budget() -> None:
    """With `keep_tokens=0`, the kept user turns leave a tail of one message, which the unread result must survive."""
    script = _Script([_calls('a'), _text])
    agent = Agent(
        FunctionModel(script),
        deps_type=type(None),
        toolsets=[_TOOLS],
        capabilities=[
            _EnqueueAndCompact(_after_tool),
            SummarizingCompaction(model=_SUMMARIZER, keep_tokens=0, keep_user_messages=True),
        ],
    )

    await agent.run('OPENING')

    assert 'RESULT_A' in repr(script.requests[-1])


@pytest.mark.parametrize('reason', ['threshold', 'manual'])
@pytest.mark.parametrize('strategy', STRATEGIES)
async def test_an_overflow_after_compacting_retries_with_a_smaller_request(
    strategy: str, reason: CompactionReason
) -> None:
    """A tool result too big for the window is kept until the provider rejects it, then compacted as before."""
    sizes: list[int] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sizes.append(len(repr(messages)))
        if len(sizes) == 1:
            return ModelResponse(parts=[ToolCallPart('big', {}, tool_call_id='big')])
        if 'BIG BIG' in repr(messages):
            raise ModelContextWindowExceededError('function', 'too long')
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model),
        deps_type=type(None),
        capabilities=[_EnqueueAndCompact(_after_tool, reason=reason), *STRATEGIES[strategy]()],
    )

    @agent.tool_plain
    def big() -> str:
        return 'BIG ' * 2_000

    result = await agent.run('OPENING')

    assert result.output == 'done'
    assert sizes[-1] < sizes[-2]


AS_ON_MAIN = snapshot(
    {
        'sliding_window: tool step': 'Req[UserPrompt:OPENING] Resp[ToolCall:a] Req[ToolReturn:a]',
        'sliding_window_tokens: tool step': 'Req[Compaction] Resp[ToolCall:a] Req[ToolReturn:a]',
        'summarizing: tool step': 'Req[Compaction] Resp[ToolCall:a] Req[ToolReturn:a]',
        'summarizing_tokens: tool step': 'Req[Compaction] Resp[ToolCall:a] Req[ToolReturn:a]',
        'summarizing_user_messages: tool step': 'Req[Compaction,UserPrompt:[TextContent] Resp[ToolCall:a] Req[ToolReturn:a]',
        'reset: tool step': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:OPENING] Resp[ToolCall:a] Req[ToolReturn:a]',
        'clear_tool_results: tool step': 'Req[UserPrompt:OPENING] Resp[ToolCall:a] Req[ToolReturn:a]',
        'sliding_window: first step': 'Req[UserPrompt:OPENING]',
        'sliding_window_tokens: first step': 'Req[UserPrompt:OPENING]',
        'summarizing: first step': 'Req[UserPrompt:OPENING]',
        'summarizing_tokens: first step': 'Req[UserPrompt:OPENING]',
        'summarizing_user_messages: first step': 'Req[UserPrompt:OPENING]',
        'reset: first step': 'Req[UserPrompt:OPENING]',
        'clear_tool_results: first step': 'Req[UserPrompt:OPENING]',
        'sliding_window: earlier output': 'Req[Compaction,UserPrompt:FIRST,UserPrompt:SECOND]',
        'sliding_window_tokens: earlier output': 'Req[Compaction,UserPrompt:SECOND]',
        'summarizing: earlier output': 'Req[Compaction,UserPrompt:SECOND]',
        'summarizing_tokens: earlier output': 'Req[Compaction,UserPrompt:SECOND]',
        'summarizing_user_messages: earlier output': 'Req[Compaction,UserPrompt:[TextContent,UserPrompt:SECOND]',
        'reset: earlier output': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:FIRST,UserPrompt:SECOND]',
        'clear_tool_results: earlier output': 'Req[Compaction,UserPrompt:FIRST] Resp[ToolCall:final_result] Req[ToolReturn:final_result,UserPrompt:SECOND]',
        'sliding_window: earlier output without tool kind': 'Req[Compaction,UserPrompt:FIRST,UserPrompt:SECOND]',
        'sliding_window_tokens: earlier output without tool kind': 'Req[Compaction,UserPrompt:SECOND]',
        'summarizing: earlier output without tool kind': 'Req[Compaction,UserPrompt:SECOND]',
        'summarizing_tokens: earlier output without tool kind': 'Req[Compaction,UserPrompt:SECOND]',
        'summarizing_user_messages: earlier output without tool kind': 'Req[Compaction,UserPrompt:[TextContent,UserPrompt:SECOND]',
        'reset: earlier output without tool kind': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:FIRST,UserPrompt:SECOND]',
        'clear_tool_results: earlier output without tool kind': 'Req[Compaction,UserPrompt:FIRST] Resp[ToolCall:final_result] Req[ToolReturn:final_result,UserPrompt:SECOND]',
        'sliding_window: earlier submitted output': 'Req[Compaction,UserPrompt:FIRST,UserPrompt:SECOND,UserPrompt:<system>The ]',
        'sliding_window_tokens: earlier submitted output': 'Req[Compaction,UserPrompt:SECOND,UserPrompt:<system>The ]',
        'summarizing: earlier submitted output': 'Req[Compaction,UserPrompt:SECOND,UserPrompt:<system>The ]',
        'summarizing_tokens: earlier submitted output': 'Req[Compaction,UserPrompt:SECOND,UserPrompt:<system>The ]',
        'summarizing_user_messages: earlier submitted output': 'Req[Compaction,UserPrompt:[TextContent,UserPrompt:SECOND,UserPrompt:<system>The ]',
        'reset: earlier submitted output': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:FIRST,UserPrompt:SECOND,UserPrompt:<system>The ]',
        'clear_tool_results: earlier submitted output': 'Req[Compaction,UserPrompt:FIRST] Resp[ToolCall:submit] Req[ToolReturn:submit,UserPrompt:SECOND,UserPrompt:<system>The ]',
        'sliding_window: when idle': 'Req[Compaction,UserPrompt:OPENING,UserPrompt:IDLE]',
        'sliding_window_tokens: when idle': 'Req[Compaction,UserPrompt:IDLE]',
        'summarizing: when idle': 'Req[Compaction,UserPrompt:IDLE]',
        'summarizing_tokens: when idle': 'Req[Compaction,UserPrompt:IDLE]',
        'summarizing_user_messages: when idle': 'Req[Compaction,UserPrompt:[TextContent,UserPrompt:IDLE]',
        'reset: when idle': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:OPENING,UserPrompt:IDLE]',
        'clear_tool_results: when idle': 'Req[UserPrompt:OPENING] Resp[ToolCall:final_result] Req[ToolReturn:final_result,UserPrompt:IDLE]',
        'sliding_window: deferred': 'Req[UserPrompt:OPENING] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b]',
        'sliding_window_tokens: deferred': 'Req[Compaction] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b]',
        'summarizing: deferred': 'Req[Compaction] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b]',
        'summarizing_tokens: deferred': 'Req[Compaction] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b]',
        'summarizing_user_messages: deferred': 'Req[Compaction,UserPrompt:[TextContent] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b]',
        'reset: deferred': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:OPENING] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b]',
        'clear_tool_results: deferred': 'Req[UserPrompt:OPENING] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b]',
        'sliding_window: retry wins': 'Req[UserPrompt:OPENING] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result]',
        'sliding_window_tokens: retry wins': 'Req[Compaction] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result]',
        'summarizing: retry wins': 'Req[Compaction] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result]',
        'summarizing_tokens: retry wins': 'Req[Compaction] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result]',
        'summarizing_user_messages: retry wins': 'Req[Compaction,UserPrompt:[TextContent] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result]',
        'reset: retry wins': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:OPENING] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result]',
        'clear_tool_results: retry wins': 'Req[UserPrompt:OPENING] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result]',
        'sliding_window: output retry': 'Req[UserPrompt:OPENING] Resp[ToolCall:final_result] Req[ToolReturn:final_result]',
        'sliding_window_tokens: output retry': 'Req[Compaction] Resp[ToolCall:final_result] Req[ToolReturn:final_result]',
        'summarizing: output retry': 'Req[Compaction] Resp[ToolCall:final_result] Req[ToolReturn:final_result]',
        'summarizing_tokens: output retry': 'Req[Compaction] Resp[ToolCall:final_result] Req[ToolReturn:final_result]',
        'summarizing_user_messages: output retry': 'Req[Compaction,UserPrompt:[TextContent] Resp[ToolCall:final_result] Req[ToolReturn:final_result]',
        'reset: output retry': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:OPENING] Resp[ToolCall:final_result] Req[ToolReturn:final_result]',
        'clear_tool_results: output retry': 'Req[UserPrompt:OPENING] Resp[ToolCall:final_result] Req[ToolReturn:final_result]',
        'sliding_window: output retry, enqueued': 'Req[Compaction,UserPrompt:OPENING,UserPrompt:REMINDER]',
        'sliding_window_tokens: output retry, enqueued': 'Req[Compaction,UserPrompt:REMINDER]',
        'summarizing: output retry, enqueued': 'Req[Compaction,UserPrompt:REMINDER]',
        'summarizing_tokens: output retry, enqueued': 'Req[Compaction,UserPrompt:REMINDER]',
        'summarizing_user_messages: output retry, enqueued': 'Req[Compaction,UserPrompt:[TextContent,UserPrompt:REMINDER]',
        'reset: output retry, enqueued': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:OPENING,UserPrompt:REMINDER]',
        'clear_tool_results: output retry, enqueued': 'Req[UserPrompt:OPENING] Resp[ToolCall:final_result] Req[ToolReturn:final_result,UserPrompt:REMINDER]',
        'sliding_window: resumed request from an earlier run': 'Req[Compaction] Req[UserPrompt:old question] Req[UserPrompt:REMINDER]',
        'sliding_window_tokens: resumed request from an earlier run': 'Req[Compaction] Req[UserPrompt:REMINDER]',
        'summarizing: resumed request from an earlier run': 'Req[Compaction] Req[UserPrompt:REMINDER]',
        'summarizing_tokens: resumed request from an earlier run': 'Req[Compaction] Req[UserPrompt:REMINDER]',
        'summarizing_user_messages: resumed request from an earlier run': 'Req[Compaction] Req[UserPrompt:[TextContent] Req[UserPrompt:REMINDER]',
        'reset: resumed request from an earlier run': 'Req[Compaction,ResetNotice] Req[UserPrompt:old question] Req[UserPrompt:OPENING] Req[UserPrompt:REMINDER]',
        'clear_tool_results: resumed request from an earlier run': 'Req[UserPrompt:old question] Resp[Text] Req[UserPrompt:OPENING] Req[UserPrompt:REMINDER]',
        'sliding_window: history without run ids': 'Req[Compaction] Req[UserPrompt:old question] Req[UserPrompt:REMINDER]',
        'sliding_window_tokens: history without run ids': 'Req[Compaction] Req[UserPrompt:REMINDER]',
        'summarizing: history without run ids': 'Req[Compaction] Req[UserPrompt:REMINDER]',
        'summarizing_tokens: history without run ids': 'Req[Compaction] Req[UserPrompt:REMINDER]',
        'summarizing_user_messages: history without run ids': 'Req[Compaction] Req[UserPrompt:[TextContent] Req[UserPrompt:[TextContent] Req[UserPrompt:REMINDER]',
        'reset: history without run ids': 'Req[Compaction,ResetNotice] Req[UserPrompt:old question] Req[UserPrompt:OPENING] Req[UserPrompt:REMINDER]',
        'clear_tool_results: history without run ids': 'Req[Compaction] Req[UserPrompt:old question] Resp[Text] Req[UserPrompt:OPENING] Resp[ToolCall:a] Req[ToolReturn:a] Req[UserPrompt:REMINDER]',
        "sliding_window: provider's compaction in the active response": 'Req[Compaction] Req[UserPrompt:old question] Req[UserPrompt:REMINDER]',
        "sliding_window_tokens: provider's compaction in the active response": 'Req[Compaction] Req[UserPrompt:REMINDER]',
        "summarizing: provider's compaction in the active response": 'Req[Compaction] Req[UserPrompt:REMINDER]',
        "summarizing_tokens: provider's compaction in the active response": 'Req[Compaction] Req[UserPrompt:REMINDER]',
        "summarizing_user_messages: provider's compaction in the active response": 'Req[Compaction] Req[UserPrompt:[TextContent] Req[UserPrompt:[TextContent] Req[UserPrompt:REMINDER]',
        "reset: provider's compaction in the active response": 'Req[Compaction,ResetNotice] Req[UserPrompt:old question] Req[UserPrompt:OPENING] Req[UserPrompt:REMINDER]',
        "clear_tool_results: provider's compaction in the active response": 'Req[UserPrompt:old question] Resp[Text] Req[UserPrompt:OPENING] Resp[Compaction,ToolCall:a] Req[ToolReturn:a] Req[UserPrompt:REMINDER]',
    }
)
"""What the model receives where nothing enqueued trails the turn, or where the turn can't be told apart."""


@pytest.mark.parametrize('strategy', STRATEGIES)
@pytest.mark.parametrize('shape', SHAPES)
async def test_nothing_changes_without_an_enqueued_request(shape: Shape, strategy: str) -> None:
    assert await _sent(shape, strategy, enqueue=False) == AS_ON_MAIN[f'{strategy}: {shape}']


@pytest.mark.parametrize('strategy', STRATEGIES)
async def test_an_output_retry_with_an_enqueued_request_compacts_as_before(strategy: str) -> None:
    assert await _sent('output retry', strategy, enqueue=True) == AS_ON_MAIN[f'{strategy}: output retry, enqueued']


def _old() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('old question')], run_id='old'),
        ModelResponse(parts=[TextPart('old answer')], run_id='old'),
    ]


def _tool_step(run_id: str | None, *response: ModelResponsePart) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('OPENING')], run_id=run_id),
        ModelResponse(parts=[*response, ToolCallPart('a', {}, tool_call_id='c')], run_id=run_id),
        ModelRequest(parts=[ToolReturnPart('a', 'RESULT_A', tool_call_id='c')], run_id=run_id),
        ModelRequest(parts=[UserPromptPart('REMINDER')], run_id=run_id),
    ]


UNTOLD_TURNS: dict[str, list[ModelMessage]] = {
    'resumed request from an earlier run': [
        *_old(),
        ModelRequest(parts=[UserPromptPart('OPENING')], run_id='earlier'),
        ModelRequest(parts=[UserPromptPart('REMINDER')], run_id='new'),
    ],
    'history without run ids': [*_old(), *_tool_step(None)],
    "provider's compaction in the active response": [
        *_old(),
        *_tool_step('new', CompactionPart(content='compacted', provider_name='openai')),
    ],
}


@pytest.mark.parametrize('strategy', STRATEGIES)
@pytest.mark.parametrize('history', UNTOLD_TURNS)
async def test_a_turn_that_cannot_be_told_apart_compacts_as_before(history: str, strategy: str) -> None:
    capability = STRATEGIES[strategy]()[-1]
    compacted = await handled(capability, UNTOLD_TURNS[history])

    assert _render(compacted) == AS_ON_MAIN[f'{strategy}: {history}']


KEPT = snapshot(
    {
        'sliding_window: tool step': 'Req[UserPrompt:OPENING] Resp[ToolCall:a] Req[ToolReturn:a,UserPrompt:REMINDER]',
        'sliding_window_tokens: tool step': 'Req[Compaction] Resp[ToolCall:a] Req[ToolReturn:a,UserPrompt:REMINDER]',
        'summarizing: tool step': 'Req[Compaction] Resp[ToolCall:a] Req[ToolReturn:a,UserPrompt:REMINDER]',
        'summarizing_tokens: tool step': 'Req[Compaction] Resp[ToolCall:a] Req[ToolReturn:a,UserPrompt:REMINDER]',
        'summarizing_user_messages: tool step': 'Req[Compaction,UserPrompt:[TextContent] Resp[ToolCall:a] Req[ToolReturn:a,UserPrompt:REMINDER]',
        'reset: tool step': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:OPENING] Resp[ToolCall:a] Req[ToolReturn:a,UserPrompt:REMINDER]',
        'clear_tool_results: tool step': 'Req[UserPrompt:OPENING] Resp[ToolCall:a] Req[ToolReturn:a,UserPrompt:REMINDER]',
        'sliding_window: first step': 'Req[UserPrompt:OPENING,UserPrompt:REMINDER]',
        'sliding_window_tokens: first step': 'Req[UserPrompt:OPENING,UserPrompt:REMINDER]',
        'summarizing: first step': 'Req[UserPrompt:OPENING,UserPrompt:REMINDER]',
        'summarizing_tokens: first step': 'Req[UserPrompt:OPENING,UserPrompt:REMINDER]',
        'summarizing_user_messages: first step': 'Req[UserPrompt:OPENING,UserPrompt:REMINDER]',
        'reset: first step': 'Req[UserPrompt:OPENING,UserPrompt:REMINDER]',
        'clear_tool_results: first step': 'Req[UserPrompt:OPENING,UserPrompt:REMINDER]',
        'sliding_window: earlier output': 'Req[Compaction,UserPrompt:FIRST,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'sliding_window_tokens: earlier output': 'Req[Compaction,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'summarizing: earlier output': 'Req[Compaction,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'summarizing_tokens: earlier output': 'Req[Compaction,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'summarizing_user_messages: earlier output': 'Req[Compaction,UserPrompt:[TextContent,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'reset: earlier output': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:FIRST,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'clear_tool_results: earlier output': 'Req[Compaction,UserPrompt:FIRST] Resp[ToolCall:final_result] Req[ToolReturn:final_result,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'sliding_window: earlier output without tool kind': 'Req[Compaction,UserPrompt:FIRST,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'sliding_window_tokens: earlier output without tool kind': 'Req[Compaction,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'summarizing: earlier output without tool kind': 'Req[Compaction,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'summarizing_tokens: earlier output without tool kind': 'Req[Compaction,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'summarizing_user_messages: earlier output without tool kind': 'Req[Compaction,UserPrompt:[TextContent,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'reset: earlier output without tool kind': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:FIRST,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'clear_tool_results: earlier output without tool kind': 'Req[Compaction,UserPrompt:FIRST] Resp[ToolCall:final_result] Req[ToolReturn:final_result,UserPrompt:SECOND,UserPrompt:REMINDER]',
        'sliding_window: earlier submitted output': 'Req[Compaction,UserPrompt:FIRST,UserPrompt:SECOND,UserPrompt:REMINDER,UserPrompt:<system>The ]',
        'sliding_window_tokens: earlier submitted output': 'Req[Compaction,UserPrompt:SECOND,UserPrompt:REMINDER,UserPrompt:<system>The ]',
        'summarizing: earlier submitted output': 'Req[Compaction,UserPrompt:SECOND,UserPrompt:REMINDER,UserPrompt:<system>The ]',
        'summarizing_tokens: earlier submitted output': 'Req[Compaction,UserPrompt:SECOND,UserPrompt:REMINDER,UserPrompt:<system>The ]',
        'summarizing_user_messages: earlier submitted output': 'Req[Compaction,UserPrompt:[TextContent,UserPrompt:SECOND,UserPrompt:REMINDER,UserPrompt:<system>The ]',
        'reset: earlier submitted output': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:FIRST,UserPrompt:SECOND,UserPrompt:REMINDER,UserPrompt:<system>The ]',
        'clear_tool_results: earlier submitted output': 'Req[Compaction,UserPrompt:FIRST] Resp[ToolCall:submit] Req[ToolReturn:submit,UserPrompt:SECOND,UserPrompt:REMINDER,UserPrompt:<system>The ]',
        'sliding_window: when idle': 'Req[Compaction,UserPrompt:OPENING,UserPrompt:IDLE,UserPrompt:REMINDER]',
        'sliding_window_tokens: when idle': 'Req[Compaction,UserPrompt:IDLE,UserPrompt:REMINDER]',
        'summarizing: when idle': 'Req[Compaction,UserPrompt:IDLE,UserPrompt:REMINDER]',
        'summarizing_tokens: when idle': 'Req[Compaction,UserPrompt:IDLE,UserPrompt:REMINDER]',
        'summarizing_user_messages: when idle': 'Req[Compaction,UserPrompt:[TextContent,UserPrompt:IDLE,UserPrompt:REMINDER]',
        'reset: when idle': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:OPENING,UserPrompt:IDLE,UserPrompt:REMINDER]',
        'clear_tool_results: when idle': 'Req[UserPrompt:OPENING] Resp[ToolCall:final_result] Req[ToolReturn:final_result,UserPrompt:IDLE,UserPrompt:REMINDER]',
        'sliding_window: deferred': 'Req[UserPrompt:OPENING] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b,UserPrompt:REMINDER]',
        'sliding_window_tokens: deferred': 'Req[Compaction] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b,UserPrompt:REMINDER]',
        'summarizing: deferred': 'Req[Compaction] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b,UserPrompt:REMINDER]',
        'summarizing_tokens: deferred': 'Req[Compaction] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b,UserPrompt:REMINDER]',
        'summarizing_user_messages: deferred': 'Req[Compaction,UserPrompt:[TextContent] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b,UserPrompt:REMINDER]',
        'reset: deferred': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:OPENING] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b,UserPrompt:REMINDER]',
        'clear_tool_results: deferred': 'Req[UserPrompt:OPENING] Resp[ToolCall:a,ToolCall:b] Req[ToolReturn:a,ToolReturn:b,UserPrompt:REMINDER]',
        'sliding_window: retry wins': 'Req[UserPrompt:OPENING] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result,UserPrompt:REMINDER]',
        'sliding_window_tokens: retry wins': 'Req[Compaction] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result,UserPrompt:REMINDER]',
        'summarizing: retry wins': 'Req[Compaction] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result,UserPrompt:REMINDER]',
        'summarizing_tokens: retry wins': 'Req[Compaction] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result,UserPrompt:REMINDER]',
        'summarizing_user_messages: retry wins': 'Req[Compaction,UserPrompt:[TextContent] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result,UserPrompt:REMINDER]',
        'reset: retry wins': 'Req[Compaction,UserPrompt:<system>The ,UserPrompt:OPENING] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result,UserPrompt:REMINDER]',
        'clear_tool_results: retry wins': 'Req[UserPrompt:OPENING] Resp[ToolCall:retry,ToolCall:final_result] Req[ToolReturn:retry,ToolReturn:final_result,UserPrompt:REMINDER]',
    }
)
"""What the model receives where an enqueued request trails the turn."""


@pytest.mark.parametrize('strategy', STRATEGIES)
@pytest.mark.parametrize('shape', [shape for shape in SHAPES if shape != 'output retry'])
async def test_the_turn_is_kept_ahead_of_an_enqueued_request(shape: Shape, strategy: str) -> None:
    assert await _sent(shape, strategy, enqueue=True) == KEPT[f'{strategy}: {shape}']

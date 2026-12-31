"""When a durable run asks which count the token estimate takes, and what reads the answer.

The estimate counts lowered statements from before the current instruction window, which it once left out. A run
recorded before keeps the old count, so these pin where the engine is asked, ahead of every reader of the estimate.

Not VCR tests: they pin when the engine is asked, which no provider response shows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from pydantic_ai import (
    Agent,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai._token_estimate import estimate_token_count
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    CompactionRequest,
    CompactionResult,
    DynamicCapability,
    ModelFallback,
)
from pydantic_ai.durable_exec._base import LOWERED_STATEMENT_ESTIMATE_PATCH
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    CapabilitySource,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionId,
    InstructionPart,
)
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.toolsets._definition_authority import DefinitionAuthorityToolset
from pydantic_ai_harness.compaction import CompactOnRequest

from ..function_model_prefix import INSTRUCTIONS_CHANGE_MID_RUN
from .test_durable_unit_side_effects import JournalDurability

_RULE = 'LOWERED-RULE'


def _count_rule(text: str) -> int:
    return text.count(_RULE)


class _Engine(JournalDurability):
    """A journaled engine that answers the estimate's patch with `answer`, logging each time it's asked."""

    def __init__(self, answer: bool, log: list[object], *, fallback: Model | None = None) -> None:
        super().__init__({}, models={'fallback': fallback} if fallback else None)
        self.answer = answer
        self.log = log

    async def _patched(self, patch_id: str) -> bool:
        if patch_id == LOWERED_STATEMENT_ESTIMATE_PATCH:
            self.log.append('asked')
            return self.answer
        return await super()._patched(patch_id)


@dataclass
class _Notes(AbstractCapability[Any]):
    def get_instructions(self) -> str:
        return _RULE


class _Declines(AbstractCapability[Any]):
    """Takes a requested compaction and compacts nothing."""

    async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult | None:
        return None


@dataclass
class _Reader(AbstractCapability[Any]):
    """Reads the estimate where `CompactionThreshold` does."""

    log: list[object]

    async def prepare_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.log.append(estimate_token_count(request_context.messages, _count_rule))
        return request_context


def _statement() -> InstructionDeltaPart:
    return InstructionDeltaPart(
        id=InstructionId(CapabilityInstructionSource(''), name='notes'),
        content=_RULE,
        source=CapabilitySource(capability_id=':notes', authority='user'),
    )


def _history(*first: InstructionDeltaPart | InstructionBaselinePart, boundary: bool = True) -> list[ModelMessage]:
    """Two turns: the first request holds `first`, and the second opens a new window if `boundary`."""
    return [
        ModelRequest(parts=[UserPromptPart('Hi'), *first]),
        ModelResponse(parts=[TextPart('ok')]),
        ModelRequest(parts=[UserPromptPart('Hi'), *([InstructionBaselinePart(instructions=[])] if boundary else [])]),
        ModelResponse(parts=[TextPart('ok')]),
    ]


def _reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # Two tool calls, then an answer.
    calls = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
    if calls < 2 and any(tool.name == 'step' for tool in info.function_tools):
        return ModelResponse(parts=[ToolCallPart('step', {}, tool_call_id=f'call-{calls}')])
    return ModelResponse(parts=[TextPart('ok')])


@pytest.mark.parametrize(
    'history',
    [
        pytest.param(_history(_statement(), boundary=False), id='statement-without-a-boundary'),
        pytest.param(_history(), id='boundary-without-a-statement'),
        pytest.param(_history(InstructionBaselinePart(instructions=[]), _statement(), boundary=False), id='before'),
    ],
)
async def test_no_ask_while_the_two_counts_are_equal(history: list[ModelMessage]):
    log: list[object] = []
    agent = Agent(FunctionModel(_reply), name='equal', capabilities=[_Engine(False, log), _Reader(log)])

    await agent.run('Hi', message_history=history)

    assert 'asked' not in log


@pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN)
@pytest.mark.parametrize('answer', [True, False])
@pytest.mark.parametrize('source', ['per-step-capability', 'gate-catalog'])
async def test_a_statement_first_made_mid_run_is_asked_about_before_it_is_read(answer: bool, source: str):
    """A new window each step follows a statement the run's second step makes, so the third step asks, once."""
    log: list[object] = []
    capabilities: list[AbstractCapability[object]] = [_Engine(answer, log), _Reader(log)]
    toolsets: list[DefinitionAuthorityToolset[object]] = []

    if source == 'per-step-capability':

        def per_step(ctx: RunContext[object]) -> AbstractCapability[object] | None:
            # A per-step factory returns only on-demand capabilities, so what's stated is the catalog entry.
            if ctx.run_step < 2:
                return None
            return Capability[object](id='notes', description=_RULE, defer_loading=True).with_authority('user')

        capabilities.append(DynamicCapability(per_step, per_run_step=True, id='per_step'))
    else:

        async def from_second_step(ctx: RunContext[object], tool_def: ToolDefinition) -> ToolDefinition | None:
            return tool_def if ctx.run_step >= 2 else None

        def lookup() -> str:
            raise NotImplementedError

        docs = FunctionToolset[object](id='docs')
        docs.add_function(lookup, description=_RULE, prepare=from_second_step)
        toolsets.append(DefinitionAuthorityToolset(docs, authority='user'))

    agent = Agent(
        FunctionModel(_reply),
        name='mid_run',
        deps_type=object,
        capabilities=capabilities,
        toolsets=toolsets,
    )

    @agent.instructions(name='appended', on_change='append')
    def appended() -> str:
        return 'Append-mode text.'

    @agent.instructions
    def rewritten(ctx: RunContext[object]) -> str:
        return f'Step {ctx.run_step}.'

    @agent.tool_plain
    def step() -> str:
        return 'stepped'

    await agent.run('Hi')

    assert log == [0, 1, 'asked', 1 if answer else 0]


@pytest.mark.parametrize('answer', [True, False])
async def test_a_resumed_tool_call_reads_the_answer(answer: bool):
    """`CompactOnRequest` reads the estimate in a tool hook, which a resumed call reaches before any request."""
    log: list[object] = []
    history = _history(_statement())
    history.append(ModelRequest(parts=[UserPromptPart('Compact')]))
    history.append(ModelResponse(parts=[ToolCallPart('compact_context', {}, tool_call_id='compact')]))
    agent = Agent(
        FunctionModel(_reply),
        name='resumed',
        capabilities=[
            _Engine(answer, log),
            CompactOnRequest(min_tokens=1, tokenizer=_count_rule),
            _Declines(),
        ],
    )

    result = await agent.run(message_history=history)

    [returned] = [p for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)]
    assert ('Not compacted' in str(returned.content)) is not answer
    assert log == ['asked']


async def test_a_compaction_asks_before_its_handlers_read_the_estimate():
    """A handler that keeps the request holding the statement, ahead of its summary, adds the boundary itself."""
    log: list[object] = []

    class Compact(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            ctx.request_compaction()
            return request_context

        async def compact_history(self, ctx: RunContext[Any], request: CompactionRequest) -> CompactionResult | None:
            part = CompactionPart(content='Summary.')
            messages = [request.messages[0], ModelRequest(parts=[part]), request.messages[-1]]
            log.append(estimate_token_count(messages, _count_rule))
            return CompactionResult(messages=messages, part=part, handler='keep-first')

    agent = Agent(FunctionModel(_reply), name='compact', capabilities=[_Engine(False, log), Compact()])

    await agent.run('Hi', message_history=_history(_statement(), boundary=False))

    assert log[:2] == ['asked', 0]


async def test_a_nested_run_takes_its_own_answer():
    log: list[object] = []
    inner_log: list[object] = []
    inner = Agent(FunctionModel(_reply), capabilities=[_Reader(inner_log)])
    outer = Agent(FunctionModel(_reply), name='outer', capabilities=[_Engine(False, log), _Reader(log)])

    @outer.tool_plain
    async def step() -> str:
        await inner.run('Hi', message_history=_history(_statement()))
        return 'stepped'

    await outer.run('Hi', message_history=_history(_statement()))

    assert log == ['asked', 0, 0, 0]
    assert inner_log == [1, 1]


@dataclass
class _EarlyReader(AbstractCapability[Any]):
    """Reads the estimate ahead of the step's instruction recording."""

    log: list[object]

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.log.append(('before_model_request', estimate_token_count(request_context.messages, _count_rule)))
        return request_context


async def test_a_window_opening_in_this_step_is_not_there_for_before_model_request():
    """A step records its instructions after `before_model_request`, so the hook reads equal counts, unasked."""
    log: list[object] = []
    agent = Agent(
        FunctionModel(_reply),
        name='opening',
        capabilities=[_Engine(False, log), _EarlyReader(log), _Reader(log)],
    )

    @agent.instructions(name='appended', on_change='append')
    def appended() -> str:
        return 'Append-mode text.'

    @agent.instructions
    def rewritten() -> str:
        return 'Rewritten.'

    await agent.run('Hi', message_history=_history(_statement(), boundary=False))

    assert log == [('before_model_request', 1), 'asked', 0]


async def test_a_resumed_request_is_asked_about_before_before_model_request():
    log: list[object] = []
    history = _history(_statement())
    history.append(ModelRequest(parts=[UserPromptPart('Go on')]))
    history.append(ModelResponse(parts=[TextPart('partial')], state='suspended'))
    agent = Agent(FunctionModel(_reply), name='suspended', capabilities=[_Engine(False, log), _EarlyReader(log)])

    await agent.run(message_history=history)

    assert log == ['asked', ('before_model_request', 0)]


@dataclass
class _Watcher(AbstractCapability[Any]):
    """Logs whether each attempt is sent a window, and reads the estimate before the second step and its tool."""

    log: list[object]

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if ctx.run_step > 1:
            self.log.append(('before_model_request', estimate_token_count(request_context.messages, _count_rule)))
        return request_context

    async def prepare_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        window = any(isinstance(p, InstructionBaselinePart) for m in request_context.messages for p in m.parts)
        self.log.append((request_context.model.model_name, window))
        return request_context

    async def before_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        self.log.append(('before_tool_execute', estimate_token_count(ctx.messages, _count_rule)))
        return args


def _unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 5:
        raise ModelHTTPError(503, 'primary')
    return _reply(messages, info)


async def test_a_window_only_a_fallback_model_opens_is_asked_about_before_it_is_read():
    """A fallback's instructions are recorded before its attempt, whose own ask covers the rest of the run.

    The step's model states no append-mode instructions, so only the fallback's attempt opens a window.
    """
    log: list[object] = []
    fallback = FunctionModel(_reply, model_name='fallback')
    agent = Agent(
        FunctionModel(_unavailable, model_name='primary'),
        name='fallback_window',
        capabilities=[_Engine(False, log, fallback=fallback), ModelFallback(fallback), _Watcher(log)],
    )

    @agent.instructions
    def appended(ctx: RunContext[object]) -> InstructionPart | None:
        if ctx.model.model_name != 'fallback':
            return None
        return InstructionPart(content='Append-mode text.', name='appended', on_change='append', dynamic=True)

    @agent.tool_plain
    def step() -> str:
        return 'stepped'

    await agent.run('Hi', message_history=_history(_statement(), boundary=False))

    assert log == [
        ('primary', False),
        'asked',
        ('fallback', True),
        ('before_tool_execute', 0),
        ('before_model_request', 0),
        ('primary', True),
        ('before_tool_execute', 0),
        ('before_model_request', 0),
        ('primary', True),
    ]

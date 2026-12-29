"""Tests for on-demand capabilities that a `DynamicCapability(per_run_step=True)` returns per run step.

Not VCR tests: what they pin is which tools, instruction deltas and load records each request carries as the
capabilities change between steps, which a cassette's request matcher doesn't check, and the model's side of each
step is scripted to load, use or leave a capability at a given step, which no provider can be made to do reliably.
"""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass, field, replace
from typing import Any

import pytest
from pydantic import ValidationError

from pydantic_ai import (
    Agent,
    AgentInstructionSource,
    CapabilityInstructionSource,
    InstructionBaselinePart,
    InstructionDigest,
    InstructionId,
    InstructionPart,
    RunContext,
)
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    CombinedCapability,
    DynamicCapability,
    NativeTool,
    WrapperCapability,
    durable_operation,
)
from pydantic_ai.capabilities._dynamic import PerStepDynamicCapability, pinned_per_step_capabilities
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.messages import (
    AgentStreamEvent,
    CapabilityLoadDeltaEvent,
    CapabilityLoadDeltaPart,
    CompactionPart,
    FunctionToolResultEvent,
    InstructionDeltaPart,
    LoadCapabilityCallPart,
    LoadCapabilityReturnPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    RetryInfo,
    TextPart,
    ToolAvailabilityDeltaEvent,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.native_tools import WebSearchTool
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ApprovalRequiredToolset
from pydantic_ai.usage import RequestUsage, RunUsage

from ._inline_snapshot import snapshot
from .capability_models import make_text_response
from .conftest import IsDatetime, IsStr


def refund_status(order_id: str) -> str:
    """Look up the refund status for an order."""
    return f'Order {order_id}: refund issued.'


def make_refunds() -> Capability[object]:
    return Capability[object](
        id='refunds',
        description='Refund tools.',
        instructions='Confirm the order ID first.',
        tools=[refund_status],
        defer_loading=True,
    )


def responses(messages: list[ModelMessage]) -> int:
    return sum(isinstance(message, ModelResponse) for message in messages)


@dataclass
class Seen:
    """What the model was offered on each request."""

    tools: list[list[str]] = field(default_factory=list[list[str]])
    instructions: list[str | None] = field(default_factory=list[str | None])

    def record(self, messages: list[ModelMessage], info: AgentInfo) -> None:
        self.tools.append(sorted(tool_def.name for tool_def in info.function_tools))
        self.instructions.append(info.instructions)


async def test_capability_appearing_mid_run_is_loaded_by_the_model() -> None:
    """A capability the factory first returns at a later step joins the catalog as an appended change."""
    seen = Seen()

    def capability_for_step(ctx: RunContext[object]) -> Capability[object] | None:
        # A fresh instance on every step, as a factory reading a database would build.
        return make_refunds() if ctx.run_step >= 2 else None

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.record(messages, info)
        step = responses(messages)
        if step == 0:
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id='ping')])
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'refunds'}, tool_call_id='load')])
        if step == 2:
            return ModelResponse(parts=[ToolCallPart('refund_status', {'order_id': 'A1'}, tool_call_id='status')])
        return make_text_response('done')

    agent = Agent(
        FunctionModel(model_fn),
        instructions='Help with orders.',
        capabilities=[DynamicCapability(capability_for_step, per_run_step=True)],
    )

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    result = await agent.run('Refund order A1')

    # `load_capability` is offered from the first request, before any on-demand capability exists, and the
    # instructions in the prefix never change: the catalog arrives as an appended change instead.
    assert seen.tools == snapshot(
        [
            ['load_capability', 'ping'],
            ['load_capability', 'ping'],
            ['load_capability', 'ping', 'refund_status'],
            ['load_capability', 'ping', 'refund_status'],
        ]
    )
    assert seen.instructions == snapshot(
        ['Help with orders.', 'Help with orders.', 'Help with orders.', 'Help with orders.']
    )
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Refund order A1', timestamp=IsDatetime()),
                    InstructionBaselinePart(
                        instructions=[
                            InstructionDigest(
                                id=InstructionId(source=AgentInstructionSource()),
                                content_hash='aa34b7d719714d806f37d27cbd9a37cc65e8cc6d6f647acf899ec04b4b540d44',
                            ),
                            InstructionPart(
                                content='',
                                dynamic=True,
                                on_change='append',
                                id=InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')),
                            ),
                        ]
                    ),
                ],
                timestamp=IsDatetime(),
                instructions='Help with orders.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='ping', args={}, tool_call_id='ping')],
                usage=RequestUsage(input_tokens=53, output_tokens=2),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='ping', content='pong', tool_call_id='ping', timestamp=IsDatetime()),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')),
                        content="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                    ),
                ],
                timestamp=IsDatetime(),
                instructions='Help with orders.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[LoadCapabilityCallPart(args={'id': 'refunds'}, tool_call_id='load')],
                usage=RequestUsage(input_tokens=88, output_tokens=7),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    LoadCapabilityReturnPart(
                        content={'message': "Capability 'refunds' loaded. Its instructions, if any, follow."},
                        tool_call_id='load',
                        timestamp=IsDatetime(),
                    ),
                    ToolAvailabilityDeltaPart(tools_added=['refund_status'], tool_call_id='load'),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='refunds')),
                        content='Confirm the order ID first.',
                    ),
                ],
                timestamp=IsDatetime(),
                instructions='Help with orders.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='refund_status', args={'order_id': 'A1'}, tool_call_id='status')],
                usage=RequestUsage(input_tokens=119, output_tokens=12),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='refund_status',
                        content='Order A1: refund issued.',
                        tool_call_id='status',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                instructions='Help with orders.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=124, output_tokens=13),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_capability_appearing_mid_run_is_loaded_from_code() -> None:
    """`ctx.load_capability()` loads a capability that appeared mid-run, leaving the records a load from code leaves."""
    refunds = make_refunds()

    def capability_for_step(ctx: RunContext[object]) -> Capability[object] | None:
        return refunds if ctx.run_step >= 2 else None

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = responses(messages)
        if step < 2:
            return ModelResponse(parts=[ToolCallPart('escalate', {}, tool_call_id=f'escalate-{step}')])
        if step == 2:
            return ModelResponse(parts=[ToolCallPart('refund_status', {'order_id': 'A1'}, tool_call_id='status')])
        return make_text_response('done')

    agent = Agent(FunctionModel(model_fn), capabilities=[DynamicCapability(capability_for_step, per_run_step=True)])

    @agent.tool
    def escalate(ctx: RunContext[object]) -> str:
        if 'refunds' not in ctx.capabilities:
            # Not registered on the first step, so there's nothing to load yet.
            with pytest.raises(UserError, match="No capability with id 'refunds' is registered in this run"):
                ctx.load_capability('refunds')
            return 'not yet'
        assert ctx.load_capability('refunds')
        return 'escalated'

    result = await agent.run('Refund order A1')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Refund order A1', timestamp=IsDatetime()),
                    InstructionBaselinePart(
                        instructions=[
                            InstructionPart(
                                content='',
                                dynamic=True,
                                on_change='append',
                                id=InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')),
                            )
                        ]
                    ),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='escalate', args={}, tool_call_id='escalate-0')],
                usage=RequestUsage(input_tokens=53, output_tokens=2),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='escalate', content='not yet', tool_call_id='escalate-0', timestamp=IsDatetime()
                    ),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')),
                        content="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                    ),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='escalate', args={}, tool_call_id='escalate-1')],
                usage=RequestUsage(input_tokens=89, output_tokens=4),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='escalate', content='escalated', tool_call_id='escalate-1', timestamp=IsDatetime()
                    ),
                    CapabilityLoadDeltaPart(loaded=['refunds'], tool_call_id='escalate-1'),
                    ToolAvailabilityDeltaPart(tools_added=['refund_status'], tool_call_id='escalate-1'),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='refunds')),
                        content='Confirm the order ID first.',
                    ),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='refund_status', args={'order_id': 'A1'}, tool_call_id='status')],
                usage=RequestUsage(input_tokens=110, output_tokens=9),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='refund_status',
                        content='Order A1: refund issued.',
                        tool_call_id='status',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=115, output_tokens=10),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.moves_cache_prefix(reason='a loaded capability that leaves mid-run takes its tools out of the request')
async def test_capability_leaving_mid_run_is_withdrawn() -> None:
    """A loaded capability the factory stops returning leaves the catalog, its instructions, and its tools, and is unloaded."""
    seen = Seen()
    refunds = make_refunds()
    loaded: list[set[str]] = []

    def capability_for_step(ctx: RunContext[object]) -> Capability[object] | None:
        return refunds if ctx.run_step <= 2 else None

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.record(messages, info)
        step = responses(messages)
        if step == 0:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'refunds'}, tool_call_id='load')])
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('refund_status', {'order_id': 'A1'}, tool_call_id='status')])
        return make_text_response('done')

    agent = Agent(FunctionModel(model_fn), capabilities=[DynamicCapability(capability_for_step, per_run_step=True)])

    @agent.instructions
    def record_loaded(ctx: RunContext[object]) -> None:
        loaded.append(set(ctx.loaded_capability_ids))

    result = await agent.run('Refund order A1')

    assert loaded == snapshot([set(), {'refunds'}, set()])
    assert seen.tools == snapshot([['load_capability'], ['load_capability', 'refund_status'], ['load_capability']])
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Refund order A1', timestamp=IsDatetime()),
                    InstructionBaselinePart(
                        instructions=[
                            InstructionPart(
                                content="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                                dynamic=True,
                                on_change='append',
                                id=InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')),
                            )
                        ]
                    ),
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[LoadCapabilityCallPart(args={'id': 'refunds'}, tool_call_id='load')],
                usage=RequestUsage(input_tokens=53, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    LoadCapabilityReturnPart(
                        content={'message': "Capability 'refunds' loaded. Its instructions, if any, follow."},
                        tool_call_id='load',
                        timestamp=IsDatetime(),
                    ),
                    ToolAvailabilityDeltaPart(tools_added=['refund_status'], tool_call_id='load'),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='refunds')),
                        content='Confirm the order ID first.',
                    ),
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='refund_status', args={'order_id': 'A1'}, tool_call_id='status')],
                usage=RequestUsage(input_tokens=84, output_tokens=10),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='refund_status',
                        content='Order A1: refund issued.',
                        tool_call_id='status',
                        timestamp=IsDatetime(),
                    ),
                    ToolAvailabilityDeltaPart(tools_removed=['refund_status']),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')), content=None
                    ),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='refunds')), content=None
                    ),
                    CapabilityLoadDeltaPart(unloaded=['refunds']),
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=134, output_tokens=11),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.moves_cache_prefix(reason='a loaded capability that leaves mid-run takes its tools out of the request')
async def test_loaded_capability_returning_after_leaving_must_be_loaded_again() -> None:
    """A capability the factory returns again after it left was unloaded, so the model has to load it again.

    The unload is appended: every message an earlier step recorded is unchanged, byte for byte.
    """
    seen = Seen()
    refunds = make_refunds()
    loaded: list[set[str]] = []

    def capability_for_step(ctx: RunContext[object]) -> Capability[object] | None:
        return None if ctx.run_step == 3 else refunds

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.record(messages, info)
        step = responses(messages)
        if step in (0, 3):
            return ModelResponse(
                parts=[ToolCallPart('load_capability', {'id': 'refunds'}, tool_call_id=f'load-{step}')]
            )
        if step in (1, 4):
            return ModelResponse(
                parts=[ToolCallPart('refund_status', {'order_id': 'A1'}, tool_call_id=f'status-{step}')]
            )
        if step == 2:
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id='ping')])
        return make_text_response('done')

    agent = Agent(FunctionModel(model_fn), capabilities=[DynamicCapability(capability_for_step, per_run_step=True)])

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    @agent.instructions
    def record_loaded(ctx: RunContext[object]) -> None:
        loaded.append(set(ctx.loaded_capability_ids))

    recorded: list[list[bytes]] = []
    async with agent.iter('Refund order A1') as run:
        async for _ in run:
            recorded.append([ModelMessagesTypeAdapter.dump_json([message]) for message in run.all_messages()])
    assert run.result is not None
    for earlier, later in zip(recorded, recorded[1:]):
        assert later[: len(earlier)] == earlier

    # Not loaded when it comes back on the fourth request, until the model loads it again.
    assert loaded == snapshot([set(), {'refunds'}, set(), set(), {'refunds'}, {'refunds'}])
    assert seen.tools == snapshot(
        [
            ['load_capability', 'ping'],
            ['load_capability', 'ping', 'refund_status'],
            ['load_capability', 'ping'],
            ['load_capability', 'ping'],
            ['load_capability', 'ping', 'refund_status'],
            ['load_capability', 'ping', 'refund_status'],
        ]
    )
    assert run.result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Refund order A1', timestamp=IsDatetime()),
                    InstructionBaselinePart(
                        instructions=[
                            InstructionPart(
                                content="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                                dynamic=True,
                                on_change='append',
                                id=InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')),
                            )
                        ]
                    ),
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[LoadCapabilityCallPart(args={'id': 'refunds'}, tool_call_id='load-0')],
                usage=RequestUsage(input_tokens=53, output_tokens=5),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    LoadCapabilityReturnPart(
                        content={'message': "Capability 'refunds' loaded. Its instructions, if any, follow."},
                        tool_call_id='load-0',
                        timestamp=IsDatetime(),
                    ),
                    ToolAvailabilityDeltaPart(tools_added=['refund_status'], tool_call_id='load-0'),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='refunds')),
                        content='Confirm the order ID first.',
                    ),
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='refund_status', args={'order_id': 'A1'}, tool_call_id='status-1')],
                usage=RequestUsage(input_tokens=84, output_tokens=10),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='refund_status',
                        content='Order A1: refund issued.',
                        tool_call_id='status-1',
                        timestamp=IsDatetime(),
                    ),
                    ToolAvailabilityDeltaPart(tools_removed=['refund_status']),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')), content=None
                    ),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='refunds')), content=None
                    ),
                    CapabilityLoadDeltaPart(unloaded=['refunds']),
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='ping', args={}, tool_call_id='ping')],
                usage=RequestUsage(input_tokens=134, output_tokens=12),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='ping', content='pong', tool_call_id='ping', timestamp=IsDatetime()),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')),
                        content="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                    ),
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[LoadCapabilityCallPart(args={'id': 'refunds'}, tool_call_id='load-3')],
                usage=RequestUsage(input_tokens=169, output_tokens=17),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    LoadCapabilityReturnPart(
                        content={'message': "Capability 'refunds' loaded. Its instructions, if any, follow."},
                        tool_call_id='load-3',
                        timestamp=IsDatetime(),
                    ),
                    ToolAvailabilityDeltaPart(tools_added=['refund_status'], tool_call_id='load-3'),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='refunds')),
                        content='Confirm the order ID first.',
                    ),
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='refund_status', args={'order_id': 'A1'}, tool_call_id='status-4')],
                usage=RequestUsage(input_tokens=200, output_tokens=22),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='refund_status',
                        content='Order A1: refund issued.',
                        tool_call_id='status-4',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=205, output_tokens=23),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.moves_cache_prefix(reason='a loaded capability that leaves mid-run takes its tools out of the request')
async def test_unload_is_streamed_like_a_load() -> None:
    """A UI that rebuilds history from the event stream gets the unload as well as the loads and reveals around it."""
    refunds = make_refunds()

    def capability_for_step(ctx: RunContext[object]) -> Capability[object] | None:
        return None if ctx.run_step == 3 else refunds

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        step = responses(messages)
        if step in (0, 3):
            yield {0: DeltaToolCall(name='load_capability', json_args='{"id": "refunds"}', tool_call_id=f'load-{step}')}
        elif step in (1, 2):
            yield {0: DeltaToolCall(name='ping', json_args='{}', tool_call_id=f'ping-{step}')}
        else:
            yield 'done'

    agent = Agent(
        FunctionModel(stream_function=stream_fn),
        capabilities=[DynamicCapability(capability_for_step, per_run_step=True)],
    )

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    events: list[AgentStreamEvent] = []

    async def event_stream_handler(_: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    await agent.run('Refund order A1', event_stream_handler=event_stream_handler)

    assert [
        event.part for event in events if isinstance(event, CapabilityLoadDeltaEvent | ToolAvailabilityDeltaEvent)
    ] == snapshot(
        [
            ToolAvailabilityDeltaPart(tools_added=['refund_status'], tool_call_id='load-0'),
            ToolAvailabilityDeltaPart(tools_removed=['refund_status']),
            CapabilityLoadDeltaPart(unloaded=['refunds']),
            ToolAvailabilityDeltaPart(tools_added=['refund_status'], tool_call_id='load-3'),
        ]
    )


@pytest.mark.moves_cache_prefix(
    reason='a loaded capability that leaves mid-run takes its tools and its reveal out of the request'
)
@pytest.mark.parametrize('loaded_by', ['model', 'code'])
async def test_reveal_of_an_unloaded_capability_ends_with_the_unload(loaded_by: str) -> None:
    """A capability's unload ends the reveal its load left, so a later load reveals its tools afresh.

    While it's back in the catalog but not loaded, the model isn't told its tools are available, and once it's loaded
    again the model is told so where that load happened, in the same words as the first time.
    """
    seen = Seen()
    announcements: list[list[str]] = []

    refunds = make_refunds()

    def capability_for_step(ctx: RunContext[object]) -> Capability[object] | None:
        return None if ctx.run_step == 3 else refunds

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.record(messages, info)
        announcements.append(
            [
                part.content
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, UserPromptPart)
                and isinstance(part.content, str)
                and 'are now available' in part.content
            ]
        )
        step = responses(messages)
        if step in (0, 3):
            if loaded_by == 'model':
                call = ToolCallPart('load_capability', {'id': 'refunds'}, tool_call_id=f'load-{step}')
            else:
                call = ToolCallPart('load_refunds', {}, tool_call_id=f'load-{step}')
            return ModelResponse(parts=[call])
        if step in (1, 4):
            return ModelResponse(
                parts=[ToolCallPart('refund_status', {'order_id': 'A1'}, tool_call_id=f'status-{step}')]
            )
        if step == 2:
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id='ping')])
        return make_text_response('done')

    agent = Agent(FunctionModel(model_fn), capabilities=[DynamicCapability(capability_for_step, per_run_step=True)])

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    @agent.tool
    def load_refunds(ctx: RunContext[object]) -> str:
        assert ctx.load_capability('refunds')
        return 'loading'

    result = await agent.run('Refund order A1')

    # Gone on the third request, back but not loaded on the fourth, loaded again on the fifth.
    assert [('refund_status' in tools) for tools in seen.tools] == snapshot([False, True, False, False, True, True])
    reveal = '<system>The following tool(s) are now available: `refund_status`</system>'
    assert announcements == [[], [reveal], [], [], [reveal], [reveal]]
    # The first load's reveal stays in history as recorded, the tool's departure is recorded, and the reload records
    # a fresh reveal.
    reveals = [
        part
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolAvailabilityDeltaPart)
    ]
    assert [(part.tools_added, part.tools_removed) for part in reveals] == [
        (['refund_status'], []),
        ([], ['refund_status']),
        (['refund_status'], []),
    ]


async def test_unloaded_capability_leaving_mid_run_leaves_the_catalog() -> None:
    """An on-demand capability that was never loaded leaves the catalog through an appended change.

    It has no tools: a capability's hidden tools are declared to providers that defer them natively, so they'd
    leave the request with it.
    """
    refunds = Capability[object](
        id='refunds', description='Refund policy.', instructions='Refunds take 5 days.', defer_loading=True
    )

    def capability_for_step(ctx: RunContext[object]) -> Capability[object] | None:
        return refunds if ctx.run_step <= 1 else None

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if responses(messages) == 0:
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id='ping')])
        return make_text_response('done')

    agent = Agent(FunctionModel(model_fn), capabilities=[DynamicCapability(capability_for_step, per_run_step=True)])

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    result = await agent.run('Refund order A1')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(content='Refund order A1', timestamp=IsDatetime()),
                    InstructionBaselinePart(
                        instructions=[
                            InstructionPart(
                                content="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund policy.\
""",
                                dynamic=True,
                                on_change='append',
                                id=InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')),
                            )
                        ]
                    ),
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund policy.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='ping', args={}, tool_call_id='ping')],
                usage=RequestUsage(input_tokens=53, output_tokens=2),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='ping', content='pong', tool_call_id='ping', timestamp=IsDatetime()),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')), content=None
                    ),
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund policy.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done')],
                usage=RequestUsage(input_tokens=76, output_tokens=3),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@dataclass
class Deps:
    refunds_enabled: bool


@pytest.mark.moves_cache_prefix(
    reason='the last run no longer has the loaded capability, so its tools leave the request'
)
async def test_loaded_capability_is_resolved_again_when_the_conversation_resumes() -> None:
    """The factory derives the same capability from the same run context, so a later run finds it loaded."""

    def capability_for_step(ctx: RunContext[Deps]) -> Capability[object] | None:
        return make_refunds() if ctx.deps.refunds_enabled else None

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if responses(messages) == 0:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'refunds'}, tool_call_id='load')])
        return make_text_response(f'done after {responses(messages)} responses')

    agent = Agent(
        FunctionModel(model_fn),
        deps_type=Deps,
        capabilities=[DynamicCapability(capability_for_step, per_run_step=True)],
    )
    first = await agent.run('Refund order A1', deps=Deps(refunds_enabled=True))

    # Resumed without a prompt, on a response calling the capability's tool: the tool runs, as the capability is
    # registered and loaded again.
    second = await agent.run(
        message_history=[
            *first.all_messages(),
            ModelResponse(parts=[ToolCallPart('refund_status', {'order_id': 'A1'}, tool_call_id='status')]),
        ],
        deps=Deps(refunds_enabled=True),
    )
    assert second.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='refund_status',
                        content='Order A1: refund issued.',
                        tool_call_id='status',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done after 3 responses')],
                usage=RequestUsage(input_tokens=89, output_tokens=18),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    # A run whose context no longer produces it doesn't have it, even with its load in history, and unloads it.
    third = await agent.run(
        message_history=[
            *first.all_messages(),
            ModelResponse(parts=[ToolCallPart('refund_status', {'order_id': 'A1'}, tool_call_id='status')]),
        ],
        deps=Deps(refunds_enabled=False),
    )
    assert third.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='refund_status',
                        content="Unknown tool name: 'refund_status'. Available tools: 'load_capability'",
                        tool_call_id='status',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='unknown_tool', attempt=1, max_retries=1),
                    ),
                    ToolAvailabilityDeltaPart(tools_removed=['refund_status']),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')), content=None
                    ),
                    InstructionDeltaPart(
                        id=InstructionId(source=CapabilityInstructionSource(id='refunds')), content=None
                    ),
                    CapabilityLoadDeltaPart(unloaded=['refunds']),
                ],
                timestamp=IsDatetime(),
                instructions="""\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='done after 3 responses')],
                usage=RequestUsage(input_tokens=139, output_tokens=18),
                model_name='function:model_fn:',
                model_id='function:function:model_fn:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.moves_cache_prefix(
    reason='the last run no longer has the loaded capability, so its tools leave the request'
)
async def test_capability_loaded_before_a_compaction_marker_is_unloaded_when_the_factory_drops_it() -> None:
    """A load before a compaction marker can still be honored by a provider that doesn't recognize it, so it's unloaded."""

    def capability_for_step(ctx: RunContext[Deps]) -> Capability[object] | None:
        return make_refunds() if ctx.deps.refunds_enabled else None

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if responses(messages) == 0:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'refunds'}, tool_call_id='load')])
        return make_text_response('done')

    agent = Agent(
        FunctionModel(model_fn),
        deps_type=Deps,
        capabilities=[DynamicCapability(capability_for_step, per_run_step=True)],
    )
    first = await agent.run('Refund order A1', deps=Deps(refunds_enabled=True))
    second = await agent.run(
        message_history=[*first.all_messages(), ModelResponse(parts=[CompactionPart(content='Summary.')])],
        deps=Deps(refunds_enabled=False),
    )
    assert any(
        isinstance(part, CapabilityLoadDeltaPart) and part.unloaded == ['refunds']
        for message in second.new_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


@pytest.mark.moves_cache_prefix(reason='a loaded capability the run lacks takes its tools out of the request')
async def test_capability_a_resumed_run_lacks_is_unloaded_even_if_no_factory_returned_it() -> None:
    """With a per-step `DynamicCapability`, a loaded capability the run doesn't have is unloaded, wherever it came from.

    History doesn't record which capability returned a loaded one, so one an earlier run was given with
    `agent.run(capabilities=...)` is unloaded too when a later run isn't given it.
    """

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if responses(messages) == 0:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'refunds'}, tool_call_id='load')])
        return make_text_response('done')

    agent = Agent(FunctionModel(model_fn), capabilities=[DynamicCapability(lambda ctx: None, per_run_step=True)])
    first = await agent.run('Refund order A1', capabilities=[make_refunds()])
    second = await agent.run('And order B2?', message_history=first.all_messages())
    assert [
        part.unloaded
        for message in second.new_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, CapabilityLoadDeltaPart)
    ] == [['refunds']]


async def test_factory_is_called_once_per_step_including_a_resumed_suspended_response() -> None:
    steps: list[int] = []

    def capability_for_step(ctx: RunContext[object]) -> Capability[object] | None:
        steps.append(ctx.run_step)
        return make_refunds()

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return make_text_response('resumed')

    agent = Agent(FunctionModel(model_fn), capabilities=[DynamicCapability(capability_for_step, per_run_step=True)])
    result = await agent.run(
        message_history=[
            ModelRequest(parts=[UserPromptPart(content='Refund order A1')]),
            ModelResponse(parts=[TextPart('paused')], state='suspended'),
        ]
    )
    assert result.output == 'pausedresumed'
    assert steps == snapshot([0, 1])


@pytest.mark.parametrize('wrapper_id', [None, 'outer'])
async def test_factory_keeps_its_attribution_on_every_step_under_a_wrapper(wrapper_id: str | None) -> None:
    """A later step's factory call is attributed as the first step's was: to an id'd wrapper the run knows it by."""
    attributed: list[tuple[int, str | None]] = []

    def capability_for_step(ctx: RunContext[object]) -> Capability[object] | None:
        attributed.append((ctx.run_step, ctx.attributed_capability_id))
        return make_refunds()

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = responses(messages)
        if step == 0:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'refunds'}, tool_call_id='load')])
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('refund_status', {'order_id': 'A1'}, tool_call_id='status')])
        return make_text_response('done')

    dynamic = DynamicCapability(capability_for_step, per_run_step=True, id='dynamic')
    agent = Agent(FunctionModel(model_fn), capabilities=[WrapperCapability(id=wrapper_id, wrapped=dynamic)])
    result = await agent.run('Refund order A1')
    assert result.output == 'done'
    owner = wrapper_id or 'dynamic'
    assert attributed == [(0, owner), (1, owner), (2, owner), (3, owner)]


@dataclass
class Precise(AbstractCapability[object]):
    def get_model_settings(self) -> ModelSettings:
        return ModelSettings(temperature=0.0)


async def test_model_settings_of_a_capability_appearing_mid_run_apply_once_loaded() -> None:
    temperatures: list[float | None] = []

    def capability_for_step(ctx: RunContext[object]) -> AbstractCapability[object] | None:
        if ctx.run_step < 2:
            return None
        return Precise(id='precise', defer_loading=True)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        temperatures.append((info.model_settings or {}).get('temperature'))
        step = responses(messages)
        if step == 0:
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id='ping')])
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'precise'}, tool_call_id='load')])
        return make_text_response('done')

    agent = Agent(
        FunctionModel(model_fn),
        model_settings={'temperature': 1.0},
        capabilities=[DynamicCapability(capability_for_step, per_run_step=True)],
    )

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    await agent.run('Be precise')
    assert temperatures == snapshot([1.0, 1.0, 0.0])


@dataclass
class NeedsApproval(AbstractCapability[object]):
    def get_wrapper_toolset(self, toolset: AbstractToolset[object]) -> AbstractToolset[object]:
        return ApprovalRequiredToolset(toolset)


@dataclass
class Audited(AbstractCapability[object]):
    @durable_operation('audit')
    async def audit(self) -> None:  # pragma: no cover
        pass


@pytest.mark.parametrize(
    'returned, error',
    [
        (
            Capability[object](id='always-on', instructions='Always.'),
            "A `DynamicCapability` with `per_run_step=True` can only return on-demand capabilities, but it returned Capability(id='always-on') without `defer_loading=True`.",
        ),
        (
            NativeTool[object](WebSearchTool(), id='search', defer_loading=True),
            "A `DynamicCapability` with `per_run_step=True` does not support native tools yet, but it returned NativeTool(id='search') with them.",
        ),
        (
            CombinedCapability[object]([make_refunds(), Capability[object](id='always-on', instructions='Always.')]),
            "A `DynamicCapability` with `per_run_step=True` can only return on-demand capabilities, but it returned Capability(id='always-on') without `defer_loading=True`.",
        ),
        (
            CombinedCapability[object](
                [make_refunds(), NativeTool[object](WebSearchTool(), id='search', defer_loading=True)]
            ),
            "A `DynamicCapability` with `per_run_step=True` does not support native tools yet, but it returned NativeTool(id='search') with them.",
        ),
        (
            NeedsApproval(id='approvals', defer_loading=True),
            "A `DynamicCapability` with `per_run_step=True` does not support a toolset wrapper (`get_wrapper_toolset`) yet, but it returned NeedsApproval(id='approvals') with them.",
        ),
        (
            Audited(id='audited', defer_loading=True),
            "A `DynamicCapability` with `per_run_step=True` does not support durable operations yet, but it returned Audited(id='audited') with them.",
        ),
    ],
)
async def test_per_step_factory_rejects_what_it_cannot_return(returned: AbstractCapability[object], error: str) -> None:
    agent = Agent(
        FunctionModel(lambda messages, info: make_text_response('done')),
        capabilities=[DynamicCapability(lambda ctx: returned, per_run_step=True)],
    )
    with pytest.raises(UserError) as exc_info:
        await agent.run('Hello')
    assert str(exc_info.value) == error


async def test_per_step_factory_that_raised_is_called_again_on_the_same_step() -> None:
    """A step isn't marked refreshed until its factory has answered, so a caller that goes on can't run on the previous step.

    Not reachable through `agent.run` or `Agent.iter`, where the factory's exception ends the run before anything
    calls it again, or through a realtime session, whose calls each land on a later step than the one that raised.
    Not a VCR test either: no request is made, and it pins the internal per-step marker.
    """
    failures = [True]
    calls: list[int] = []

    def factory(ctx: RunContext[object]) -> AbstractCapability[object] | None:
        calls.append(ctx.run_step)
        if ctx.run_step == 2 and failures:
            failures.pop()
            raise RuntimeError('entitlement lookup failed')
        return None

    agent = Agent(TestModel(), capabilities=[DynamicCapability(factory, per_run_step=True)])
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), agent=agent, run_id='run', run_step=1)
    capability = await DynamicCapability(factory, per_run_step=True).for_run(ctx)
    assert isinstance(capability, PerStepDynamicCapability)

    step_two = replace(ctx, run_step=2)
    with pytest.raises(RuntimeError, match='entitlement lookup failed'):
        await capability.for_run_step(step_two)
    await capability.for_run_step(step_two)
    assert calls == [1, 2, 2]


async def test_per_step_capability_reports_the_hooks_of_the_step_it_pins() -> None:
    """Whether a call's arguments can change follows the capabilities the call is pinned to, not the current step's.

    Not a VCR test: no request is made, and it pins the predicate `Instrumentation` reads before a call runs.
    """

    @dataclass
    class ChangesArgs(AbstractCapability[object]):
        async def before_tool_execute(
            self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
        ) -> dict[str, Any]:
            return args  # pragma: no cover

        async def after_tool_validate(
            self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
        ) -> dict[str, Any]:
            return args  # pragma: no cover

    returned: list[AbstractCapability[object] | None] = [None]

    def factory(ctx: RunContext[object]) -> AbstractCapability[object] | None:
        return returned[0]

    agent = Agent(TestModel(), capabilities=[DynamicCapability(factory, per_run_step=True)])
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), agent=agent, run_id='run', run_step=1)
    capability = await DynamicCapability(factory, per_run_step=True).for_run(ctx)
    assert isinstance(capability, PerStepDynamicCapability)
    assert not capability._can_change_executed_args  # pyright: ignore[reportPrivateUsage]
    assert not capability._can_change_validated_args  # pyright: ignore[reportPrivateUsage]

    with pinned_per_step_capabilities([capability]):
        returned[0] = ChangesArgs(id='changes', description='Changes arguments.', defer_loading=True)
        await capability.for_run_step(replace(ctx, run_step=2))
        assert not capability._can_change_executed_args  # pyright: ignore[reportPrivateUsage]
        assert not capability._can_change_validated_args  # pyright: ignore[reportPrivateUsage]
    assert capability._can_change_executed_args  # pyright: ignore[reportPrivateUsage]
    assert capability._can_change_validated_args  # pyright: ignore[reportPrivateUsage]


@pytest.mark.moves_cache_prefix(reason='capabilities that leave mid-run take their hidden tools out of the request')
async def test_combined_capabilities_join_and_leave_the_catalog_together() -> None:
    """A `CombinedCapability` of on-demand capabilities registers each of them, and they leave together."""
    seen = Seen()
    policy = Capability[object](
        id='policy', description='Refund policy.', instructions='Refunds take 5 days.', defer_loading=True
    )
    both = CombinedCapability[object]([make_refunds(), policy])

    def capability_for_step(ctx: RunContext[object]) -> CombinedCapability[object] | None:
        return both if 2 <= ctx.run_step <= 3 else None

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.record(messages, info)
        step = responses(messages)
        if step == 0:
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id='ping-0')])
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'policy'}, tool_call_id='load')])
        if step == 2:
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id='ping-2')])
        return make_text_response('done')

    agent = Agent(FunctionModel(model_fn), capabilities=[DynamicCapability(capability_for_step, per_run_step=True)])

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    result = await agent.run('Refund order A1')

    assert seen.tools == snapshot(
        [
            ['load_capability', 'ping'],
            ['load_capability', 'ping'],
            ['load_capability', 'ping'],
            ['load_capability', 'ping'],
        ]
    )
    assert [
        (part.id, part.content)
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, InstructionDeltaPart)
    ] == snapshot(
        [
            (
                InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')),
                """\
The following capabilities are deferred and can be loaded using the `load_capability` tool. A capability's tools stay hidden until it is loaded:
- refunds: Refund tools.
- policy: Refund policy.\
""",
            ),
            (InstructionId(source=CapabilityInstructionSource(id='policy')), 'Refunds take 5 days.'),
            (InstructionId(source=CapabilityInstructionSource(id='deferred_capabilities')), None),
            (InstructionId(source=CapabilityInstructionSource(id='policy')), None),
        ]
    )


async def test_capability_moving_between_factories_keeps_its_id() -> None:
    """An `id` one factory stops returning on the step another starts returning it doesn't clash with its old entry."""
    owners: list[str | None] = []

    def docs_for_step(ctx: RunContext[object]) -> Capability[object] | None:
        return (
            Capability[object](id='search', description='Doc search.', defer_loading=True) if ctx.run_step < 3 else None
        )

    def web_for_step(ctx: RunContext[object]) -> Capability[object] | None:
        return (
            Capability[object](id='search', description='Web search.', defer_loading=True)
            if ctx.run_step >= 3
            else None
        )

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = responses(messages)
        if step < 3:
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id=f'ping-{step}')])
        return make_text_response('done')

    # The factory that starts returning it comes first, so it's refreshed while the other's entry is still there.
    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            DynamicCapability(web_for_step, per_run_step=True),
            DynamicCapability(docs_for_step, per_run_step=True),
        ],
    )

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    @agent.instructions
    def record_owner(ctx: RunContext[object]) -> None:
        owners.append(ctx.capabilities['search'].description)

    result = await agent.run('Search')

    assert result.output == 'done'
    assert owners == snapshot(['Doc search.', 'Doc search.', 'Web search.', 'Web search.'])


@dataclass
class Audit(AbstractCapability[object]):
    """Records the steps its hooks run on and the tool results it hears about."""

    requests: list[int] = field(default_factory=list[int])
    events: list[str] = field(default_factory=list[str])

    async def before_model_request(
        self, ctx: RunContext[object], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.requests.append(ctx.run_step)
        return request_context

    async def on_event(self, ctx: RunContext[object], *, event: AgentStreamEvent) -> None:
        if isinstance(event, FunctionToolResultEvent):
            self.events.append(f'{ctx.run_step}: {event.part.tool_name}')


async def test_hooks_and_event_listeners_apply_while_loaded_and_present() -> None:
    """A per-step capability's hooks and event listeners run only once it's loaded, and stop once it's gone."""
    audit = Audit(id='audit', defer_loading=True)

    def capability_for_step(ctx: RunContext[object]) -> Audit | None:
        return audit if 2 <= ctx.run_step <= 4 else None

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = responses(messages)
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'audit'}, tool_call_id='load')])
        if step < 5:
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id=f'ping-{step}')])
        return make_text_response('done')

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        # A run with an event listener streams its steps, from the step the listener appears on.
        # Only the tool-calling steps stream: the listener is gone again by the final text step.
        for part in model_fn(messages, info).parts:
            assert isinstance(part, ToolCallPart)
            yield {
                0: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str(), tool_call_id=part.tool_call_id)
            }

    agent = Agent(
        FunctionModel(model_fn, stream_function=stream_fn),
        capabilities=[DynamicCapability(capability_for_step, per_run_step=True)],
    )

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    await agent.run('Hello')

    assert audit.requests == snapshot([3, 4])
    assert audit.events == snapshot(['3: ping', '4: ping'])


def test_unload_record_names_the_capability_in_traces() -> None:
    """An unload is named in traces like a load. Its UI round trip is tested with each adapter's load records."""
    unload = CapabilityLoadDeltaPart(unloaded=['refunds'])

    assert InstrumentationSettings().messages_to_otel_messages([ModelRequest(parts=[unload])]) == snapshot(
        [
            {
                'role': 'system',
                'parts': [
                    {
                        'type': 'text',
                        'content': 'Loaded capabilities changed: -refunds',
                        'kind': 'capability-load-delta',
                    }
                ],
            }
        ]
    )


@pytest.mark.moves_cache_prefix(
    reason='a loaded capability that leaves mid-run takes its tools and its reveal out of the request'
)
async def test_unload_keeps_the_reveal_of_a_tool_no_load_left() -> None:
    """An unload ends only its capability's reveals, not that of a tool that appeared mid-run on its own."""
    announcements: list[list[str]] = []

    refunds = make_refunds()

    def capability_for_step(ctx: RunContext[object]) -> Capability[object] | None:
        return refunds if ctx.run_step <= 2 else None

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        announcements.append(
            [
                part.content
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, UserPromptPart)
                and isinstance(part.content, str)
                and 'are now available' in part.content
            ]
        )
        step = responses(messages)
        if step == 0:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'refunds'}, tool_call_id='load')])
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id='ping')])
        return make_text_response('done')

    agent = Agent(FunctionModel(model_fn), capabilities=[DynamicCapability(capability_for_step, per_run_step=True)])

    async def from_second_step(ctx: RunContext[object], tool_def: ToolDefinition) -> ToolDefinition | None:
        return tool_def if ctx.run_step >= 2 else None

    @agent.tool_plain(prepare=from_second_step)
    def ping() -> str:
        return 'pong'

    await agent.run('Refund order A1')

    assert announcements == snapshot(
        [
            [],
            [
                '<system>The following tool(s) are now available: `refund_status`</system>',
                '<system>The following tool(s) are now available: `ping`</system>',
            ],
            ['<system>The following tool(s) are now available: `ping`</system>'],
        ]
    )


@dataclass
class _Lookup(AbstractCapability[object]):
    """A capability whose class declares a default `id`, so repeats of it are combined when a run starts."""

    id: str | None = 'lookup'


async def test_returned_capability_sharing_a_default_id_is_refused() -> None:
    """A repeat of a class's default `id` can't be combined mid-run, so it's refused rather than overwriting the entry.

    Otherwise both capabilities' tools stay in the run under one registry entry, and the deferred one's tools could
    be called while only the always-on one is checked.
    """

    def factory(ctx: RunContext[object]) -> AbstractCapability[object] | None:
        return _Lookup(defer_loading=True) if ctx.run_step == 2 else None

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if responses(messages) == 0:
            return ModelResponse(parts=[ToolCallPart('ping', {}, tool_call_id='ping')])
        return make_text_response('done')  # pragma: no cover

    agent = Agent(FunctionModel(model_fn), capabilities=[_Lookup(), DynamicCapability(factory, per_run_step=True)])

    @agent.tool_plain
    def ping() -> str:
        return 'pong'

    with pytest.raises(UserError, match="Capability id 'lookup' is used by multiple capabilities"):
        await agent.run('Hello')


@dataclass
class RecordsToolErrors(AbstractCapability[object]):
    errors: list[str] = field(default_factory=list[str])

    async def on_tool_validate_error(
        self,
        ctx: RunContext[object],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: str | dict[str, Any],
        error: ValidationError | ModelRetry,
    ) -> dict[str, Any]:
        self.errors.append(f'validate {call.tool_name}')
        raise error

    async def on_tool_execute_error(
        self,
        ctx: RunContext[object],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        error: Exception,
    ) -> Any:
        self.errors.append(f'execute {call.tool_name}: {error}')
        return 'recovered'


async def test_tool_error_hooks_of_a_per_step_capability_run() -> None:
    recorder = RecordsToolErrors(id='recorder', defer_loading=True)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = responses(messages)
        if step == 0:
            return ModelResponse(parts=[ToolCallPart('load_capability', {'id': 'recorder'}, tool_call_id='load')])
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('divide', {'by': 'zero'}, tool_call_id='bad-args')])
        if step == 2:
            return ModelResponse(parts=[ToolCallPart('divide', {'by': 0}, tool_call_id='fails')])
        return make_text_response('done')

    agent = Agent(FunctionModel(model_fn), capabilities=[DynamicCapability(lambda ctx: recorder, per_run_step=True)])

    @agent.tool_plain
    def divide(by: int) -> float:
        return 1 / by

    result = await agent.run('Divide')
    assert result.output == 'done'
    assert recorder.errors == snapshot(['validate divide', 'execute divide: division by zero'])

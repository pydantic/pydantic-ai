"""The token estimate `CompactionThreshold` decides with, pinned to exact values.

Under durable execution, `CompactionThreshold` decides in workflow code whether to compact, from the history's
recorded usage and this estimate, so a workflow recorded by one release and replayed by another must get the same
numbers. These values are that contract: a change that moves one of them changes what a replayed workflow decides.
Ship such a change behind a patch ID in `pydantic_ai/durable_exec/_base.py` that each engine with a patch primitive
checks (Temporal's `workflow.patched`, DBOS's `DBOS.patch_async`), so a history recorded before it replays with the
estimate it was recorded with, then update the values here. See the replay contract in
`docs/capabilities/compaction.md#compacting-past-a-size-threshold`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pytest

from pydantic_ai import (
    Agent,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    RunContext,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai._agent_graph import ask_lowered_estimate_patch
from pydantic_ai._context_size import mark_compacted_size, unmark_compacted_size
from pydantic_ai._run_context import LoweredEstimateAnswer, set_current_run_context
from pydantic_ai._token_estimate import (
    estimate_context_tokens,
    estimate_message_tokens,
    estimate_text_tokens,
    estimate_token_count,
)
from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai.messages import (
    Authority,
    CapabilityInstructionSource,
    CapabilitySource,
    InstructionBaselinePart,
    InstructionDeltaPart,
    InstructionId,
    OperatorSource,
    ToolAvailabilityDeltaPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage, RunUsage

from ._inline_snapshot import snapshot
from .function_model_prefix import INSTRUCTIONS_CHANGE_MID_RUN

TEXTS = {
    'prose': 'The quick brown fox jumps over the lazy dog, and then it naps in the warm afternoon sun.',
    'accented': 'Él está aquí, déjà vu à la française, über schön und sehr gemütlich, naïve café façade.',
    'cyrillic': 'Привет, как дела? Сегодня хорошая погода для прогулки по парку и чтения книг.',
    'cjk': '今日はとても良い天気ですね。散歩に行きましょう。東京の桜はもう咲いていますか。',
    'emoji': 'Launch 🚀 day 🎉 with friends 👩‍💻 and coffee ☕ and more 🚀🚀🚀 rockets.',
    'base64': 'payload: aGVsbG8gd29ybGQgdGhpcyBpcyBiYXNlNjQgZW5jb2RlZCBkYXRhIQ== end',
    'json': '{"a":1,"b":[2,3,4],"c":{"d":"e","f":[5,6]},"g":7,"h":[8,9,10],"i":{"j":11}}',
    'digits': 'Order 1234567890 shipped 2026-11-30 at 12:34:56 with 9876543210 units, ref 1122334455.',
    'short': 'See file 1a2b3c.',
}


def test_text_estimates_are_pinned():
    assert {name: estimate_text_tokens(text) for name, text in TEXTS.items()} == snapshot(
        {
            'prose': 22,
            'accented': 27,
            'cyrillic': 45,
            'cjk': 39,
            'emoji': 37,
            'base64': 48,
            'json': 63,
            'digits': 30,
            'short': 4,
        }
    )


def _history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(TEXTS['prose'])], instructions='Be brief.'),
        ModelResponse(
            parts=[ThinkingPart(TEXTS['accented']), ToolCallPart('lookup', {'query': TEXTS['cyrillic']}, 'call_1')],
            usage=RequestUsage(input_tokens=1200, output_tokens=80),
        ),
        ModelRequest(
            parts=[
                ToolReturnPart('lookup', TEXTS['json'], tool_call_id='call_1'),
                ToolAvailabilityDeltaPart(tools_added=['search']),
            ],
            instructions='Be brief.',
        ),
        ModelResponse(parts=[TextPart(TEXTS['cjk'])], usage=RequestUsage(input_tokens=1500, output_tokens=40)),
        ModelRequest(parts=[UserPromptPart(TEXTS['emoji']), UserPromptPart(TEXTS['base64'])], instructions='Be kind.'),
    ]


_PARAMETERS = ModelRequestParameters(
    function_tools=[
        ToolDefinition(
            name='search',
            description='Search the web.',
            parameters_json_schema={'type': 'object', 'properties': {'q': {'type': 'string'}}},
        )
    ]
)


def test_history_estimates_are_pinned():
    history = _history()
    assert {
        'count': estimate_token_count(history),
        'context': estimate_context_tokens(history),
        'context_with_revealed_schema': estimate_context_tokens(history[:3], model_request_parameters=_PARAMETERS),
        'unanchored': estimate_context_tokens([history[0], history[2], history[4]]),
        'per_message': estimate_message_tokens(history),
    } == snapshot(
        {
            'count': 288,
            'context': 1625,
            'context_with_revealed_schema': 1376,
            'unanchored': 172,
            'per_message': [22, 168, 132, 40, 85],
        }
    )


def test_compaction_anchoring_is_pinned():
    history = _history()
    compacted: list[ModelMessage] = [
        *history[:2],
        ModelRequest(
            parts=[CompactionPart(content=TEXTS['prose'])],
            metadata={'__pydantic_ai__': {'compaction_kept_responses': 1}},
        ),
        *history[3:],
    ]
    # Every response measured the history before the compaction: the one before its part, and the one it kept.
    assert {
        'compacted': estimate_context_tokens(compacted),
        'without_kept_mark': estimate_context_tokens(
            [*compacted[:2], ModelRequest(parts=[CompactionPart(content=TEXTS['prose'])]), *compacted[3:]]
        ),
    } == snapshot({'compacted': 247, 'without_kept_mark': 1625})


def test_a_reloaded_compaction_counts_what_its_run_never_sent():
    """The compacting run's responses measured the compacted history; a later run's measured what it reloaded.

    Synthetic, not VCR: it pins the replay-contract values for histories no provider recording produces.
    """
    holder = ModelRequest(parts=[CompactionPart(content=TEXTS['short'])], run_id='2')
    last = ModelRequest(parts=[UserPromptPart(TEXTS['json'])], run_id='2')
    compacted: list[ModelMessage] = [holder, last]
    mark_compacted_size(last, estimate_token_count(compacted))
    reloaded: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(TEXTS['prose'])], run_id='1'),
        ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=30), run_id='1'),
        *compacted,
        ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=40), run_id='2'),
        ModelRequest(parts=[UserPromptPart(TEXTS['digits'])], run_id='3'),
    ]
    measured_by_a_later_run = [
        *reloaded,
        ModelResponse(parts=[TextPart('ok')], usage=RequestUsage(input_tokens=100), run_id='3'),
        ModelRequest(parts=[UserPromptPart(TEXTS['short'])], run_id='4'),
    ]
    assert {
        'reloaded': estimate_context_tokens(reloaded),
        'measured_by_a_later_run': estimate_context_tokens(measured_by_a_later_run),
        'reloaded_counted_in_characters': estimate_context_tokens(reloaded, len),
    } == snapshot({'reloaded': 93, 'measured_by_a_later_run': 104, 'reloaded_counted_in_characters': 172})


def test_a_discarded_compaction_leaves_the_request_metadata_as_it_was():
    """Unmarking removes only the record, keeping the request's other metadata. Not VCR: no request is made."""
    plain = ModelRequest(parts=[UserPromptPart('hi')])
    mark_compacted_size(plain, 1)
    unmark_compacted_size(plain)
    tagged = ModelRequest(parts=[UserPromptPart('hi')], metadata={'mine': 1, '__pydantic_ai__': {'other': 2}})
    mark_compacted_size(tagged, 2)
    unmark_compacted_size(tagged)
    replaced = ModelRequest(parts=[UserPromptPart('hi')])
    mark_compacted_size(replaced, 1)
    replaced.metadata = {'__pydantic_ai__': {'other': 3}}  # As a hook could, before the attempt is discarded.
    unmark_compacted_size(replaced)
    assert (plain.metadata, tagged.metadata, replaced.metadata) == (
        None,
        {'mine': 1, '__pydantic_ai__': {'other': 2}},
        {'__pydantic_ai__': {'other': 3}},
    )


_RULE = 'LOWERED-RULE'


def _count_rule(text: str) -> int:
    return text.count(_RULE)


@dataclass
class _Notes(AbstractCapability[object]):
    def get_instructions(self) -> str:
        return _RULE


async def _history_and_sent(
    capability: AbstractCapability[object], turns: Sequence[str]
) -> tuple[list[ModelMessage], int]:
    """A run per turn, then how often the last request's messages state the rule."""
    state = {'mode': ''}
    sent: list[int] = []

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(str(messages).count(_RULE))
        return ModelResponse(parts=[TextPart('ok')])

    agent = Agent(FunctionModel(reply), deps_type=object, capabilities=[capability])

    @agent.instructions(name='appended', on_change='append')
    def appended() -> str:
        return 'Append-mode text.'

    @agent.instructions
    def rewritten() -> str:
        return f'Mode {state["mode"]}.'

    history: list[ModelMessage] = []
    for turn in turns:
        state['mode'] = turn
        history = (await agent.run('Hi', message_history=history)).all_messages()
    return history, sent[-1]


@pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN)
@pytest.mark.parametrize(
    'capability',
    [
        pytest.param(_Notes().with_authority('user'), id='no-id'),
        pytest.param(
            Capability[object](id='notes', description=_RULE, instructions='Body.', defer_loading=True).with_authority(
                'user'
            ),
            id='deferred-catalog-entry',
        ),
    ],
)
async def test_lowered_statement_from_an_earlier_window_is_counted(capability: AbstractCapability[object]):
    """Not VCR: it pins the estimate a replayed workflow decides with, which no provider response shows."""
    history, sent = await _history_and_sent(capability, ['a', 'b'])

    assert sent == 1
    assert estimate_token_count(history, _count_rule) == sent


async def test_lowered_statement_before_repeated_empty_baselines_is_counted():
    """Not VCR: it pins the estimate of a saved history, which no provider response shows."""
    history, _ = await _history_and_sent(_Notes().with_authority('user'), ['a'])
    # A saved history can hold an empty baseline on each request after its append-mode blocks were withdrawn.
    for _ in range(2):
        history += [
            ModelRequest(parts=[UserPromptPart('Again'), InstructionBaselinePart(instructions=[])]),
            ModelResponse(parts=[TextPart('ok')]),
        ]
    sent = str(TestModel().prepare_messages(history)).count(_RULE)

    assert sent == 1
    assert estimate_token_count(history, _count_rule) == sent


def _delta(name: str | None, capability_id: str, authority: Authority, content: str) -> InstructionDeltaPart:
    return InstructionDeltaPart(
        id=InstructionId(CapabilityInstructionSource(capability_id), name=name),
        content=content,
        source=OperatorSource()
        if authority == 'operator'
        else CapabilitySource(capability_id or f':{name}', authority=authority),
    )


_UNNAMED = _delta('notes', '', 'user', 'a lowered statement')
_NAMED = _delta(None, 'docs', 'user', 'a lowered block of a capability with an id')
_OPERATOR = _delta('mode', '', 'operator', 'an operator change')


def _turn(*parts: ModelRequestPart) -> list[ModelMessage]:
    return [ModelRequest(parts=[UserPromptPart('Hi'), *parts]), ModelResponse(parts=[TextPart('ok')])]


_NEW_WINDOW = InstructionBaselinePart(instructions=[])
_SUMMARY = CompactionPart(content='summary')

HISTORIES: dict[str, list[ModelMessage]] = {
    'lowered-before-a-window': [*_turn(_UNNAMED, _OPERATOR), *_turn(_NEW_WINDOW)],
    'lowered-after-a-window': [*_turn(_NEW_WINDOW, _UNNAMED), *_turn(_OPERATOR)],
    'named-before-a-window': [*_turn(_NAMED), *_turn(_NEW_WINDOW)],
    'lowered-before-a-compaction': [*_turn(_UNNAMED), *_turn(), *_turn(_SUMMARY)],
    'operator-before-a-window': [*_turn(_OPERATOR), *_turn(_NEW_WINDOW)],
}


def _estimate_without_lowered(messages: list[ModelMessage]) -> int:
    """The count a run recorded before the lowered-statement patch replays with."""
    ctx = RunContext(
        deps=None, model=TestModel(), usage=RunUsage(), _lowered_estimate=LoweredEstimateAnswer(counts_lowered=False)
    )
    with set_current_run_context(ctx):
        return estimate_token_count(messages, len)


@pytest.mark.parametrize('name', HISTORIES)
async def test_both_counts_are_equal_while_the_engine_is_not_asked(name: str):
    """Not VCR: it pins when the two counts agree, without making a request."""
    history = HISTORIES[name]
    for start in range(len(history)):
        for end in range(start, len(history) + 1):
            messages = history[start:end]
            ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
            await ask_lowered_estimate_patch(ctx, messages)
            if ctx._lowered_estimate.counts_lowered is None:  # pyright: ignore[reportPrivateUsage]
                assert _estimate_without_lowered(messages) == estimate_token_count(messages, len), (start, end)


async def test_a_lowered_statement_before_a_compaction_in_the_same_request_is_asked_about():
    """The statement's turn is still sent, so it's counted now and wasn't before.

    Not VCR: it pins the two counts of a hand-built history, without making a request.
    """
    messages: list[ModelMessage] = [ModelRequest(parts=[_UNNAMED, _SUMMARY])]
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())

    await ask_lowered_estimate_patch(ctx, messages)

    assert ctx._lowered_estimate.counts_lowered is True  # pyright: ignore[reportPrivateUsage]
    assert (_estimate_without_lowered(messages), estimate_token_count(messages, len)) == snapshot((7, 80))


def test_only_histories_with_a_lowered_statement_before_a_window_change_estimate():
    """Each history's count before and after the lowered-statement patch.

    Not VCR: it pins the two counts of hand-built histories, without making a request.
    """
    assert {
        name: (_estimate_without_lowered(history), estimate_token_count(history, len))
        for name, history in HISTORIES.items()
    } == snapshot(
        {
            'lowered-before-a-window': (8, 81),
            'lowered-after-a-window': (152, 152),
            'named-before-a-window': (102, 102),
            'lowered-before-a-compaction': (19, 19),
            'operator-before-a-window': (8, 8),
        }
    )

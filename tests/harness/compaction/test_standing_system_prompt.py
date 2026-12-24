"""A compaction that drops history keeps the system prompt the history opens with."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, Hooks
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.compaction import (
    ClearToolResults,
    RelevanceCompaction,
    ResetCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
    compact_now,
)
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLog
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY
from tests.harness.compaction._compact import CompactPastMessages

pytestmark = pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)

SYSTEM_PROMPT = 'Answer in Spanish.'
STEPS = 7


def _sees_system_prompt(messages: list[ModelMessage]) -> bool:
    return any(
        isinstance(part, SystemPromptPart) and part.content == SYSTEM_PROMPT
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


def _stepping_model(seen: list[bool]) -> FunctionModel:
    """Calls a `step` tool `STEPS` times, recording whether each request held the system prompt, then answers."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_sees_system_prompt(messages))
        steps = sum(
            isinstance(part, ToolCallPart) for m in messages if isinstance(m, ModelResponse) for part in m.parts
        )
        if len(seen) <= STEPS and steps < STEPS:
            return ModelResponse(parts=[ToolCallPart('step', {}, tool_call_id=f'call_{len(seen)}')])
        return ModelResponse(parts=[TextPart('done')])

    return FunctionModel(respond)


def _agent(
    model: FunctionModel, strategy: str, preserve_first_user_message: bool, *, lowered: bool = False
) -> Agent[None, str]:
    """An agent compacting with `strategy`, which `lowered` puts below operator authority."""
    if strategy == 'reset':
        work_log = WorkLog(InMemoryWorkLogStore())
        compaction: AbstractCapability[None] = ResetCompaction(work_log, keep_messages=2)
        capabilities: list[AbstractCapability[None]] = [work_log, CompactPastMessages(5)]
    else:
        compaction = SlidingWindowCompaction(keep_messages=2, preserve_first_user_message=preserve_first_user_message)
        capabilities = [CompactPastMessages(5)]
    capabilities.append(compaction.with_authority('none') if lowered else compaction)
    agent = Agent(model, deps_type=type(None), system_prompt=SYSTEM_PROMPT, capabilities=capabilities)

    @agent.tool_plain
    def step() -> str:
        return 'stepped'

    return agent


@pytest.mark.parametrize('strategy', ['reset', 'sliding_window'])
@pytest.mark.parametrize('prompt', ['do the task', None], ids=['with a prompt', 'without a prompt'])
async def test_every_request_keeps_the_system_prompt(strategy: str, prompt: str | None):
    """With or without a user prompt in the first request, no request after a compaction loses the system prompt."""
    seen: list[bool] = []
    agent = _agent(_stepping_model(seen), strategy, preserve_first_user_message=True)

    result = await agent.run(prompt)

    assert result.output == 'done'
    assert len(seen) > 4, 'the history should have been compacted at least once'
    assert all(seen), seen
    first = result.all_messages()[0]
    assert isinstance(first, ModelRequest)
    assert isinstance(first.parts[0], SystemPromptPart)


@pytest.mark.parametrize('strategy', ['reset', 'sliding_window'])
async def test_a_strategy_below_operator_authority_still_compacts(strategy: str):
    """A lowered strategy's compacted history is held to its ceiling, which lets it add its own `CompactionPart`."""
    seen: list[bool] = []
    agent = _agent(_stepping_model(seen), strategy, preserve_first_user_message=True, lowered=True)

    result = await agent.run('do the task')

    assert result.output == 'done'
    assert result.compactions
    assert all(seen), seen


@pytest.mark.parametrize('strategy', ['reset', 'sliding_window'])
async def test_a_later_first_user_message_carries_the_system_prompt(strategy: str):
    """A conversation whose first run had no prompt opens with a system-prompt-only request.

    Its first user prompt comes in a later request, and a compaction that drops both keeps the system prompt ahead of
    its part, with the kept first user message after them.
    """
    seen: list[bool] = []
    agent = _agent(_stepping_model(seen), strategy, preserve_first_user_message=True)
    first = await agent.run(None)
    seen.clear()

    result = await agent.run('now do the task', message_history=first.all_messages())

    assert all(seen), seen
    opening = result.all_messages()[0]
    assert isinstance(opening, ModelRequest)
    assert isinstance(opening.parts[0], SystemPromptPart)
    assert opening.parts[0].content == SYSTEM_PROMPT
    assert isinstance(opening.parts[1], CompactionPart)
    # The kept first user message follows the compaction's part.
    kept = result.all_messages()[1]
    assert isinstance(kept, ModelRequest)
    assert any(isinstance(part, UserPromptPart) and part.content == 'now do the task' for part in kept.parts)
    assert (
        sum(
            isinstance(part, SystemPromptPart)
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
        )
        == 1
    )


@pytest.mark.parametrize('prompt', ['do the task', None], ids=['with a prompt', 'without a prompt'])
async def test_a_window_that_drops_the_first_user_message_keeps_the_system_prompt(prompt: str | None):
    """Without `preserve_first_user_message`, the system prompt opens the history, ahead of the note and the window."""
    seen: list[bool] = []
    agent = _agent(_stepping_model(seen), 'sliding_window', preserve_first_user_message=False)

    result = await agent.run(prompt)

    assert result.output == 'done'
    assert all(seen), seen
    # The system prompt is in the request with the note, and nowhere in the kept window after it.
    opening, first_kept, *_ = result.all_messages()
    assert isinstance(opening, ModelRequest)
    assert len(opening.parts) == 2
    assert isinstance(opening.parts[0], SystemPromptPart)
    assert isinstance(opening.parts[1], CompactionPart)
    assert opening.parts[0].content == SYSTEM_PROMPT
    assert isinstance(first_kept, ModelResponse)
    system_prompts = [
        part
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, SystemPromptPart)
    ]
    assert system_prompts == [opening.parts[0]]


VARIANT = 'Answer in Spanish, in the style this provider prefers.'


async def _send_variant(ctx: RunContext[object], request_context: ModelRequestContext) -> ModelRequestContext:
    """Sends a variant of the standing system prompt in this request only, as a provider-specific prompt would."""
    first, *rest = request_context.messages
    assert isinstance(first, ModelRequest)
    parts = [
        replace(part, content=VARIANT) if isinstance(part, SystemPromptPart) and part.content == SYSTEM_PROMPT else part
        for part in first.parts
    ]
    request_context.messages = [replace(first, parts=parts), *rest]
    return request_context


def _summarizer() -> FunctionModel:
    return FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('The model took some steps.')]))


@pytest.mark.parametrize(
    'strategy',
    [
        pytest.param(lambda: SummarizingCompaction(_summarizer(), keep_messages=2), id='summarizing'),
        pytest.param(lambda: SlidingWindowCompaction(keep_messages=2), id='sliding_window'),
        pytest.param(lambda: ClearToolResults(keep_pairs=1), id='clear_tool_results'),
    ],
)
@pytest.mark.parametrize('prompt', ['do the task', None], ids=['with a prompt', 'without a prompt'])
async def test_a_variant_of_the_system_prompt_sent_in_one_request_isnt_committed(
    strategy: Callable[[], AbstractCapability[object]], prompt: str | None
):
    """A hook's request-only variant of the standing system prompt is sent, and the history keeps the original."""
    sent: list[list[str]] = []
    steps = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal steps
        sent.append(
            [
                str(part.content)
                for message in messages
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, SystemPromptPart)
            ]
        )
        if steps < STEPS:
            steps += 1
            return ModelResponse(parts=[ToolCallPart('step', {}, tool_call_id=f'call_{steps}')])
        return ModelResponse(parts=[TextPart('done')])

    capabilities: list[AbstractCapability[object]] = [
        Hooks(prepare_model_request=_send_variant),
        CompactPastMessages(5),
        strategy(),
    ]
    agent = Agent(FunctionModel(respond), system_prompt=SYSTEM_PROMPT, capabilities=capabilities)

    @agent.tool_plain
    def step() -> str:
        return 'stepped'

    result = await agent.run(prompt)

    assert result.compactions
    assert all(contents == [VARIANT] for contents in sent), sent
    assert [part.content for part in _system_prompts(result.all_messages()[0])] == [SYSTEM_PROMPT]
    # The next request is sent the variant again, made from the history's original.
    sent.clear()
    await agent.run('again', message_history=result.all_messages())
    assert sent and all(contents == [VARIANT] for contents in sent), sent


Strategy = Literal['sliding_window', 'summarizing', 'relevance']


async def _compact(
    history: list[ModelMessage],
    *,
    keep: int = 1,
    first: bool = False,
    strategy: Strategy = 'sliding_window',
    lowered: bool = False,
) -> list[ModelMessage]:
    compaction: AbstractCapability[None]
    if strategy == 'summarizing':
        compaction = SummarizingCompaction(model=TestModel(), keep_messages=keep)
    elif strategy == 'relevance':
        compaction = RelevanceCompaction(TestModel(), target_tokens=1, keep_tokens=1)
    else:
        compaction = SlidingWindowCompaction[None](keep_messages=keep, preserve_first_user_message=first)
    return await compact_now(compaction.with_authority('none') if lowered else compaction, history, model=TestModel())


def _system_prompts(message: ModelMessage) -> list[SystemPromptPart]:
    assert isinstance(message, ModelRequest)
    return [part for part in message.parts if isinstance(part, SystemPromptPart)]


async def _restored(
    opening: list[SystemPromptPart], later: list[ModelMessage] | None = None, *, strategy: Strategy = 'sliding_window'
) -> list[SystemPromptPart]:
    """The system prompt parts a compaction keeping only the last request puts back ahead of it."""
    history: list[ModelMessage] = [
        ModelRequest(parts=[*opening, UserPromptPart('first')]),
        ModelResponse(parts=[TextPart('ok')]),
        # Answered, so the later requests aren't merged into the last one, which the compaction keeps.
        *([*later, ModelResponse(parts=[TextPart('ok')])] if later else []),
        ModelRequest(parts=[UserPromptPart('latest')]),
    ]
    return _system_prompts((await _compact(history, strategy=strategy))[0])


async def test_a_prompt_for_one_request_isnt_restored():
    standing = SystemPromptPart(SYSTEM_PROMPT)
    assert await _restored([standing, SystemPromptPart('Only for this request.', scope='request')]) == [standing]


async def test_a_summary_an_earlier_release_stored_as_a_system_prompt_leaves_the_standing_prompt():
    """A legacy summary is migrated to today's summary part before compacting, so it isn't put back as a system prompt.

    A dynamic prompt with the same opening is the application's own and stays.
    """
    standing = SystemPromptPart(SYSTEM_PROMPT)
    legacy = SystemPromptPart('Summary of previous conversation:\n\nThe user asked about X.')
    assert await _restored([standing, legacy]) == [standing]
    dynamic = SystemPromptPart('Summary of previous conversation:\n\nKept up to date.', dynamic_ref='summary')
    assert await _restored([standing, dynamic]) == [standing, dynamic]
    appended = SystemPromptPart('Summary of previous conversation:\n\nAppended to.', context_id='system_prompt:summary')
    assert await _restored([standing, appended]) == [standing, appended]


@pytest.mark.parametrize('strategy', ['sliding_window', 'summarizing'])
async def test_an_appended_prompt_is_restored_as_its_latest_statement(strategy: Strategy):
    """A dynamic prompt appended to as it changes is put back as it now reads, an empty statement once withdrawn."""
    opening = SystemPromptPart('Use the staging database.', context_id='system_prompt:db')
    changed = SystemPromptPart('Use the production database.', context_id='system_prompt:db')
    withdrawn = SystemPromptPart('', context_id='system_prompt:db')
    one_off = SystemPromptPart('Use a scratch database.', context_id='system_prompt:db', scope='request')

    later: list[ModelMessage] = [ModelRequest(parts=[changed, UserPromptPart('go')])]
    assert await _restored([opening], later, strategy=strategy) == [changed]
    later = [ModelRequest(parts=[withdrawn, UserPromptPart('go')])]
    assert await _restored([opening], later, strategy=strategy) == [withdrawn]
    later = [ModelRequest(parts=[one_off, UserPromptPart('go')])]
    assert await _restored([opening], later, strategy=strategy) == [opening]


async def test_relevance_compaction_doesnt_restore_a_superseded_appended_prompt():
    """The step holding the latest statement is kept, being a user prompt's, so the opening is an empty statement.

    Not the superseded or withdrawn opening text, which the model would otherwise be sent again.
    """
    opening = SystemPromptPart('Use the staging database.', context_id='system_prompt:db')
    for latest in ('Use the production database.', ''):
        statement = SystemPromptPart(latest, context_id='system_prompt:db')
        later: list[ModelMessage] = [ModelRequest(parts=[statement, UserPromptPart('go')])]
        restored = await _restored([opening], later, strategy='relevance')
        assert [(part.content, part.context_id) for part in restored] == [('', 'system_prompt:db')]


async def test_an_appended_prompt_that_opened_empty_still_reaches_the_model_after_a_compaction():
    """The empty opening statement of an appended prompt keeps its function running after the window drops it."""
    mode: list[str] = []
    seen: list[bool] = []
    agent = _agent(_stepping_model(seen), 'sliding_window', preserve_first_user_message=False)

    @agent.system_prompt(on_change='append')
    def current_mode() -> str:
        return mode[-1] if mode else ''

    first = await agent.run('do the task')
    mode.append('Mode: careful.')
    model_saw: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        model_saw.extend(
            str(part.content)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, SystemPromptPart | UserPromptPart)
        )
        return ModelResponse(parts=[TextPart('ok')])

    with agent.override(model=FunctionModel(respond)):
        await agent.run('again', message_history=first.all_messages())

    assert any('Mode: careful.' in content for content in model_saw), model_saw


async def test_a_kept_opening_request_has_its_appended_prompt_swapped_for_the_latest_statement():
    """Each appended prompt reads as its latest statement once, and a second compaction keeps it.

    Core keeps as many standing system prompt parts as there were, so a second opening statement is an empty one.
    """
    standing = SystemPromptPart(SYSTEM_PROMPT)
    opening = SystemPromptPart('Use the staging database.', context_id='system_prompt:db')
    restated = SystemPromptPart('Use the test database.', context_id='system_prompt:db')
    changed = SystemPromptPart('Use the production database.', context_id='system_prompt:db')
    history: list[ModelMessage] = [
        ModelRequest(parts=[standing, opening, restated, UserPromptPart('first')]),
        ModelResponse(parts=[TextPart('ok')]),
        ModelRequest(parts=[changed, UserPromptPart('go')]),
        ModelResponse(parts=[TextPart('ok')]),
        ModelRequest(parts=[UserPromptPart('latest')]),
    ]

    compacted = await _compact(history, first=True)
    again = await _compact(
        [*compacted, ModelResponse(parts=[TextPart('ok')]), ModelRequest(parts=[UserPromptPart('next')])], first=True
    )

    assert [part.content for part in _system_prompts(compacted[0])] == [SYSTEM_PROMPT, changed.content, '']
    assert [part.content for part in _system_prompts(again[0])] == [SYSTEM_PROMPT, changed.content, '']


async def test_an_appended_prompt_whose_latest_statement_is_kept_keeps_an_empty_opening():
    """When only the latest statement survives, an empty opening marks the prompt, so a later compaction restores it."""
    standing = SystemPromptPart(SYSTEM_PROMPT)
    opening = SystemPromptPart('Use the staging database.', dynamic_ref='db', context_id='system_prompt:db')
    changed = SystemPromptPart('Use the production database.', dynamic_ref='db', context_id='system_prompt:db')
    history: list[ModelMessage] = [
        ModelRequest(parts=[standing, opening, UserPromptPart('first')]),
        ModelResponse(parts=[TextPart('ok')]),
        ModelRequest(parts=[changed, UserPromptPart('go')]),
        ModelResponse(parts=[TextPart('ok')]),
        ModelRequest(parts=[UserPromptPart('latest')]),
    ]

    compacted = await _compact(history, keep=3)
    again = await _compact(
        [*compacted, ModelResponse(parts=[TextPart('ok')]), ModelRequest(parts=[UserPromptPart('next')])]
    )

    assert [(part.content, part.dynamic_ref) for part in _system_prompts(compacted[0])] == [
        (SYSTEM_PROMPT, None),
        ('', 'db'),
    ]
    assert _system_prompts(again[0]) == [standing, changed]


async def test_a_lowered_strategy_puts_back_the_empty_statements_of_an_appended_prompt():
    """A strategy below operator authority keeps an appended prompt standing as one at operator authority does.

    The empty statements it puts back are new, but say nothing and carry over a statement it was given, so they aren't
    held as its own instructions, which would leave the standing system prompt short and fail the compaction.
    """
    standing = SystemPromptPart(SYSTEM_PROMPT)
    opening = SystemPromptPart('Use the staging database.', dynamic_ref='db', context_id='system_prompt:db')
    restated = SystemPromptPart('Use the test database.', dynamic_ref='db', context_id='system_prompt:db')
    changed = SystemPromptPart('Use the production database.', dynamic_ref='db', context_id='system_prompt:db')
    history: list[ModelMessage] = [
        ModelRequest(parts=[standing, opening, restated, UserPromptPart('first')]),
        ModelResponse(parts=[TextPart('ok')]),
        ModelRequest(parts=[changed, UserPromptPart('go')]),
        ModelResponse(parts=[TextPart('ok')]),
        ModelRequest(parts=[UserPromptPart('latest')]),
    ]

    # A second opening statement becomes an empty copy of the latest one, here and again in a later compaction.
    compacted = await _compact(history, first=True, lowered=True)
    again = await _compact(
        [*compacted, ModelResponse(parts=[TextPart('ok')]), ModelRequest(parts=[UserPromptPart('next')])],
        first=True,
        lowered=True,
    )
    # With one opening statement and the latest one kept, the opening is an empty copy of the latest.
    kept = await _compact(
        [ModelRequest(parts=[standing, opening, UserPromptPart('first')]), *history[1:]], keep=3, lowered=True
    )

    assert [part.content for part in _system_prompts(compacted[0])] == [SYSTEM_PROMPT, changed.content, '']
    assert [part.content for part in _system_prompts(again[0])] == [SYSTEM_PROMPT, changed.content, '']
    assert [(part.content, part.dynamic_ref) for part in _system_prompts(kept[0])] == [
        (SYSTEM_PROMPT, None),
        ('', 'db'),
    ]


async def test_a_kept_first_user_request_holding_the_latest_statement_keeps_it():
    """The latest statement in the kept first user request stays there, so the opening is an empty statement."""
    opening = SystemPromptPart('Use the staging database.', dynamic_ref='db', context_id='system_prompt:db')
    changed = SystemPromptPart('Use the production database.', dynamic_ref='db', context_id='system_prompt:db')
    history: list[ModelMessage] = [
        ModelRequest(parts=[opening]),
        ModelResponse(parts=[TextPart('ok')]),
        ModelRequest(parts=[changed, UserPromptPart('task')]),
        ModelResponse(parts=[TextPart('ok')]),
        ModelRequest(parts=[UserPromptPart('more')]),
        ModelResponse(parts=[TextPart('ok')]),
        ModelRequest(parts=[UserPromptPart('again')]),
    ]

    compacted = await _compact(history, first=True)

    assert [(part.content, part.dynamic_ref) for part in _system_prompts(compacted[0])] == [('', 'db')]
    assert _system_prompts(compacted[1]) == [changed]

"""A compaction that drops history keeps the system prompt the history opens with."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.compaction import ResetCompaction, SlidingWindowCompaction
from pydantic_ai_harness.compaction._shared import keep_standing_system_prompt
from pydantic_ai_harness.compaction._summary import SUMMARY_PREFIX
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLog
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY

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


def _agent(model: FunctionModel, strategy: str, preserve_first_user_message: bool) -> Agent[None, str]:
    if strategy == 'reset':
        work_log = WorkLog(InMemoryWorkLogStore())
        capabilities = [
            work_log,
            ResetCompaction(work_log, max_messages=5, keep_messages=2),
        ]
    else:
        capabilities = [
            SlidingWindowCompaction(
                max_messages=5, keep_messages=2, preserve_first_user_message=preserve_first_user_message
            )
        ]
    agent = Agent(model, system_prompt=SYSTEM_PROMPT, capabilities=capabilities)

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
async def test_a_later_first_user_message_carries_the_system_prompt(strategy: str):
    """A conversation whose first run had no prompt opens with a system-prompt-only request.

    Its first user prompt comes in a later request, and a compaction that drops both keeps the system prompt ahead of
    the kept first user message, in the same request.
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
    # The kept first user message is in that same request, right after the system prompt.
    assert any(isinstance(part, UserPromptPart) and part.content == 'now do the task' for part in opening.parts[1:])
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
    """Without `preserve_first_user_message`, the system prompt goes in a request of its own ahead of the window."""
    seen: list[bool] = []
    agent = _agent(_stepping_model(seen), 'sliding_window', preserve_first_user_message=False)

    result = await agent.run(prompt)

    assert result.output == 'done'
    assert all(seen), seen
    # The system prompt is in a request of its own, and nowhere in the kept window after it.
    opening, first_kept, *_ = result.all_messages()
    assert isinstance(opening, ModelRequest)
    assert len(opening.parts) == 1
    assert isinstance(opening.parts[0], SystemPromptPart)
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


def _restored(opening: list[SystemPromptPart], later: list[ModelMessage] | None = None) -> list[SystemPromptPart]:
    """The system prompt parts a compaction keeping only the last request puts back ahead of it."""
    last = ModelRequest(parts=[UserPromptPart('latest')])
    original: list[ModelMessage] = [
        ModelRequest(parts=[*opening, UserPromptPart('first')]),
        ModelResponse(parts=[TextPart('ok')]),
        *(later or []),
        last,
    ]
    compacted = keep_standing_system_prompt(original, [last], [last])
    return [part for part in compacted[0].parts if isinstance(part, SystemPromptPart)]


def test_a_prompt_for_one_request_isnt_restored():
    standing = SystemPromptPart(SYSTEM_PROMPT)
    assert _restored([standing, SystemPromptPart('Only for this request.', scope='request')]) == [standing]


def test_a_summary_an_earlier_release_stored_as_a_system_prompt_isnt_restored():
    standing = SystemPromptPart(SYSTEM_PROMPT)
    assert _restored([standing, SystemPromptPart(f'{SUMMARY_PREFIX}The user asked about X.')]) == [standing]


def test_an_appended_prompt_is_restored_as_its_latest_statement():
    """A dynamic prompt appended to as it changes is put back as it now reads, an empty statement once withdrawn."""
    opening = SystemPromptPart('Use the staging database.', context_id='system_prompt:db')
    changed = SystemPromptPart('Use the production database.', context_id='system_prompt:db')
    withdrawn = SystemPromptPart('', context_id='system_prompt:db')

    assert _restored([opening], [ModelRequest(parts=[changed, UserPromptPart('go')])]) == [changed]
    assert _restored([opening], [ModelRequest(parts=[withdrawn, UserPromptPart('go')])]) == [withdrawn]
    one_off = SystemPromptPart('Use a scratch database.', context_id='system_prompt:db', scope='request')
    assert _restored([opening], [ModelRequest(parts=[one_off, UserPromptPart('go')])]) == [opening]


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


def test_a_kept_opening_request_has_its_appended_prompt_swapped_for_the_latest_statement():
    """The kept first request holds one statement per appended prompt, its latest, and a second compaction keeps it."""
    opening = SystemPromptPart('Use the staging database.', context_id='system_prompt:db')
    restated = SystemPromptPart('Use the test database.', context_id='system_prompt:db')
    changed = SystemPromptPart('Use the production database.', context_id='system_prompt:db')
    first_request = ModelRequest(parts=[SystemPromptPart(SYSTEM_PROMPT), opening, restated, UserPromptPart('first')])
    last = ModelRequest(parts=[UserPromptPart('latest')])
    original: list[ModelMessage] = [
        first_request,
        ModelResponse(parts=[TextPart('ok')]),
        ModelRequest(parts=[changed, UserPromptPart('go')]),
        ModelResponse(parts=[TextPart('ok')]),
        last,
    ]

    compacted = keep_standing_system_prompt(original, [last], [first_request, last])
    again = keep_standing_system_prompt(compacted, [last], [compacted[0], last])

    for history in (compacted, again):
        head = history[0]
        assert isinstance(head, ModelRequest)
        assert head.parts == [first_request.parts[0], changed, first_request.parts[3]]

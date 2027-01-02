"""`SystemReminders` under a journaling engine: a recovery counts the requests and fires over the journaled responses."""

from __future__ import annotations

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.system_reminders import Reminder, ReminderPart, SystemReminders
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability
from tests.function_model_prefix import REQUEST_SCOPED_PROMPT_DROPPED


def _fired(messages: list[ModelMessage]) -> list[tuple[int, str]]:
    """Each reminder in the history, with how many responses preceded it."""
    return [
        (sum(isinstance(earlier, ModelResponse) for earlier in messages[:index]), str(part.content))
        for index, message in enumerate(messages)
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ReminderPart)
    ]


@pytest.mark.moves_cache_prefix(reason=REQUEST_SCOPED_PROMPT_DROPPED)
async def test_recovery_after_tool_units_fires_the_same_reminders() -> None:
    journal: dict[tuple[str, int], object] = {}
    requests: list[int] = []
    tool_runs: list[str] = []
    crash = True
    # One instance for both attempts, as a worker's agent would hold: the recovery must not see the first attempt's
    # request count or fires.
    reminders = SystemReminders[None](
        reminders=[
            Reminder('Check the plan.', first_after=2, max_fires=1, tag=None),
            Reminder('Every other request.', interval=2, tag=None),
        ]
    )

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = sum(isinstance(message, ModelResponse) for message in messages)
        requests.append(answered)
        if answered < 2:
            return ModelResponse(parts=[ToolCallPart('look', {}, tool_call_id=f'look-{answered}')])
        if answered == 2:
            if crash:
                raise RuntimeError('worker crashed')
            return ModelResponse(parts=[ToolCallPart('look', {}, tool_call_id='look-2')])
        return ModelResponse(parts=[TextPart('done')])

    def build() -> Agent[None, str]:
        agent = Agent(
            FunctionModel(model),
            name='system_reminders_journal',
            deps_type=type(None),
            capabilities=[reminders, JournalDurability(journal)],
        )

        @agent.tool_plain
        def look() -> str:
            tool_runs.append('look')
            return 'seen'

        return agent

    # The worker crashes on the third request, after both tool calls ran and the second request's reminders fired.
    with pytest.raises(RuntimeError, match='worker crashed'):
        await build().run('Fix the bug')
    assert tool_runs == ['look', 'look']

    crash = False
    result = await build().run('Fix the bug')

    assert result.output == 'done'
    # The recovery took both tool calls and the first two responses from the journal and counted the requests and
    # fires again over them: the `max_fires=1` reminder isn't sent a second time, and the cadence stays on even
    # requests, which it would leave if the first attempt's count carried over.
    assert _fired(result.all_messages()) == [
        (1, 'Check the plan.\n\nEvery other request.'),
        (3, 'Every other request.'),
    ]
    assert tool_runs == ['look', 'look', 'look']
    assert requests == [0, 1, 2, 2, 3]

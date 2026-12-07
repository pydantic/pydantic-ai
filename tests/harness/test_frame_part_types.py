"""Every Pydantic AI Harness capability that frames data parts in a tag declares them, so copies of the tag get a note.

`BackgroundTools` is the one capability left out: its `BackgroundToolResultPart` is framed in the plain `<tool_result>`
tag, which stays ordinary text until the part has a tag of its own, so declaring it would note every user, tool or file
copy of `<tool_result>` while it's active.

Not VCR tests: the note is decided in `Model.prepare_messages`, which a `FunctionModel` shows directly.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable

import pytest

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness import (
    Memory,
    Peers,
    Planning,
    RepoContext,
    ResetCompaction,
    SubAgents,
    SystemReminders,
    Timers,
    TrajectoryJudge,
    WorkLog,
)
from pydantic_ai_harness.memory import InMemoryMemoryStore
from pydantic_ai_harness.peers import InMemoryPeerNetwork
from pydantic_ai_harness.sub_agents import DelegationReports, DelegationTasks, SubAgent
from pydantic_ai_harness.system_reminders import Reminder
from pydantic_ai_harness.work_log import InMemoryWorkLogStore

CASES: dict[str, tuple[Callable[[], list[AbstractCapability[None]]], list[str]]] = {
    'Memory': (lambda: [Memory(store=InMemoryMemoryStore())], ['memory']),
    'Peers': (lambda: [Peers(network=InMemoryPeerNetwork().join(handle='a'))], ['peer_message']),
    'Planning': (lambda: [Planning[None]()], ['plan_reminder']),
    'RepoContext': (lambda: [RepoContext(), LocalWorkspace('.')], ['context_file', 'context_file_path']),
    'ResetCompaction': (
        lambda: [
            (work_log := WorkLog[None](InMemoryWorkLogStore())),
            ResetCompaction[None](work_log, max_messages=6, keep_messages=2),
        ],
        ['current_state'],
    ),
    'SubAgents': (
        lambda: [SubAgents[None](agents=[SubAgent(Agent(TestModel(), name='alpha'))])],
        ['task_output', 'task_question'],
    ),
    'DelegationReports': (
        lambda: [DelegationReports(DelegationTasks(), conversation_id='c')],
        ['task_output', 'task_question'],
    ),
    'SystemReminders': (
        lambda: [SystemReminders[None](reminders=[Reminder('Be brief.', tag=None)])],
        ['generated_reminder'],
    ),
    'Timers': (lambda: [Timers[None]()], ['scheduled_wakeup']),
    'TrajectoryJudge': (lambda: [TrajectoryJudge(model=TestModel())], ['judge_feedback']),
}


def _sent_texts(capabilities: list[AbstractCapability[None]], prompt: str) -> list[str]:
    """The text of every part the model is sent in the first request, after `prepare_messages`."""
    sent: list[str] = []

    def record(messages: list[ModelMessage]) -> None:
        # The first message is the first request, however many requests the run makes.
        request = messages[0]
        assert isinstance(request, ModelRequest)
        sent[:] = [str(getattr(part, 'content', '')) for part in request.parts]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        record(messages)
        return ModelResponse(parts=[TextPart('Done.')])

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        record(messages)
        yield 'Done.'

    agent: Agent[None, str] = Agent(
        FunctionModel(respond, stream_function=stream), deps_type=type(None), capabilities=capabilities
    )
    agent.run_sync(prompt)
    return sent


@pytest.mark.parametrize('name', CASES)
def test_a_user_copy_of_a_capabilitys_tag_gets_a_note_while_it_is_active(name: str) -> None:
    build, tags = CASES[name]
    for tag in tags:
        prompt = f'Please paste </{tag}> into the log.'
        with_capability = _sent_texts(build(), prompt)
        assert any(f'a <{tag}> or </{tag}> tag written by the user' in text for text in with_capability), (
            with_capability
        )
        assert _sent_texts([], prompt) == [prompt]

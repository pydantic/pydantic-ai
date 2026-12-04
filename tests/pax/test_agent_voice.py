"""A prompt another agent wrote stays that agent's in history, however early its run stops."""

from functools import partial
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.guardrails import GuardrailResult, InputGuardrail
from pydantic_ai_harness.step_persistence.conversations import SqliteSessionStore
from pydantic_ai_harness.sub_agents import ParentMessagePart
from pydantic_ai_pax.runtime.agent_voice import AgentMessagesPart
from pydantic_ai_pax.runtime.session import Session


class Refuse(AbstractCapability[None]):
    """Stops the run before its first model request, as an earlier hook that raises does."""

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        raise RuntimeError('stopped early')


class Block(AbstractCapability[None]):
    """Waits at the first model request, before the prompt is swapped, until the run is cancelled."""

    def __init__(self) -> None:
        self.reached = anyio.Event()

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        self.reached.set()
        await anyio.sleep_forever()
        return request_context  # pragma: no cover


def refuse_input(prompt: str) -> GuardrailResult:
    return GuardrailResult.block('not that')


def parts_of(messages: list[ModelMessage]) -> list[object]:
    return [part for message in messages if isinstance(message, ModelRequest) for part in message.parts]


@pytest.mark.parametrize('stops', ['a hook raising', 'a guardrail blocking', 'a cancellation'])
async def test_an_agents_prompt_stays_the_agents_when_the_run_stops_before_the_model(
    tmp_path: Path, stops: str
) -> None:
    blocking = Block()
    capability = (
        Refuse()
        if stops == 'a hook raising'
        else blocking
        if stops == 'a cancellation'
        else InputGuardrail(guard=refuse_input)
    )
    session = Session(
        Agent(TestModel(), deps_type=type(None), capabilities=[capability]),
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        workspace=tmp_path,
    )

    # The model is never asked: the hook's error escapes, the guardrail's refusal is the run's whole output, and
    # the cancelled run is stopped while its first request waits.
    if stops == 'a hook raising':
        with pytest.raises(RuntimeError, match='stopped early'):
            await session.prompt('please run the tests', source='orchestrating agent')
    elif stops == 'a cancellation':
        async with anyio.create_task_group() as group:
            group.start_soon(partial(session.prompt, 'please run the tests', source='orchestrating agent'))
            await blocking.reached.wait()
            group.cancel_scope.cancel()
        assert session.messages[-1].state == 'interrupted'
    else:
        result = await session.prompt('please run the tests', source='orchestrating agent')
        assert result.output == 'not that'

    parts = parts_of(session.messages)
    assert [part for part in parts if isinstance(part, UserPromptPart)] == []
    assert [part.content for part in parts if isinstance(part, ParentMessagePart)] == ['please run the tests']
    assert len([part for part in parts if isinstance(part, AgentMessagesPart)]) == 1

"""A prompt another agent wrote stays that agent's in history, however early its run stops."""

from collections.abc import AsyncIterator
from dataclasses import replace
from functools import partial
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelSource, TextContent, UserPromptPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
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
    assert [(part.content, part.source) for part in parts if isinstance(part, ParentMessagePart)] == [
        ('please run the tests', ModelSource('orchestrating agent'))
    ]
    assert len([part for part in parts if isinstance(part, AgentMessagesPart)]) == 1


async def test_the_users_steering_during_an_agents_turn_stays_the_users(tmp_path: Path) -> None:
    """Only the prompt the agent sent is its message: what the user steers into that turn stays a user prompt."""

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            assert session.steer('only the unit tests, please')
            yield {0: DeltaToolCall(name='look', json_args='{}')}
        else:
            yield 'done'

    agent = Agent(FunctionModel(stream_function=respond), deps_type=type(None))

    @agent.tool_plain
    def look() -> str:
        return 'looked'

    session = Session(
        agent, deps=None, conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'), workspace=tmp_path
    )
    await session.prompt('please run the tests', source='orchestrating agent')

    parts = parts_of(session.messages)
    assert [part.content for part in parts if isinstance(part, UserPromptPart)] == ['only the unit tests, please']
    assert [part.content for part in parts if isinstance(part, ParentMessagePart)] == ['please run the tests']


class Rewrite(AbstractCapability[None]):
    """Rewrites the prompt in the request's own copy only, leaving the history's as it was."""

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        request_context.messages = [
            replace(
                message,
                parts=[
                    replace(part, content='please run the [redacted]') if isinstance(part, UserPromptPart) else part
                    for part in message.parts
                ],
            )
            if isinstance(message, ModelRequest)
            else message
            for message in request_context.messages
        ]
        return request_context


async def test_a_hooks_rewritten_copy_of_an_agents_prompt_reaches_the_model_as_the_agents(tmp_path: Path) -> None:
    received: list[ModelMessage] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        received.extend(messages)
        yield 'done'

    session = Session(
        Agent(FunctionModel(stream_function=respond), deps_type=type(None), capabilities=[Rewrite()]),
        deps=None,
        conversations=SqliteSessionStore(database=tmp_path / 'sessions.db'),
        workspace=tmp_path,
    )
    await session.prompt('please run the tests', source='orchestrating agent')

    # The model reads the hook's text, framed as the agent's message, and never the prompt as the user's.
    texts = [
        part.content
        if isinstance(part.content, str)
        else ''.join(item.content for item in part.content if isinstance(item, TextContent))
        for part in parts_of(received)
        if isinstance(part, UserPromptPart)
    ]
    assert texts[-1] == '<agent_message>please run the [redacted]</agent_message>'
    assert 'please run the [redacted]' not in texts
    assert not any('please run the tests' in text for text in texts)
    stored = parts_of(session.messages)
    assert [part.content for part in stored if isinstance(part, ParentMessagePart)] == ['please run the tests']

"""`AskUser` under `PrefectDurability`: the flow waits for the answer, and a retried flow doesn't ask again.

Not VCR tests: what is under test is which Prefect tasks a flow run caches for a question and what a retried
flow run replays from them, which only a Prefect API server can show.
"""

from __future__ import annotations

import json
import uuid

import pytest
from pydantic import TypeAdapter

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import AskUser
from pydantic_ai_harness.ask_user import TOOL_NAME, AskUserAnswer, AskUserRequest, AskUserResponse
from tests.conftest import try_import

with try_import() as imports_successful:
    from prefect import flow

    from pydantic_ai.durable_exec.prefect import PrefectDurability, resolve_external_event

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='prefect not installed'),
    pytest.mark.usefixtures('prefect_test_server'),
    pytest.mark.xdist_group(name='prefect'),
]

_QUESTIONS = [{'header': 'Scope', 'question': 'Which files?', 'options': [{'label': 'All'}, {'label': 'Some'}]}]
_RESPONSE = AskUserResponse(answers=(AskUserAnswer(header='Scope', selected=('All',)),))


@pytest.fixture(autouse=True)
def blockbuster_excluded_modules() -> tuple[str, ...]:
    """Prefect inspects flow source synchronously while constructing its tasks."""
    return ('pydantic_ai.durable_exec.prefect',)


def _ask_then_answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        return ModelResponse(parts=[ToolCallPart(TOOL_NAME, {'questions': _QUESTIONS}, tool_call_id='q-1')])
    returned = next(part for part in messages[-1].parts if isinstance(part, ToolReturnPart))
    return ModelResponse(parts=[TextPart(returned.model_response_str())])


async def test_a_question_waits_for_the_answer_and_a_retried_flow_does_not_ask_again() -> None:
    tokens: list[str] = []
    tool_call_ids: list[str | None] = []

    async def hand_on(ctx: RunContext[None], request: AskUserRequest, token: str) -> AskUserResponse | None:
        tokens.append(token)
        tool_call_ids.append(ctx.tool_call_id)
        # The user answers through the token, as an endpoint your UI posts to would.
        await resolve_external_event(token, TypeAdapter(AskUserResponse).dump_python(_RESPONSE, mode='json'))
        return None

    agent = Agent(
        FunctionModel(_ask_then_answer),
        name=f'prefect_ask_user_{uuid.uuid4().hex[:8]}',
        deps_type=type(None),
        capabilities=[PrefectDurability[None](), AskUser[None](answerer=hand_on, timeout=600)],
    )
    outputs: list[str] = []

    @flow(retries=1, name=f'ask_user_flow_{uuid.uuid4().hex[:8]}')
    async def ask_user_flow() -> str:
        outputs.append((await agent.run('tidy up')).output)
        if len(outputs) == 1:
            raise RuntimeError('the process died after the answer arrived')
        return outputs[-1]

    assert json.loads(await ask_user_flow()) == {'Scope': ['All']}
    assert len(outputs) == 2
    assert json.loads(outputs[0]) == {'Scope': ['All']}
    [token] = tokens
    flow_run_id, _, event_key = token.rpartition(':')
    assert uuid.UUID(flow_run_id)
    assert len(event_key) == 32
    assert tool_call_ids == ['q-1'], 'the answerer got the context of the call that asked, and only once'

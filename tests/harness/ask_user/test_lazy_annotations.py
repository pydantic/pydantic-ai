"""An answerer whose parameters are only counted can be hinted with `TYPE_CHECKING`-only imports on Python 3.14+.

This module has no `from __future__ import annotations`, which would turn every hint into a string that
`inspect.signature` never evaluates.

No cassettes: the parameters are counted in process, so a recorded provider exchange would add nothing.
"""

import sys
from typing import TYPE_CHECKING

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.ask_user import AskUser, AskUserAnswer, AskUserResponse

if TYPE_CHECKING:
    from pydantic_ai import RunContext
    from pydantic_ai_harness.ask_user import AskUserRequest

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 14), reason='an unquoted `TYPE_CHECKING`-only hint needs PEP 649'
)


def ask_then_finish(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(messages) == 1:
        question = {'header': 'H', 'question': 'Which?', 'options': [{'label': 'A'}, {'label': 'B'}]}
        return ModelResponse(parts=[ToolCallPart('ask_user_question', {'questions': [question]})])
    return ModelResponse(parts=[TextPart('done')])


async def test_answerer_that_takes_the_run_context():
    asked: list[int] = []

    async def answerer(ctx: RunContext, request: AskUserRequest) -> AskUserResponse:
        asked.append(ctx.run_step)
        return AskUserResponse(
            answers=tuple(AskUserAnswer(header=q.header, selected=('A',)) for q in request.questions)
        )

    agent = Agent(FunctionModel(ask_then_finish), capabilities=[AskUser(answerer=answerer)])

    assert (await agent.run('Hello')).output == 'done'
    assert asked == [1]

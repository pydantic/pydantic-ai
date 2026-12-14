from pydantic_ai import RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.ask_user import (
    AskUserAnsweredEvent,
    AskUserRequest,
    AskUserRequestedEvent,
    AskUserResponse,
    Question,
    QuestionOption,
)
from pydantic_ai_pax.builtin_plugins.run_waits import RunWaits, RunWaitsCapability


async def test_an_answer_to_no_open_question_is_not_a_change() -> None:
    """Fires the capability's events directly: what it tracks needs no model request, so no VCR test."""
    changes: list[None] = []
    waits = RunWaits(on_change=lambda: changes.append(None))
    capability = RunWaitsCapability(waits)
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id='run')
    question = Question(
        header='Pick', question='Which?', options=(QuestionOption(label='A'), QuestionOption(label='B'))
    )
    await capability.on_event(ctx, event=AskUserRequestedEvent(request=AskUserRequest(id='q1', questions=(question,))))
    for request_id in ('q2', 'q1', 'q1'):
        await capability.on_event(ctx, event=AskUserAnsweredEvent(request_id=request_id, response=AskUserResponse()))
    assert len(changes) == 2, 'one for the question, one for its answer'
    assert not waits.waiting

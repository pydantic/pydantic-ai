from pydantic_ai_harness.ask_user import AskUserAnsweredEvent, AskUserResponse
from pydantic_ai_pax.builtin_plugins.run_waits import RunWaits


def test_an_answer_to_no_open_question_is_not_a_change() -> None:
    changes: list[None] = []
    waits = RunWaits(on_change=lambda: changes.append(None))
    waits.questions['run'] = {'q1'}
    for request_id in ('q2', 'q1', 'q1'):
        waits.answered('run', AskUserAnsweredEvent(request_id=request_id, response=AskUserResponse()))
    waits.answered('other', AskUserAnsweredEvent(request_id='q1', response=AskUserResponse()))
    assert len(changes) == 1
    assert not waits.waiting

"""The orchestrator's approval policy, using inert questions without a model or a tool execution."""

import io

import anyio
import pytest
from rich.console import Console

from pydantic_ai_harness.ask_user import AskUserAnswer, AskUserRequest, AskUserResponse, Question, QuestionOption
from pydantic_ai_pax.builtin_plugins.web.client import SessionView
from pydantic_ai_pax.builtin_plugins.web.local_client import LocalClient
from pydantic_ai_pax.builtin_plugins.web.protocol import ApprovalInfo, QuestionAsked, QuestionInfo, Questions
from pydantic_ai_pax.builtin_plugins.web.service import WebService
from pydantic_ai_pax.builtin_plugins.web.workspace_tools import SessionAnswer, WorkspaceTools
from pydantic_ai_pax.plugins import PluginHost, Transcript
from pydantic_ai_pax.runtime.permissions import APPROVE, APPROVE_SESSION, DENY, HEADER


@pytest.fixture
def workspace_view(monkeypatch: pytest.MonkeyPatch) -> tuple[WorkspaceTools, SessionView]:
    host = PluginHost[None](name='web', console=Console(file=io.StringIO()), settings={}, conversation=Transcript())
    service = WebService(host=host)
    view = SessionView(LocalClient(service, service.default().session.id))

    async def followed(workspace_id: str, *, start: bool = False) -> SessionView:
        return view

    tools = WorkspaceTools(service)
    monkeypatch.setattr(tools, 'view', followed)
    return tools, view


@pytest.mark.parametrize('with_metadata', [False, True], ids=['held-call', 'permissions'])
@pytest.mark.parametrize('choice', [APPROVE, APPROVE_SESSION, DENY, 'custom', None])
async def test_tool_approvals_wait_for_the_human(
    workspace_view: tuple[WorkspaceTools, SessionView], with_metadata: bool, choice: str | None
) -> None:
    """Pin the routing policy without running the represented action or asking any model."""
    tools, view = workspace_view
    answerer = tools.service.answerer
    # A different header proves that metadata alone identifies a permission card.
    header = 'Review' if with_metadata else HEADER
    request = AskUserRequest(
        id='human-only-request',
        questions=(
            Question(
                header=header,
                question='An inert approval choice.',
                options=tuple(QuestionOption(label=label) for label in (APPROVE, APPROVE_SESSION, DENY)),
            ),
        ),
    )
    responses: list[AskUserResponse] = []
    human_answer = AskUserAnswer(header=header, selected=(APPROVE,))

    async def ask() -> None:
        responses.append(await answerer(request))

    async with anyio.create_task_group() as group:
        group.start_soon(ask)
        await anyio.wait_all_tasks_blocked()
        [questions] = answerer.questions
        if with_metadata:
            questions.approval = ApprovalInfo(
                tool='example', action='write', subject='example.txt', reason='Human choice'
            )
        view.apply(QuestionAsked(questions=questions))

        reading = await tools.session_read('workspace')
        waiting = await tools.session_wait('workspace')
        for summary in (reading, waiting):
            assert 'Waiting on a tool approval' in summary
            assert 'Ask the user' in summary
            assert request.id not in summary
            assert request.questions[0].question not in summary
            assert all(option.label not in summary for option in request.questions[0].options)
        assert 'session_answer' not in waiting

        answers: list[SessionAnswer] | None = None
        if choice == 'custom':
            answers = [SessionAnswer(header=header, custom='A typed answer')]
        elif choice is not None:
            answers = [SessionAnswer(header=header, selected=[choice])]
        assert 'Ask the user' in await tools.session_answer('workspace', request.id, answers)
        assert responses == []
        assert answerer.questions == [questions]
        assert view.questions == {request.id: questions}

        # The human route can still answer the same inert card.
        tools.service.default().answer(request.id, [human_answer])
    assert responses == [AskUserResponse(answers=(human_answer,))]
    assert answerer.questions == []


async def test_ordinary_questions_still_work_beside_an_approval(
    workspace_view: tuple[WorkspaceTools, SessionView],
) -> None:
    tools, view = workspace_view
    answerer = tools.service.answerer
    held = Questions(id='held', questions=[QuestionInfo(header=HEADER, question='Private approval text', options=[])])
    view.apply(QuestionAsked(questions=held))
    request = AskUserRequest(
        id='ordinary',
        questions=(
            Question(
                header='Colour',
                question='Which colour?',
                options=(QuestionOption(label='Blue'), QuestionOption(label='Red')),
            ),
        ),
    )
    responses: list[AskUserResponse] = []

    async def ask() -> None:
        responses.append(await answerer(request))

    async with anyio.create_task_group() as group:
        group.start_soon(ask)
        await anyio.wait_all_tasks_blocked()
        [questions] = answerer.questions
        view.apply(QuestionAsked(questions=questions))
        for summary in (await tools.session_read('workspace'), await tools.session_wait('workspace')):
            assert 'Question request ordinary:' in summary
            assert 'Colour: Which colour? Options: Blue' in summary
            assert 'Waiting on a tool approval' in summary
            assert 'Private approval text' not in summary
        assert 'Answer with `session_answer`' in await tools.session_wait('workspace')
        assert await tools.session_answer(
            'workspace', request.id, [SessionAnswer(header='Colour', selected=['Blue'])]
        ) == ('Answered. Wait with `session_wait`.')
    assert responses == [AskUserResponse(answers=(AskUserAnswer(header='Colour', selected=('Blue',)),))]
    assert view.questions == {'held': held}

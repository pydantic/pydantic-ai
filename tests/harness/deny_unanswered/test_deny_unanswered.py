from __future__ import annotations

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import HandleDeferredToolCalls, PrefixTools
from pydantic_ai.exceptions import CallDeferred
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults
from pydantic_ai_harness import DenyUnanswered
from pydantic_ai_harness.ask_user import AskUser
from pydantic_ai_harness.deny_unanswered import DEFAULT_MESSAGE, DEFAULT_QUESTION_MESSAGE
from tests.harness.conftest import Instrumented, IsStr

from .._deferred_tools import QUESTION, call_then_echo


def _tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]


def _approval_agent(
    ran: list[int], *, deny: bool, message: str | None = None
) -> Agent[None, str | DeferredToolRequests]:
    """An agent whose model calls `danger`, which needs approval, recording each run of its body in `ran`.

    With `deny`, it has a `DenyUnanswered`, with `message` when one is given.
    """
    agent = Agent(
        call_then_echo('danger', {'x': 1}, 'c1', 'done'),
        capabilities=[DenyUnanswered() if message is None else DenyUnanswered(message=message)] if deny else [],
        output_type=[str, DeferredToolRequests],
    )

    @agent.tool_plain(requires_approval=True)
    def danger(x: int) -> str:
        ran.append(x)
        return 'ran'

    return agent


class TestDenyUnanswered:
    @pytest.mark.parametrize(
        ('message', 'expected'),
        [
            pytest.param(None, DEFAULT_MESSAGE, id='default'),
            pytest.param('Nobody is on duty to approve.', 'Nobody is on duty to approve.', id='custom'),
        ],
    )
    async def test_answers_approval_required_tool_in_run(self, message: str | None, expected: str):
        """A held approval is denied in-run with `message`; the tool body never runs."""
        ran: list[int] = []
        result = await _approval_agent(ran, deny=True, message=message).run('do it')
        assert result.output == 'done'
        assert ran == []
        assert [(part.tool_name, part.content) for part in _tool_returns(result.all_messages())] == [
            ('danger', expected)
        ]

    async def test_marks_and_records_the_calls_it_denied_and_answered(self, instrumented: Instrumented):
        """One decision names the approvals it denied and the questions it answered, by tool call id."""
        instrumentation, exporter = instrumented(False)
        denied = await _approval_agent([], deny=True).run('do it', capabilities=[instrumentation])
        question_agent = Agent(
            call_then_echo('ask_user_question', {'questions': QUESTION}, 'q1', 'done'),
            capabilities=[AskUser(answerer=None), DenyUnanswered(), instrumentation],
            output_type=[str, DeferredToolRequests],
        )
        answered = await question_agent.run('go')

        # History says who gave each result, as it does for `ApprovalReviewer`'s.
        assert [
            (part.tool_call_id, part.answered_by)
            for result in (denied, answered)
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ] == [('c1', 'deny_unanswered'), ('q1', 'deny_unanswered')]

        decisions = [
            span for span in exporter.get_finished_spans() if span.name == 'deny_unanswered answered deferred calls'
        ]
        assert [dict(span.attributes or {}) for span in decisions] == snapshot(
            [
                {
                    'pydantic_ai.deny_unanswered.denied_tool_call_ids': ('c1',),
                    'pydantic_ai.deny_unanswered.answered_tool_call_ids': (),
                    'pydantic_ai.capability.id': IsStr(),
                    'pydantic_ai.capability.namespace': 'deny_unanswered',
                },
                {
                    'pydantic_ai.deny_unanswered.denied_tool_call_ids': (),
                    'pydantic_ai.deny_unanswered.answered_tool_call_ids': ('q1',),
                    'pydantic_ai.capability.id': IsStr(),
                    'pydantic_ai.capability.namespace': 'deny_unanswered',
                },
            ]
        )

    async def test_asker_listed_after_still_asks_first(self):
        """A present person still answers: `DenyUnanswered` runs after `HandleDeferredToolCalls` in any list order."""
        ran: list[int] = []
        asked: list[str] = []

        def ask(ctx: RunContext[None], requests: DeferredToolRequests, token: str) -> DeferredToolResults:
            asked.extend(call.tool_call_id for call in requests.approvals)
            return DeferredToolResults(approvals={call.tool_call_id: True for call in requests.approvals})

        agent = _approval_agent(ran, deny=False)
        result = await agent.run('do it', capabilities=[DenyUnanswered(), HandleDeferredToolCalls(ask)])
        assert result.output == 'done'
        assert asked == ['c1']
        assert ran == [1]

    @pytest.mark.parametrize(
        ('question_message', 'expected'),
        [
            pytest.param(None, DEFAULT_QUESTION_MESSAGE, id='default'),
            pytest.param('Nobody is on duty; decide yourself.', 'Nobody is on duty; decide yourself.', id='custom'),
        ],
    )
    async def test_answers_ask_user_question_in_run(self, question_message: str | None, expected: str):
        """An unanswered `AskUser` question gets `question_message` as its tool result, and the run finishes."""
        agent = Agent(
            call_then_echo('ask_user_question', {'questions': QUESTION}, 'q1', 'done'),
            capabilities=[
                AskUser(answerer=None),
                DenyUnanswered() if question_message is None else DenyUnanswered(question_message=question_message),
            ],
            output_type=[str, DeferredToolRequests],
        )

        result = await agent.run('go')
        assert result.output == 'done'
        assert [(part.tool_name, part.content) for part in _tool_returns(result.all_messages())] == [
            ('ask_user_question', expected)
        ]

    async def test_answers_prefixed_ask_user_question_in_run(self):
        """An `AskUser` question is found by its ownership metadata, so a `PrefixTools` rename still gets answered."""
        agent = Agent(
            call_then_echo('user_ask_user_question', {'questions': QUESTION}, 'q1', 'done'),
            capabilities=[PrefixTools(AskUser(answerer=None), prefix='user'), DenyUnanswered()],
            output_type=[str, DeferredToolRequests],
        )

        result = await agent.run('go')
        assert result.output == 'done'
        assert [(part.tool_name, part.content) for part in _tool_returns(result.all_messages())] == [
            ('user_ask_user_question', DEFAULT_QUESTION_MESSAGE)
        ]

    async def test_leaves_other_deferred_calls_deferred(self):
        """A deferred call that is neither an approval nor an `AskUser` question is left for its own handler."""
        agent = Agent(
            call_then_echo('wait_for_job', {}, 'j1', 'unreached'),
            capabilities=[DenyUnanswered()],
            output_type=[str, DeferredToolRequests],
        )

        @agent.tool_plain
        def wait_for_job() -> str:
            raise CallDeferred

        result = await agent.run('start the job')
        assert isinstance(result.output, DeferredToolRequests)
        assert [call.tool_call_id for call in result.output.calls] == ['j1']
        assert result.output.approvals == []

    async def test_leaves_external_call_named_like_ask_user_deferred(self):
        """A tool named `ask_user_question` that defers without `kind='question'` is not treated as a question."""
        agent = Agent(
            call_then_echo('ask_user_question', {}, 'q1', 'unreached'),
            capabilities=[DenyUnanswered()],
            output_type=[str, DeferredToolRequests],
        )

        @agent.tool_plain
        def ask_user_question() -> str:
            raise CallDeferred

        result = await agent.run('go')
        assert isinstance(result.output, DeferredToolRequests)
        assert [call.tool_call_id for call in result.output.calls] == ['q1']

    async def test_without_capability_calls_stay_deferred(self):
        """Without `DenyUnanswered` the run pauses on `DeferredToolRequests` and the caller's approval runs the tool."""
        ran: list[int] = []
        agent = _approval_agent(ran, deny=False)

        result = await agent.run('do it')
        assert isinstance(result.output, DeferredToolRequests)
        assert [call.tool_call_id for call in result.output.approvals] == ['c1']
        assert ran == []

        resumed = await agent.run(
            message_history=result.all_messages(), deferred_tool_results=DeferredToolResults(approvals={'c1': True})
        )
        assert resumed.output == 'done'
        assert ran == [1]

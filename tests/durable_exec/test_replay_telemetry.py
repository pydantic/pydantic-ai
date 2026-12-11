"""The engine-facing hooks that keep replayed durable work out of telemetry."""

from __future__ import annotations

from collections.abc import Callable

from logfire.testing import CaptureLogfire

from pydantic_ai import Agent
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.durable_exec import record_durable_unit, replay_scope
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDenied
from tests.durable_exec.span_utils import approval_decision_events


def _span_names(capfire: CaptureLogfire) -> list[str]:
    return [span['name'] for span in capfire.exporter.exported_spans_as_dict()]


async def test_record_durable_unit_outside_a_scope_does_nothing(capfire: CaptureLogfire) -> None:
    record_durable_unit(executed=True)
    record_durable_unit(executed=False)

    await Agent(TestModel(), name='a', capabilities=[Instrumentation()]).run('go')

    assert _span_names(capfire) == ['chat test', 'invoke_agent a']


async def test_is_replaying_drops_spans_that_end_while_replaying(capfire: CaptureLogfire) -> None:
    replaying = True
    agent = Agent(TestModel(), name='a', capabilities=[Instrumentation()])

    with replay_scope(is_replaying=lambda: replaying):
        await agent.run('go')
    assert _span_names(capfire) == []

    replaying = False
    with replay_scope(is_replaying=lambda: replaying):
        await agent.run('go')
    assert _span_names(capfire) == ['chat test', 'invoke_agent a']


async def _deny_on_resume(capfire: CaptureLogfire, *, on_resume: Callable[[], None] | None = None) -> None:
    """Defer an approval-gated call, then resume the run with it denied.

    `on_resume` runs when the model is called on the resumed run, after the denial is applied.
    """

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('my_tool', {}, tool_call_id='call-1')])
        if on_resume is not None:
            on_resume()
        return ModelResponse(parts=[TextPart('Done!')])

    agent = Agent(
        FunctionModel(llm), name='a', output_type=[str, DeferredToolRequests], capabilities=[Instrumentation()]
    )

    @agent.tool_plain(requires_approval=True)
    def my_tool() -> None:  # pragma: no cover
        raise AssertionError('a denied call never runs')

    first = await agent.run('go')
    assert isinstance(first.output, DeferredToolRequests)
    capfire.exporter.clear()
    await agent.run(
        message_history=first.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'call-1': ToolDenied()}),
    )


_DENIAL = (
    'invoke_agent a',
    {'gen_ai.tool.call.id': 'call-1', 'gen_ai.tool.name': 'my_tool', 'pydantic_ai.approval.approved': False},
)


async def test_a_denial_applied_while_replaying_is_not_recorded(capfire: CaptureLogfire) -> None:
    """The run span still ends after the engine catches up, and carries no second record of the denial.

    Not a VCR test: what it varies is the replay state the engine reports, which no recording holds.
    """
    replaying = True

    def catch_up() -> None:
        nonlocal replaying
        replaying = False

    with replay_scope(is_replaying=lambda: replaying):
        await _deny_on_resume(capfire, on_resume=catch_up)

    assert 'invoke_agent a' in _span_names(capfire)
    assert approval_decision_events(capfire.exporter.exported_spans, 'invoke_agent') == []


async def test_a_denial_applied_while_not_replaying_is_recorded(capfire: CaptureLogfire) -> None:
    """The live twin of the replaying case records the denial once.

    Not a VCR test: what it varies is the replay state the engine reports, which no recording holds.
    """
    with replay_scope(is_replaying=lambda: False):
        await _deny_on_resume(capfire)

    assert approval_decision_events(capfire.exporter.exported_spans, 'invoke_agent') == [_DENIAL]


async def test_a_denial_is_recorded_when_the_engine_cannot_report_replaying(capfire: CaptureLogfire) -> None:
    """An engine that reports each durable unit instead can't say it is replaying at a given moment.

    Not a VCR test: what it varies is the replay state the engine reports, which no recording holds.
    """
    with replay_scope():
        await _deny_on_resume(capfire)

    assert approval_decision_events(capfire.exporter.exported_spans, 'invoke_agent') == [_DENIAL]

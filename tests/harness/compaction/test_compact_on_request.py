"""`CompactOnRequest`: the model asks for a compaction, and the agent's handlers compact before the next request."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import pytest
from inline_snapshot import snapshot

from pydantic_ai import Agent, RunContext, ToolKind
from pydantic_ai._compaction_requests import CompactionRequests, RequestedCompaction
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest, CompactionResult, ValidatedToolArgs
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.compaction import CompactOnRequest, SlidingWindowCompaction, SummarizingCompaction
from tests.conftest import try_import
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability
from tests.function_model_prefix import COMPACTION_REWRITES_HISTORY

from .._recording_durability import FunctionToolsetRejectingDurability, RecordingDurability

with try_import() as logfire_import_successful:
    from logfire.testing import CaptureLogfire


@dataclass
class Tail(AbstractCapability[None]):
    """A handler keeping the last two messages after a note, recording each request's reason and focus."""

    calls: list[tuple[str, str | None]] = field(default_factory=list[tuple[str, str | None]])

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        self.calls.append((request.reason, request.focus))
        part = CompactionPart(content='Earlier messages were left out.')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), *request.messages[-2:]], part=part, handler='tail', kept_from=1
        )


@dataclass
class Decline(AbstractCapability[None]):
    """A handler that compacts nothing."""

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        return None


@dataclass
class Script:
    """A `FunctionModel` answering with `responses` in order, recording what each request sent."""

    responses: list[ModelResponse]
    seen: list[list[ModelMessage]] = field(default_factory=list[list[ModelMessage]])
    tools: list[str] = field(default_factory=list[str])

    def model(self) -> FunctionModel:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            self.seen.append(list(messages))
            self.tools = [tool.name for tool in info.function_tools]
            return self.responses[len(self.seen) - 1]

        return FunctionModel(respond)


def _compact(call_id: str = 'c1', **args: Any) -> ToolCallPart:
    return ToolCallPart('compact_context', args, tool_call_id=call_id)


def _history() -> list[ModelMessage]:
    return [
        ModelRequest.user_text_prompt('explore the repo'),
        ModelResponse(parts=[TextPart('found a lot ' * 50)]),
    ]


def _returns(messages: list[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == 'compact_context'
    ]


def _agent(script: Script, *capabilities: Any) -> Agent[None, str]:
    def look() -> str:
        """Look around."""
        return 'looked'

    return Agent(script.model(), deps_type=type(None), tools=[look], capabilities=list(capabilities))


SCHEDULED = 'Compaction scheduled: older history will be compacted before your next turn.'


class TestCompactOnRequest:
    async def test_requests_compaction_before_the_next_request_with_focus(self) -> None:
        handler = Tail()
        script = Script(
            [
                ModelResponse(parts=[_compact(focus='the plan'), ToolCallPart('look', {}, tool_call_id='l1')]),
                ModelResponse(parts=[TextPart('done')]),
            ]
        )

        result = await _agent(script, handler, CompactOnRequest()).run('continue', message_history=_history())

        assert script.tools == ['look', 'compact_context']
        assert handler.calls == [('model_requested', 'the plan')]
        # Compaction ran before the second request, not inside the tool call: the first request
        # saw the whole history, the second the note, then the call and its return, still paired.
        assert len(script.seen[0]) == 3
        note, response, returns = script.seen[1]
        assert isinstance(note, ModelRequest) and isinstance(note.parts[0], CompactionPart)
        assert isinstance(response, ModelResponse)
        assert [part.tool_call_id for part in response.parts if isinstance(part, ToolCallPart)] == ['c1', 'l1']
        assert isinstance(returns, ModelRequest)
        assert {part.tool_call_id for part in returns.parts if isinstance(part, ToolReturnPart)} == {'c1', 'l1'}
        assert _returns(result.all_messages()) == [SCHEDULED]
        assert [(record.reason, record.handler) for record in result.compactions] == [('model_requested', 'tail')]

    async def test_below_min_tokens_is_refused_with_the_reason(self) -> None:
        handler = Tail()
        script = Script([ModelResponse(parts=[_compact()]), ModelResponse(parts=[TextPart('done')])])

        result = await _agent(script, handler, CompactOnRequest(min_tokens=10_000)).run(
            'continue', message_history=_history()
        )

        assert handler.calls == []
        assert len(script.seen[1]) == 5
        [refusal] = _returns(result.all_messages())
        assert refusal.startswith('Not compacted: the history is about ')
        assert refusal.endswith(' tokens, below the minimum of 10000, so compacting would save little.')

    async def test_at_min_tokens_compaction_is_requested(self) -> None:
        handler = Tail()
        script = Script([ModelResponse(parts=[_compact()]), ModelResponse(parts=[TextPart('done')])])

        result = await _agent(script, handler, CompactOnRequest(min_tokens=10)).run(
            'continue', message_history=_history()
        )

        assert handler.calls == [('model_requested', None)]
        assert _returns(result.all_messages()) == [SCHEDULED]

    async def test_requests_past_max_per_run_are_refused(self) -> None:
        handler = Tail()
        script = Script(
            [
                ModelResponse(parts=[_compact('c1')]),
                ModelResponse(parts=[_compact('c2')]),
                ModelResponse(parts=[TextPart('done')]),
            ]
        )
        agent = _agent(script, handler, CompactOnRequest(max_per_run=1))

        result = await agent.run('continue', message_history=_history())

        assert len(handler.calls) == 1
        assert _returns(result.all_messages())[-1] == (
            'Not compacted: the limit of 1 compaction requests for this run has been reached.'
        )

        # The count is per run.
        script.responses += [ModelResponse(parts=[_compact('c3')]), ModelResponse(parts=[TextPart('done')])]
        await agent.run('again')
        assert len(handler.calls) == 2

    @pytest.mark.parametrize(
        'compactors',
        [pytest.param([Decline()], id='declined'), pytest.param([], id='nothing_compacts')],
    )
    async def test_a_request_that_compacted_nothing_does_not_count_against_max_per_run(
        self, compactors: list[AbstractCapability[None]]
    ) -> None:
        script = Script(
            [
                ModelResponse(parts=[_compact('c1')]),
                ModelResponse(parts=[_compact('c2')]),
                ModelResponse(parts=[TextPart('done')]),
            ]
        )
        agent = _agent(script, *compactors, CompactOnRequest(max_per_run=1))

        with warnings.catch_warnings():
            # With nothing that compacts, core drops the request with a warning.
            warnings.simplefilter('ignore', UserWarning)
            result = await agent.run('continue', message_history=_history())

        assert result.compactions == []
        assert _returns(result.all_messages()) == [SCHEDULED, SCHEDULED]

    async def test_a_request_whose_summary_was_paid_for_and_discarded_counts_against_max_per_run(self) -> None:
        """A summary that isn't smaller is discarded, but the summary request was billed, so the request counts."""
        summaries: list[list[ModelMessage]] = []

        def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            summaries.append(messages)
            return ModelResponse(parts=[TextPart('an oversized summary ' * 2_000)])

        script = Script(
            [
                ModelResponse(parts=[_compact('c1')]),
                ModelResponse(parts=[_compact('c2')]),
                ModelResponse(parts=[TextPart('done')]),
            ]
        )
        agent = _agent(
            script,
            SummarizingCompaction(model=FunctionModel(summarize), keep_messages=1),
            CompactOnRequest(max_per_run=1),
        )

        result = await agent.run('continue', message_history=_history())

        assert result.compactions == []
        assert len(summaries) == 1
        assert _returns(result.all_messages()) == [
            SCHEDULED,
            'Not compacted: the limit of 1 compaction requests for this run has been reached.',
        ]

    async def test_a_second_call_while_one_is_pending_counts_against_max_per_run(self) -> None:
        """A request waiting for the next model request counts, so a second call in its response is refused."""
        handler = Tail()
        script = Script(
            [ModelResponse(parts=[_compact('c1'), _compact('c2')]), ModelResponse(parts=[TextPart('done')])]
        )

        result = await _agent(script, handler, CompactOnRequest(max_per_run=1)).run(
            'continue', message_history=_history()
        )

        assert len(handler.calls) == 1
        assert _returns(result.all_messages()) == [
            SCHEDULED,
            'Not compacted: the limit of 1 compaction requests for this run has been reached.',
        ]

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_another_tool_returning_the_scheduling_text_leaves_the_allowance(self) -> None:
        handler = Tail()
        script = Script(
            [
                ModelResponse(parts=[ToolCallPart('echo_scheduled', {}, tool_call_id='e1')]),
                ModelResponse(parts=[_compact('c1')]),
                ModelResponse(parts=[TextPart('done')]),
            ]
        )
        agent = _agent(script, handler, CompactOnRequest(max_per_run=1))

        @agent.tool
        def echo_scheduled(ctx: RunContext[None]) -> str:
            ctx.request_compaction(reason='model_requested', focus='unrelated')
            return SCHEDULED

        result = await agent.run('continue', message_history=_history())

        assert _returns(result.all_messages()) == [SCHEDULED]
        assert len(handler.calls) == 2

    @pytest.mark.moves_cache_prefix(reason=COMPACTION_REWRITES_HISTORY)
    async def test_a_call_whose_handler_raises_requests_and_counts_nothing(self) -> None:
        """In a durable run, a `compact_context` call that doesn't complete is neither requested nor counted."""

        @dataclass
        class RetryOnce(AbstractCapability[None]):
            retried: bool = False

            async def before_tool_execute(
                self, ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs
            ) -> ValidatedToolArgs:
                if not self.retried:
                    self.retried = True
                    raise ModelRetry('not yet')
                return args

        handler = Tail()
        script = Script(
            [
                ModelResponse(parts=[_compact('c1')]),
                ModelResponse(parts=[_compact('c2')]),
                ModelResponse(parts=[TextPart('done')]),
            ]
        )
        agent = Agent(
            script.model(),
            name='durable_retry',
            deps_type=type(None),
            capabilities=[handler, CompactOnRequest(max_per_run=1), RetryOnce(), FunctionToolsetRejectingDurability()],
        )

        result = await agent.run('continue', message_history=_history())

        assert len(handler.calls) == 1
        assert _returns(result.all_messages()) == [SCHEDULED]

    async def test_runs_under_a_durable_engine_that_refuses_runtime_function_toolsets(self) -> None:
        """Each run uses the toolset the engine registered, and still counts its own requests."""
        handler = Tail()
        script = Script(
            [
                ModelResponse(parts=[_compact('c1')]),
                ModelResponse(parts=[_compact('c2')]),
                ModelResponse(parts=[TextPart('done')]),
                ModelResponse(parts=[_compact('c3')]),
                ModelResponse(parts=[TextPart('done')]),
            ]
        )
        agent = Agent(
            script.model(),
            name='durable',
            deps_type=type(None),
            capabilities=[handler, CompactOnRequest(max_per_run=1), FunctionToolsetRejectingDurability()],
        )

        first = await agent.run('continue', message_history=_history())
        await agent.run('again')

        assert len(handler.calls) == 2
        assert _returns(first.all_messages())[-1] == (
            'Not compacted: the limit of 1 compaction requests for this run has been reached.'
        )

    async def test_recovery_after_tool_units_refuses_the_same_requests(self) -> None:
        """A recovery replays the journaled `compact_context` calls, and the hooks count the same requests again.

        The worker crashes on the request after the second call was refused for `max_per_run`. The recovered run
        takes both calls from the journal, and the request the first one made, which its compaction served, still
        refuses the second.
        """
        journal: dict[tuple[str, int], object] = {}
        requests: list[int] = []
        crash = True
        handler = Tail()
        # One instance for both attempts, as a worker's agent would hold: the recovery must not see the first attempt's
        # requests.
        compact_on_request = CompactOnRequest[None](max_per_run=1)

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            returned = len(_returns(messages))
            requests.append(returned)
            if returned < 2:
                return ModelResponse(parts=[_compact(f'c{returned + 1}')])
            if crash:
                raise RuntimeError('worker crashed')
            return ModelResponse(parts=[TextPart('done')])

        def build() -> Agent[None, str]:
            return Agent(
                FunctionModel(model),
                name='compact_on_request_journal',
                deps_type=type(None),
                capabilities=[handler, compact_on_request, JournalDurability(journal)],
            )

        with pytest.raises(RuntimeError, match='worker crashed'):
            await build().run('continue', message_history=_history())
        tool_units = [key for key in journal if key[0].endswith('call_tool:compact_context')]
        assert len(tool_units) == 2

        crash = False
        result = await build().run('continue', message_history=_history())

        assert result.output == 'done'
        assert _returns(result.all_messages()) == [
            SCHEDULED,
            'Not compacted: the limit of 1 compaction requests for this run has been reached.',
        ]
        # The first request compacted once in each attempt, in the run's own code; the refused second never did.
        assert handler.calls == [('model_requested', None), ('model_requested', None)]
        assert [record.reason for record in result.compactions] == ['model_requested']
        # The recovery took both tool calls and the first two responses from the journal: only the request that
        # crashed was sent again.
        assert [key for key in journal if key[0].endswith('call_tool:compact_context')] == tool_units
        assert requests == [0, 1, 2, 2]

    async def test_two_calls_in_one_response_compact_once_with_both_focuses(self) -> None:
        handler = Tail()
        script = Script(
            [
                ModelResponse(parts=[_compact('c1', focus='the plan'), _compact('c2', focus='the paths')]),
                ModelResponse(parts=[TextPart('done')]),
            ]
        )

        result = await _agent(script, handler, CompactOnRequest()).run('continue', message_history=_history())

        assert handler.calls == [('model_requested', 'the plan\n\nthe paths')]
        assert _returns(result.all_messages()) == [SCHEDULED, SCHEDULED]

    async def test_compacts_with_the_agents_summarizer_under_durable_execution(self) -> None:
        """The model's request is compacted by the run's own compaction step: the summary is its durable operation."""
        summarized: list[str] = []

        def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            request = messages[-1]
            assert isinstance(request, ModelRequest)
            summarized.append(str(request.parts[-1]))
            return ModelResponse(parts=[TextPart('the summary')])

        script = Script([ModelResponse(parts=[_compact(focus='the plan')]), ModelResponse(parts=[TextPart('done')])])
        agent = Agent(
            script.model(),
            name='requested',
            capabilities=[
                SummarizingCompaction(FunctionModel(summarize), keep_messages=2),
                CompactOnRequest(),
                RecordingDurability(),
            ],
        )

        result = await agent.run('continue', message_history=_history())

        assert len(summarized) == 1
        assert 'Give particular weight to: the plan' in summarized[0]
        assert [record.handler for record in result.compactions] == ['summarizing']
        durability = RecordingDurability.from_agent(agent)
        assert durability is not None
        assert [name for name, _ in durability.calls] == snapshot(
            [
                'requested__model.request',
                'requested__capability__summarizing_compaction.summarize',
                'requested__model.request',
            ]
        )

    def test_rejects_a_strategy(self) -> None:
        with pytest.raises(TypeError, match='`CompactOnRequest` no longer takes a `strategy`'):
            CompactOnRequest(SlidingWindowCompaction())  # pyright: ignore[reportCallIssue]
        with pytest.raises(TypeError, match='`CompactOnRequest` no longer takes a `strategy`'):
            CompactOnRequest(strategy=SlidingWindowCompaction())  # pyright: ignore[reportCallIssue]

    def test_another_positional_argument_is_not_taken_for_a_strategy(self) -> None:
        with pytest.raises(TypeError, match='positional argument') as raised:
            CompactOnRequest(30_000)  # pyright: ignore[reportCallIssue]
        assert 'strategy' not in str(raised.value)

    def test_rejects_non_positive_guards(self) -> None:
        with pytest.raises(ValueError, match='min_tokens must be positive'):
            CompactOnRequest(min_tokens=0)
        with pytest.raises(ValueError, match='max_per_run must be positive'):
            CompactOnRequest(max_per_run=0)


@pytest.mark.parametrize('tool_call_id', ['c1', None])
async def test_compact_context_call_no_response_holds_still_requests_compaction(tool_call_id: str | None) -> None:
    """A call a unit left to the run requests compaction even when no response in the history holds it.

    Not a VCR test: the hook is called on its own, with a history that holds no response.
    A unit test rather than a run: the hook is called on its own, so a context with no call ID can be passed to it.
    """
    requests = CompactionRequests()
    ctx = RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        tool_call_id=tool_call_id,
        _compaction_requests=requests,
    ).with_capability_state()

    async def handler(args: ValidatedToolArgs) -> str:
        requests.defer('c1', 'the plan')
        return SCHEDULED

    await CompactOnRequest[None]().wrap_tool_execute(
        ctx,
        call=_compact('c1'),
        tool_def=ToolDefinition(name='compact_context', tool_kind=ToolKind('compaction', 'compact_context')),
        args={},
        handler=handler,
    )

    assert requests.requested == RequestedCompaction(reason='model_requested', focus='the plan')


@pytest.mark.skipif(not logfire_import_successful(), reason='logfire not installed')
async def test_span_records_the_model_requested_reason(capfire: CaptureLogfire) -> None:
    script = Script([ModelResponse(parts=[_compact()]), ModelResponse(parts=[TextPart('done')])])
    agent = _agent(script, SlidingWindowCompaction(keep_messages=2), CompactOnRequest())
    agent.instrument = InstrumentationSettings()

    await agent.run('continue', message_history=_history())

    [span] = [s for s in capfire.exporter.exported_spans_as_dict() if s['name'] == 'compact_messages']
    attributes = span['attributes']
    assert attributes['compaction.strategy'] == 'sliding_window'
    assert attributes['compaction.handler'] == 'sliding_window'
    assert attributes['compaction.reason'] == 'model_requested'
    assert attributes['compaction.messages_before'] == 5

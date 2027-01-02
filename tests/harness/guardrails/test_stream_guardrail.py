"""Tests for the `StreamGuardrail` capability."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

import pytest
from inline_snapshot import snapshot
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel, field_validator

from pydantic_ai import Agent, AgentRunResultEvent, ModelResponseRejectedEvent, ModelRetry, NativeOutput
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, Instrumentation, ProcessEventStream
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    AgentStreamEvent,
    ModelMessage,
    ModelRequest,
    ModelRequestAttempt,
    ModelResponse,
    ModelResponseEndEvent,
    ModelResponseOrigin,
    ModelResponseStartEvent,
    NativeToolCallPart,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RetryFeedbackPart,
    RetryInfo,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaThinkingCalls,
    DeltaThinkingPart,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.output import OutputDataT
from pydantic_ai.realtime import RealtimeModel, RealtimeModelProfile, RealtimeModelSettings
from pydantic_ai.realtime.codec import RealtimeConnection
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness import GuardrailResult, OutputBlocked, StreamGuardrail
from pydantic_ai_harness.guardrails import StreamGuardrailPart
from tests.harness._recording_durability import RecordingDurability


async def _stream(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | DeltaToolCalls | DeltaThinkingCalls]:
    last = messages[-1]
    if isinstance(last, ModelRequest) and any(isinstance(part, ToolReturnPart) for part in last.parts):
        yield 'Sunny'
        return
    yield {0: DeltaThinkingPart(content='look ')}
    yield {0: DeltaThinkingPart(content='it up')}
    yield 'Call '
    yield 'SSN 123'
    yield {2: DeltaToolCall(name='weather', json_args='{"city": ', tool_call_id='call-1')}
    yield {2: DeltaToolCall(json_args='"Paris"}')}


def _agent(guardrail: StreamGuardrail[object]) -> Agent[object, str]:
    agent = Agent(FunctionModel(stream_function=_stream), capabilities=[guardrail])

    @agent.tool_plain
    def weather(city: str) -> str:
        return f'{city}: sunny'

    return agent


def _describe(event: AgentStreamEvent | AgentRunResultEvent[str]) -> str:
    if isinstance(event, PartStartEvent | PartEndEvent):
        part = event.part
        content = part.args if isinstance(part, ToolCallPart) else getattr(part, 'content', None)
        return f'{type(event).__name__} {event.index} {part.part_kind} {content!r}'
    if isinstance(event, PartDeltaEvent):
        return f'PartDeltaEvent {event.index}'
    return type(event).__name__


class _RealtimeModel(RealtimeModel):
    @property
    def model_name(self) -> str:
        return 'fake-realtime'  # pragma: no cover

    @property
    def system(self) -> str:
        return 'fake'  # pragma: no cover

    @property
    def profile(self) -> RealtimeModelProfile:
        return RealtimeModelProfile()

    @asynccontextmanager
    async def connect(
        self,
        *,
        messages: Sequence[ModelMessage],
        model_settings: RealtimeModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> AsyncGenerator[RealtimeConnection]:  # pragma: no cover
        raise NotImplementedError
        yield


async def _run_with_events(agent: Agent[None, OutputDataT]) -> tuple[list[AgentStreamEvent], list[ModelMessage]]:
    """The events a run's `event_stream_handler` received, and the run's messages."""
    events: list[AgentStreamEvent] = []

    async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
        events.extend([event async for event in stream])

    result = await agent.run('weather?', event_stream_handler=handler)
    return events, result.all_messages()


class _Forecast(BaseModel):
    summary: str

    @field_validator('summary')
    @classmethod
    def _no_ssn(cls, summary: str) -> str:
        if 'SSN' in summary:
            raise ValueError('contains an SSN')
        return summary


def _redact_ssn(part: StreamGuardrailPart) -> GuardrailResult:
    if isinstance(part, TextPart) and 'SSN' in part.content:
        return GuardrailResult.replace(replace(part, content='[redacted]'))
    return GuardrailResult.allow()


class TestStreamGuardrail:
    """`StreamGuardrail` driven through `Agent` runs and its event stream hook."""

    async def test_each_part_reaches_the_caller_only_after_the_guard_saw_it_complete(self):
        log: list[str] = []

        def guard(part: StreamGuardrailPart) -> bool:
            log.append(f'guard {part.part_kind}')
            return True

        async with _agent(StreamGuardrail(guard=guard)).run_stream_events('weather?') as events:
            async for event in events:
                log.append(_describe(event))

        assert log == snapshot(
            [
                'ModelResponseStartEvent',
                'guard thinking',
                "PartStartEvent 0 thinking 'look '",
                'PartDeltaEvent 0',
                "PartEndEvent 0 thinking 'look it up'",
                'guard text',
                "PartStartEvent 1 text 'Call '",
                'FinalResultEvent',
                'PartDeltaEvent 1',
                "PartEndEvent 1 text 'Call SSN 123'",
                'guard tool-call',
                'PartStartEvent 2 tool-call \'{"city": "Paris"}\'',
                'PartEndEvent 2 tool-call \'{"city": "Paris"}\'',
                'ModelResponseEndEvent',
                'FunctionToolCallEvent',
                'FunctionToolResultEvent',
                'ModelResponseStartEvent',
                'guard text',
                "PartStartEvent 0 text 'Sunny'",
                'FinalResultEvent',
                "PartEndEvent 0 text 'Sunny'",
                'ModelResponseEndEvent',
                'AgentRunResultEvent',
            ]
        )

    async def test_replace_swaps_the_part_and_drops_its_deltas(self):
        async with _agent(StreamGuardrail(guard=_redact_ssn)).run_stream_events('weather?') as events:
            described = [_describe(event) async for event in events]

        assert described == snapshot(
            [
                'ModelResponseStartEvent',
                "PartStartEvent 0 thinking 'look '",
                'PartDeltaEvent 0',
                "PartEndEvent 0 thinking 'look it up'",
                "PartStartEvent 1 text '[redacted]'",
                'FinalResultEvent',
                "PartEndEvent 1 text '[redacted]'",
                'PartStartEvent 2 tool-call \'{"city": "Paris"}\'',
                'PartEndEvent 2 tool-call \'{"city": "Paris"}\'',
                'ModelResponseEndEvent',
                'FunctionToolCallEvent',
                'FunctionToolResultEvent',
                'ModelResponseStartEvent',
                "PartStartEvent 0 text 'Sunny'",
                'FinalResultEvent',
                "PartEndEvent 0 text 'Sunny'",
                'ModelResponseEndEvent',
                'AgentRunResultEvent',
            ]
        )

    async def test_a_response_end_carries_the_parts_as_screened(self):
        """The response a `ModelResponseEndEvent` carries doesn't leak what the guard replaced."""
        async with _agent(StreamGuardrail(guard=_redact_ssn)).run_stream_events('weather?') as events:
            ends = [event async for event in events if isinstance(event, ModelResponseEndEvent)]

        assert [event.response.parts if event.response else None for event in ends] == snapshot(
            [
                [
                    ThinkingPart(content='look it up'),
                    TextPart(content='[redacted]'),
                    ToolCallPart(tool_name='weather', args='{"city": "Paris"}', tool_call_id='call-1'),
                ],
                [TextPart(content='Sunny')],
            ]
        )

    async def test_replace_leaves_the_run_output_unchanged(self):
        texts: list[str] = []

        async def handler(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
            async for event in events:
                if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                    texts.append(event.part.content)

        agent = Agent(TestModel(custom_output_text='leaks SSN here'), capabilities=[StreamGuardrail(guard=_redact_ssn)])
        result = await agent.run('hello', event_stream_handler=handler)

        assert texts == ['[redacted]']
        assert result.output == 'leaks SSN here'

    async def test_run_stream_raises_a_block_but_streams_text_a_replace_did_not_reach(self):
        blocking = Agent(TestModel(custom_output_text='hi'), capabilities=[StreamGuardrail(guard=lambda part: False)])
        with pytest.raises(OutputBlocked):
            async with blocking.run_stream('hello'):
                pass  # pragma: no cover

        redacting = Agent(
            TestModel(custom_output_text='leaks SSN here'), capabilities=[StreamGuardrail(guard=_redact_ssn)]
        )
        async with redacting.run_stream('hello') as result:
            assert [text async for text in result.stream_text(debounce_by=None)] == ['leaks SSN here']

    async def test_process_event_stream_sees_events_before_the_guard(self):
        texts: list[str] = []

        async def handler(ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
            async for event in events:
                if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                    texts.append(event.part.content)
                elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                    texts.append(event.delta.content_delta)

        agent = Agent(
            TestModel(custom_output_text='leaks SSN here'),
            capabilities=[ProcessEventStream(handler), StreamGuardrail(guard=_redact_ssn)],
        )
        await agent.run('hello')

        assert ''.join(texts) == 'leaks SSN here'

    async def test_block_raises_before_the_part_is_released(self):
        seen: list[AgentStreamEvent | AgentRunResultEvent[str]] = []

        def guard(part: StreamGuardrailPart) -> GuardrailResult:
            if isinstance(part, TextPart):
                return GuardrailResult.block('no SSNs')
            return GuardrailResult.allow()

        with pytest.raises(OutputBlocked, match='no SSNs'):
            async with _agent(StreamGuardrail(guard=guard)).run_stream_events('weather?') as events:
                async for event in events:
                    seen.append(event)

        assert [_describe(event) for event in seen] == snapshot(
            [
                'ModelResponseStartEvent',
                "PartStartEvent 0 thinking 'look '",
                'PartDeltaEvent 0',
                "PartEndEvent 0 thinking 'look it up'",
            ]
        )

    async def test_block_under_run_uses_the_default_message(self):
        agent = Agent(TestModel(custom_output_text='hi'), capabilities=[StreamGuardrail(guard=lambda part: False)])
        with pytest.raises(OutputBlocked, match=r'Streamed part blocked by stream guardrail\.'):
            await agent.run('hello')

    async def test_guard_chain_sees_the_replacement_and_run_context(self):
        seen: list[str] = []

        def check(ctx: RunContext[object], part: StreamGuardrailPart) -> bool:
            assert ctx.prompt == 'hello'
            assert isinstance(part, TextPart)
            seen.append(part.content)
            return True

        agent = Agent(
            TestModel(custom_output_text='leaks SSN here'), capabilities=[StreamGuardrail(guard=[_redact_ssn, check])]
        )
        await agent.run('hello')

        assert seen == ['[redacted]']

    @pytest.mark.parametrize('verdict', [GuardrailResult.retry('again'), GuardrailResult.approve()])
    async def test_retry_and_approve_are_refused(self, verdict: GuardrailResult):
        agent = Agent(TestModel(custom_output_text='hi'), capabilities=[StreamGuardrail(guard=lambda part: verdict)])
        with pytest.raises(UserError, match=f'cannot return GuardrailResult.{verdict.action}'):
            await agent.run('hello')

    @pytest.mark.parametrize('replacement', ['plain text', ThinkingPart(content='hi')])
    async def test_replacement_must_be_the_same_part_type(self, replacement: object):
        agent = Agent(
            TestModel(custom_output_text='hi'),
            capabilities=[StreamGuardrail(guard=lambda part: GuardrailResult.replace(replacement))],
        )
        with pytest.raises(UserError, match='must provide a TextPart to replace the streamed one; guard at position 0'):
            await agent.run('hello')

    def test_is_excluded_from_agent_specs(self):
        assert StreamGuardrail.get_serialization_name() is None

    def test_declares_outermost_inside_instrumentation(self):
        ordering = StreamGuardrail(guard=lambda part: True).get_ordering()
        assert ordering == CapabilityOrdering(position='outermost', wrapped_by=[Instrumentation])

    @pytest.mark.parametrize('include_content', [True, False])
    async def test_block_and_redaction_spans_gate_content(self, include_content: bool):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        ctx = RunContext(
            deps=None,
            model=TestModel(),
            usage=RunUsage(),
            tracer=provider.get_tracer('test'),
            trace_include_content=include_content,
        )

        def guard(part: StreamGuardrailPart) -> GuardrailResult:
            assert isinstance(part, TextPart)
            if part.content == 'secret':
                return GuardrailResult.replace(TextPart(content='[redacted]'))
            return GuardrailResult.block('no SSNs')

        async def events() -> AsyncIterator[AgentStreamEvent]:
            yield PartStartEvent(index=0, part=TextPart(content='secret'))
            yield PartEndEvent(index=0, part=TextPart(content='secret'))
            yield PartStartEvent(index=1, part=TextPart(content='SSN'))
            yield PartEndEvent(index=1, part=TextPart(content='SSN'))

        guardrail = StreamGuardrail(guard=guard)

        with pytest.raises(OutputBlocked):
            async for _ in guardrail.wrap_run_event_stream(ctx.attributed_to(guardrail), stream=events()):
                pass

        replacement = '{"content":"[redacted]","id":null,"provider_name":null,"provider_details":null,"citations":null,"part_kind":"text"}'
        content = {'pydantic_ai.guardrail.replacement': replacement} if include_content else {}
        message = {'pydantic_ai.guardrail.message': 'no SSNs'} if include_content else {}
        named = {'pydantic_ai.guardrail.guard': guard.__qualname__, 'pydantic_ai.guardrail.position': 0}
        assert [(span.name, dict(span.attributes or {})) for span in exporter.get_finished_spans()] == [
            (
                'guardrail redacted stream',
                {
                    'pydantic_ai.capability.namespace': 'guardrail',
                    'pydantic_ai.guardrail.direction': 'stream',
                    'pydantic_ai.guardrail.action': 'replace',
                    **content,
                },
            ),
            (
                'guardrail blocked stream',
                {
                    'pydantic_ai.capability.namespace': 'guardrail',
                    'pydantic_ai.guardrail.direction': 'stream',
                    'pydantic_ai.guardrail.action': 'block',
                    **named,
                    **message,
                },
            ),
        ]

    async def test_tool_call_args_streamed_after_another_part_started_are_screened(self):
        async def interleaved(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
            yield {0: DeltaToolCall(name='weather', json_args='{"city": ', tool_call_id='call-1')}
            yield {1: DeltaToolCall(name='weather', json_args='{"city": "Rome"}', tool_call_id='call-2')}
            yield {0: DeltaToolCall(json_args='"SSN 123"}')}

        screened: list[object] = []

        def guard(part: StreamGuardrailPart) -> GuardrailResult:
            assert isinstance(part, ToolCallPart)
            screened.append(part.args)
            return GuardrailResult.block('no SSNs') if 'SSN' in str(part.args) else GuardrailResult.allow()

        agent = Agent(FunctionModel(stream_function=interleaved), capabilities=[StreamGuardrail(guard=guard)])
        seen: list[AgentStreamEvent | AgentRunResultEvent[str]] = []
        with pytest.raises(OutputBlocked, match='no SSNs'):
            async with agent.run_stream_events('weather?') as events:
                async for event in events:
                    seen.append(event)

        # Only the response's start, which carries no content, reached the caller.
        assert [type(event).__name__ for event in seen] == ['ModelResponseStartEvent']
        assert screened == ['{"city": "SSN 123"}']

    async def test_a_closed_part_streamed_again_is_screened_again(self):
        async def events() -> AsyncIterator[AgentStreamEvent]:
            yield PartStartEvent(index=0, part=TextPart(content='Hi'))
            yield PartEndEvent(index=0, part=TextPart(content='Hi'))
            yield PartStartEvent(index=1, part=TextPart(content='second'))
            yield PartStartEvent(index=0, part=TextPart(content='Hi'))
            yield PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' SSN'))
            yield PartEndEvent(index=0, part=TextPart(content='Hi SSN'))
            yield PartEndEvent(index=1, part=TextPart(content='second'))

        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        guardrail = StreamGuardrail(guard=_redact_ssn)
        released = [
            event async for event in guardrail.wrap_run_event_stream(ctx.attributed_to(guardrail), stream=events())
        ]

        assert [_describe(event) for event in released] == snapshot(
            [
                "PartStartEvent 0 text 'Hi'",
                "PartEndEvent 0 text 'Hi'",
                "PartStartEvent 1 text 'second'",
                "PartStartEvent 0 text '[redacted]'",
                "PartEndEvent 0 text '[redacted]'",
                "PartEndEvent 1 text 'second'",
            ]
        )

    async def test_a_verdict_on_a_restarted_part_leaves_its_earlier_screened_events_alone(self):
        call = ToolCallPart(tool_name='weather', args='{"city": "Paris"}')

        async def events() -> AsyncIterator[AgentStreamEvent]:
            yield PartStartEvent(index=1, part=call)
            yield PartEndEvent(index=1, part=call)
            yield PartStartEvent(index=0, part=TextPart(content='fine'))
            yield PartEndEvent(index=0, part=TextPart(content='fine'))
            yield PartStartEvent(index=0, part=TextPart(content='abandoned'))
            yield PartStartEvent(index=0, part=TextPart(content='SSN'))
            yield PartEndEvent(index=0, part=TextPart(content='SSN'))

        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        guardrail = StreamGuardrail(guard=_redact_ssn)
        released = [
            event async for event in guardrail.wrap_run_event_stream(ctx.attributed_to(guardrail), stream=events())
        ]

        assert [_describe(event) for event in released] == snapshot(
            [
                'PartStartEvent 1 tool-call \'{"city": "Paris"}\'',
                'PartEndEvent 1 tool-call \'{"city": "Paris"}\'',
                "PartStartEvent 0 text 'fine'",
                "PartEndEvent 0 text 'fine'",
                "PartStartEvent 0 text '[redacted]'",
                "PartEndEvent 0 text '[redacted]'",
            ]
        )

    async def test_an_allowed_tool_call_is_released_as_its_screened_final_part(self):
        async def events() -> AsyncIterator[AgentStreamEvent]:
            yield PartStartEvent(index=0, part=ToolCallPart(tool_name='weather', args={'city': 'SSN 123'}))
            yield PartDeltaEvent(index=0, delta=ToolCallPartDelta(args_delta={'city': 'Paris'}))
            yield PartEndEvent(index=0, part=ToolCallPart(tool_name='weather', args={'city': 'Paris'}))

        def guard(part: StreamGuardrailPart) -> bool:
            return 'SSN' not in str(part)

        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        guardrail = StreamGuardrail(guard=guard)
        released = [
            event async for event in guardrail.wrap_run_event_stream(ctx.attributed_to(guardrail), stream=events())
        ]

        assert [_describe(event) for event in released] == snapshot(
            ["PartStartEvent 0 tool-call {'city': 'Paris'}", "PartEndEvent 0 tool-call {'city': 'Paris'}"]
        )

    async def test_refuses_durable_execution(self):
        agent = Agent(
            TestModel(custom_output_text='hi'),
            name='streamed',
            capabilities=[StreamGuardrail(guard=lambda part: True), RecordingDurability()],
        )
        with pytest.raises(UserError, match='StreamGuardrail cannot run under durable execution'):
            await agent.run('hello')

    async def test_refuses_a_realtime_session(self):
        agent = Agent(TestModel(), capabilities=[StreamGuardrail(guard=lambda part: True)])
        with pytest.raises(UserError, match='StreamGuardrail cannot run in a realtime session'):
            async with agent.realtime(_RealtimeModel()).session():
                pass  # pragma: no cover

    async def test_a_blocked_tool_call_span_names_the_tool(self):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), tracer=provider.get_tracer('test'))
        call = ToolCallPart(tool_name='weather', args='{"city": "Paris"}')

        async def events() -> AsyncIterator[AgentStreamEvent]:
            yield PartStartEvent(index=0, part=call)
            yield PartEndEvent(index=0, part=call)

        def refuse(part: StreamGuardrailPart) -> bool:
            return False

        guardrail = StreamGuardrail(guard=refuse)

        with pytest.raises(OutputBlocked):
            async for _ in guardrail.wrap_run_event_stream(ctx.attributed_to(guardrail), stream=events()):
                pass  # pragma: no cover

        assert [dict(span.attributes or {}) for span in exporter.get_finished_spans()] == [
            {
                'pydantic_ai.capability.namespace': 'guardrail',
                'pydantic_ai.guardrail.direction': 'stream',
                'pydantic_ai.guardrail.action': 'block',
                'pydantic_ai.guardrail.guard': refuse.__qualname__,
                'pydantic_ai.guardrail.position': 0,
                'gen_ai.tool.name': 'weather',
            }
        ]

    async def test_a_rejected_response_reaches_the_caller_without_its_screened_parts(self):
        """The guard's verdicts apply to the part events, so a rejected response's own parts could carry what it redacted.

        The `ModelResponseRejectedEvent` reporting the response leaves out its text, thinking and tool-call parts.
        """

        async def ssn_then_answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield 'Sunny' if len(messages) > 1 else 'SSN 123'

        agent = Agent(FunctionModel(stream_function=ssn_then_answer), capabilities=[StreamGuardrail(guard=_redact_ssn)])

        @agent.output_validator
        def leave_out_the_ssn(output: str) -> str:
            if 'SSN' in output:
                raise ModelRetry('Leave out the SSN.')
            return output

        events: list[AgentStreamEvent] = []

        async def handler(ctx: RunContext[object], stream: AsyncIterable[AgentStreamEvent]) -> None:
            events.extend([event async for event in stream])

        result = await agent.run('weather?', event_stream_handler=handler)

        assert result.output == 'Sunny'
        assert [_describe(event) for event in events] == snapshot(
            [
                'ModelResponseStartEvent',
                "PartStartEvent 0 text '[redacted]'",
                'FinalResultEvent',
                "PartEndEvent 0 text '[redacted]'",
                'ModelResponseEndEvent',
                'ModelResponseRejectedEvent',
                'ModelResponseStartEvent',
                "PartStartEvent 0 text 'Sunny'",
                'FinalResultEvent',
                "PartEndEvent 0 text 'Sunny'",
                'ModelResponseEndEvent',
            ]
        )
        rejected = [event for event in events if isinstance(event, ModelResponseRejectedEvent)]
        assert [event.response.parts for event in rejected] == [[]]
        assert 'SSN 123' not in repr(events)

    @pytest.mark.parametrize('output', ['text', 'native'])
    async def test_a_rejected_response_reaches_the_caller_without_feedback_quoting_it(self, output: str):
        """Retry feedback can quote the rejected response: a `ModelRetry` message, or a validation error's `input`.

        The `ModelResponseRejectedEvent` carries it with its `content` left empty, while the retry still sends the
        model the feedback in full.
        """
        if output == 'text':

            async def ssn_then_answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
                yield 'Sunny' if len(messages) > 1 else 'SSN 123'

            text_agent = Agent(
                FunctionModel(stream_function=ssn_then_answer), capabilities=[StreamGuardrail(guard=_redact_ssn)]
            )

            @text_agent.output_validator
            def quote_the_ssn(output: str) -> str:
                if 'SSN' in output:
                    raise ModelRetry(f'Leave out the SSN from {output!r}.')
                return output

            events, messages = await _run_with_events(text_agent)
        else:

            async def ssn_json_then_answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
                yield '{"summary": "Sunny"}' if len(messages) > 1 else '{"summary": "SSN 123"}'

            native_agent = Agent(
                FunctionModel(stream_function=ssn_json_then_answer),
                output_type=NativeOutput(_Forecast),
                capabilities=[StreamGuardrail(guard=_redact_ssn)],
            )
            events, messages = await _run_with_events(native_agent)

        rejected = [event for event in events if isinstance(event, ModelResponseRejectedEvent)]
        assert [event.response.parts for event in rejected] == [[]]
        assert [event.reason.content for event in rejected if isinstance(event.reason, RetryFeedbackPart)] == ['']
        assert 'SSN 123' not in repr(events)
        retry = next(
            part
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, RetryFeedbackPart)
        )
        assert 'SSN 123' in repr(retry.content)

    async def test_a_rejected_response_reaches_the_caller_without_its_provider_details(self):
        """Provider details can quote the response, like the token strings `openai_logprobs` streams with a Chat model.

        The `ModelResponseRejectedEvent` leaves them out with the parts; the history keeps the response as streamed.
        """
        response = ModelResponse(
            parts=[TextPart('SSN 123')], provider_details={'logprobs': [{'token': 'SSN', 'logprob': -0.1}]}
        )
        reason = RetryFeedbackPart(content='Leave out the SSN.', retry=RetryInfo(cause='model_retry'))

        async def events() -> AsyncIterator[AgentStreamEvent]:
            yield ModelResponseRejectedEvent(response=response, reason=reason, run_step=1, attempt=1)

        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        guardrail = StreamGuardrail(guard=_redact_ssn)
        released = [
            event async for event in guardrail.wrap_run_event_stream(ctx.attributed_to(guardrail), stream=events())
        ]

        assert [event.response for event in released if isinstance(event, ModelResponseRejectedEvent)] == [
            replace(response, parts=[], provider_details=None)
        ]
        assert 'SSN' not in repr(
            [event.response for event in released if isinstance(event, ModelResponseRejectedEvent)]
        )
        assert response.provider_details == {'logprobs': [{'token': 'SSN', 'logprob': -0.1}]}

    async def test_a_replaced_response_is_reported_with_its_attempt_as_is(self):
        """A response a capability replaced is rejected for a `ModelRequestAttempt`, which quotes none of its parts.

        Its parts are left out as for any rejected response, and the attempt passes unchanged.
        """
        attempt = ModelRequestAttempt(
            model_name='model',
            outcome='rejected',
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            duration=timedelta(seconds=1),
        )
        response = ModelResponse(parts=[TextPart('SSN 123')])

        async def events() -> AsyncIterator[AgentStreamEvent]:
            yield ModelResponseRejectedEvent(response=response, reason=attempt, run_step=1, attempt=1)

        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        guardrail = StreamGuardrail(guard=_redact_ssn)
        released = [
            event async for event in guardrail.wrap_run_event_stream(ctx.attributed_to(guardrail), stream=events())
        ]

        assert released == [
            ModelResponseRejectedEvent(response=replace(response, parts=[]), reason=attempt, run_step=1, attempt=1)
        ]

    async def test_other_parts_pass_through_unscreened(self):
        async def events() -> AsyncIterator[AgentStreamEvent]:
            yield PartStartEvent(index=0, part=NativeToolCallPart(tool_name='web_search'))

        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        guardrail = StreamGuardrail(guard=lambda part: False)
        released = [
            event async for event in guardrail.wrap_run_event_stream(ctx.attributed_to(guardrail), stream=events())
        ]

        assert [_describe(event) for event in released] == ['PartStartEvent 0 builtin-tool-call None']

    async def test_tool_call_replace_is_refused(self):
        def guard(part: StreamGuardrailPart) -> GuardrailResult:
            return GuardrailResult.replace(part)

        with pytest.raises(UserError, match=r'cannot return GuardrailResult.replace\(\) for a tool call'):
            async with _agent(StreamGuardrail(guard=guard)).run_stream_events('weather?') as events:
                async for _ in events:
                    pass

    @pytest.mark.parametrize(
        'stream',
        [
            pytest.param(
                [
                    PartStartEvent(index=0, part=TextPart(content='abandoned')),
                    PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' secret')),
                    PartStartEvent(index=0, part=TextPart(content='kept')),
                    PartEndEvent(index=0, part=TextPart(content='kept')),
                ],
                id='restarted-while-streaming',
            ),
            pytest.param(
                [
                    PartStartEvent(index=0, part=ToolCallPart(tool_name='weather', args='{"city": "SSN"}')),
                    PartEndEvent(index=0, part=ToolCallPart(tool_name='weather', args='{"city": "SSN"}')),
                    PartStartEvent(index=0, part=TextPart(content='kept')),
                    PartEndEvent(index=0, part=TextPart(content='kept')),
                ],
                id='restarted-while-held',
            ),
            pytest.param(
                [
                    PartStartEvent(index=0, part=TextPart(content='kept')),
                    PartEndEvent(index=0, part=TextPart(content='kept')),
                    PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=' secret')),
                    PartStartEvent(index=1, part=TextPart(content='never ends')),
                    PartDeltaEvent(index=1, delta=TextPartDelta(content_delta=' secret')),
                ],
                id='late-delta-and-incomplete-part',
            ),
        ],
    )
    async def test_unscreened_content_is_dropped(self, stream: list[AgentStreamEvent]):
        screened: list[str] = []

        def guard(part: StreamGuardrailPart) -> bool:
            screened.append(str(part))
            return True

        async def events() -> AsyncIterator[AgentStreamEvent]:
            for event in stream:
                yield event

        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        guardrail = StreamGuardrail(guard=guard)
        released = [
            event async for event in guardrail.wrap_run_event_stream(ctx.attributed_to(guardrail), stream=events())
        ]

        assert [_describe(event) for event in released] == [
            "PartStartEvent 0 text 'kept'",
            "PartEndEvent 0 text 'kept'",
        ]
        assert screened == [str(TextPart(content='kept'))]

    async def test_a_held_response_end_keeps_its_own_screened_parts(self):
        """An interrupted response's end, held behind its tool call, isn't rewritten with the next response's parts."""
        first = ModelResponseOrigin(run_id='run', run_step=1)
        second = ModelResponseOrigin(run_id='run', run_step=1, attempt=2)
        call = ToolCallPart(tool_name='weather', args='{"city": "Paris"}', tool_call_id='call-1')
        before = TextPart(content='first')
        text = TextPart(content='replacement')
        stream: list[AgentStreamEvent] = [
            ModelResponseStartEvent(origin=first, model_name='a', provider_name=None),
            PartStartEvent(index=0, part=before),
            PartEndEvent(index=0, part=before),
            PartStartEvent(index=1, part=call),
            PartEndEvent(index=1, part=call),
            ModelResponseEndEvent(origin=first, status='interrupted', response=ModelResponse(parts=[before, call])),
            ModelResponseStartEvent(origin=second, model_name='b', provider_name=None, replaces=first.response_id),
            PartStartEvent(index=0, part=text),
            PartEndEvent(index=0, part=text),
            ModelResponseEndEvent(origin=second, status='complete', response=ModelResponse(parts=[text])),
        ]

        async def events() -> AsyncIterator[AgentStreamEvent]:
            for event in stream:
                yield event

        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        guardrail = StreamGuardrail(guard=lambda part: GuardrailResult.allow())
        released = [event async for event in guardrail.wrap_run_event_stream(ctx, stream=events())]

        ends = [event for event in released if isinstance(event, ModelResponseEndEvent)]
        assert [(end.status, end.response.parts if end.response else None) for end in ends] == snapshot(
            [
                (
                    'interrupted',
                    [
                        TextPart(content='first'),
                        ToolCallPart(tool_name='weather', args='{"city": "Paris"}', tool_call_id='call-1'),
                    ],
                ),
                ('complete', [TextPart(content='replacement')]),
            ]
        )

    async def test_a_failed_response_end_keeps_only_the_error_type(self):
        """A parts-manager error names the part it couldn't apply a delta to, which the guard may never release."""
        origin = ModelResponseOrigin(run_id='run', run_step=1)
        error = "UnexpectedModelBehavior: Cannot apply a text delta to existing_part=ToolCallPart(args='SSN 123')"

        async def events() -> AsyncIterator[AgentStreamEvent]:
            yield ModelResponseStartEvent(origin=origin, model_name='a', provider_name=None)
            yield ModelResponseEndEvent(origin=origin, status='failed', response=ModelResponse(parts=[]), error=error)

        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        guardrail = StreamGuardrail(guard=_redact_ssn)
        released = [event async for event in guardrail.wrap_run_event_stream(ctx, stream=events())]
        end = released[-1]
        assert isinstance(end, ModelResponseEndEvent)
        assert end.error == 'UnexpectedModelBehavior'

    async def test_a_response_end_keeps_only_the_error_types_of_its_failed_attempts(self):
        """A failed attempt's error quotes what its message names, like a part the guard never released."""
        origin = ModelResponseOrigin(run_id='run', run_step=1)
        attempts = [
            ModelRequestAttempt(
                model_name='a',
                outcome='error',
                error="UnexpectedModelBehavior: Cannot apply a text delta to existing_part=ToolCallPart(args='SSN 123')",
                timestamp=datetime(2026, 1, 1, tzinfo=UTC),
                duration=timedelta(seconds=1),
            ),
            ModelRequestAttempt(
                model_name='b',
                outcome='rejected',
                timestamp=datetime(2026, 1, 1, tzinfo=UTC),
                duration=timedelta(seconds=1),
            ),
        ]
        response = ModelResponse(parts=[TextPart('fine')], failed_attempts=attempts)

        async def events() -> AsyncIterator[AgentStreamEvent]:
            yield ModelResponseStartEvent(origin=origin, model_name='b', provider_name=None)
            yield PartStartEvent(index=0, part=response.parts[0])
            yield PartEndEvent(index=0, part=response.parts[0])
            yield ModelResponseEndEvent(origin=origin, status='complete', response=response)

        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        guardrail = StreamGuardrail(guard=_redact_ssn)
        released = [event async for event in guardrail.wrap_run_event_stream(ctx, stream=events())]
        end = released[-1]
        assert isinstance(end, ModelResponseEndEvent) and end.response is not None
        assert [(attempt.error, attempt.outcome) for attempt in end.response.failed_attempts or []] == [
            ('UnexpectedModelBehavior', 'error'),
            (None, 'rejected'),
        ]

    async def test_every_response_end_loses_its_digest(self):
        """A digest covers the history as sent, earlier runs' included, so every end the guard releases loses it.

        That holds for a response the guard left alone too: its digest covers an earlier redacted part, of this run or
        of one the run continues from, which the guard can't know about.
        """
        first = ModelResponseOrigin(run_id='run', run_step=1)
        second = ModelResponseOrigin(run_id='run', run_step=2)
        secret = TextPart(content='SSN 123')
        kept = TextPart(content='fine')

        async def events() -> AsyncIterator[AgentStreamEvent]:
            for origin, part, digest in ((first, secret, 'first'), (second, kept, 'second')):
                yield ModelResponseStartEvent(origin=origin, model_name='a', provider_name=None)
                yield PartStartEvent(index=0, part=part)
                yield PartEndEvent(index=0, part=part)
                yield ModelResponseEndEvent(
                    origin=origin, status='complete', response=ModelResponse(parts=[part], history_digest=digest)
                )

        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        guardrail = StreamGuardrail(guard=_redact_ssn)
        released = [
            event async for event in guardrail.wrap_run_event_stream(ctx.attributed_to(guardrail), stream=events())
        ]
        digests = [
            event.response.history_digest
            for event in released
            if isinstance(event, ModelResponseEndEvent) and event.response is not None
        ]
        assert digests == [None, None]

        # A run that continues from a history the guard redacted starts with nothing redacted of its own.
        async def unredacted() -> AsyncIterator[AgentStreamEvent]:
            yield ModelResponseStartEvent(origin=first, model_name='a', provider_name=None)
            yield PartStartEvent(index=0, part=kept)
            yield PartEndEvent(index=0, part=kept)
            yield ModelResponseEndEvent(
                origin=first, status='complete', response=ModelResponse(parts=[kept], history_digest='first')
            )

        [end] = [
            event
            async for event in guardrail.wrap_run_event_stream(ctx.attributed_to(guardrail), stream=unredacted())
            if isinstance(event, ModelResponseEndEvent)
        ]
        assert end.response is not None and end.response.history_digest is None

    async def test_the_redaction_outlasts_the_tool_round_trip_that_follows_it(self):
        """Each model request streams as its own node, but the history still holds what the guard redacted.

        So the digest the next request's end event carries, which covers it, goes too.
        """

        @dataclass
        class Digest(AbstractCapability[object]):
            async def wrap_run_event_stream(
                self, ctx: RunContext[object], *, stream: AsyncIterable[AgentStreamEvent]
            ) -> AsyncIterable[AgentStreamEvent]:
                async for event in stream:
                    if isinstance(event, ModelResponseEndEvent) and event.response is not None:
                        event = replace(event, response=replace(event.response, history_digest='digest'))
                    yield event

        async def ssn_then_tool_then_answer(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | DeltaToolCalls]:
            if len(messages) == 1:
                yield 'SSN 123'
                yield {1: DeltaToolCall(name='weather', json_args='{}', tool_call_id='call-1')}
            else:
                yield 'Sunny'

        agent = Agent(
            FunctionModel(stream_function=ssn_then_tool_then_answer),
            capabilities=[StreamGuardrail(guard=_redact_ssn), Digest()],
        )

        @agent.tool_plain
        def weather() -> str:
            return 'sunny'

        digests: list[str | None] = []
        async with agent.run_stream_events('weather?') as events:
            async for event in events:
                if isinstance(event, ModelResponseEndEvent) and event.response is not None:
                    digests.append(event.response.history_digest)

        assert digests == [None, None]

    async def test_a_superseded_response_end_passes_through_without_a_response(self):
        """A `'superseded'` end carries no response, so there are no parts to screen."""
        origin = ModelResponseOrigin(run_id='run', run_step=1)
        superseded = ModelResponseEndEvent(origin=origin, status='superseded', response=None)

        async def events() -> AsyncIterator[AgentStreamEvent]:
            yield superseded

        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        guardrail = StreamGuardrail(guard=_redact_ssn)
        released = [event async for event in guardrail.wrap_run_event_stream(ctx, stream=events())]

        assert released == [superseded]

    async def test_a_redacted_response_end_drops_what_can_quote_the_original_parts(self):
        """A copy with a part replaced keeps neither the digest of the parts as sent nor the provider details.

        The digest would let a reader check a guess at what was redacted, and provider details can quote the parts,
        like the logprobs of an OpenAI Chat model. An end the guard leaves alone loses its digest too, as it covers
        earlier responses the guard may have redacted, but keeps its provider details.
        """
        origin = ModelResponseOrigin(run_id='run', run_step=1)
        secret = TextPart(content='SSN 123')
        kept = TextPart(content='fine')
        details = {'logprobs': [{'token': 'SSN'}]}

        async def events(response: ModelResponse) -> AsyncIterator[AgentStreamEvent]:
            yield ModelResponseStartEvent(origin=origin, model_name='a', provider_name=None)
            for index, part in enumerate(response.parts):
                yield PartStartEvent(index=index, part=part)
                yield PartEndEvent(index=index, part=part)
            yield ModelResponseEndEvent(origin=origin, status='complete', response=response)

        async def screened_end(response: ModelResponse) -> ModelResponse:
            ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
            guardrail = StreamGuardrail(guard=_redact_ssn)
            released = [
                event
                async for event in guardrail.wrap_run_event_stream(
                    ctx.attributed_to(guardrail), stream=events(response)
                )
            ]
            end = released[-1]
            assert isinstance(end, ModelResponseEndEvent) and end.response is not None
            return end.response

        redacted = await screened_end(ModelResponse(parts=[secret], history_digest='digest', provider_details=details))
        assert (redacted.history_digest, redacted.provider_details) == (None, None)
        untouched = await screened_end(ModelResponse(parts=[kept], history_digest='digest', provider_details=details))
        assert (untouched.history_digest, untouched.provider_details) == (None, details)

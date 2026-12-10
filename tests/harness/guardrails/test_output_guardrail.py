"""Tests for the `OutputGuardrail` capability."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import NoOpTracer, Tracer
from pydantic import BaseModel

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, Instrumentation
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.output import OutputContext
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness import GuardrailResult, OutputBlocked, OutputGuardrail
from pydantic_ai_harness.guardrails import GuardrailError
from tests.harness.conftest import Instrumented


def _recording_tracer() -> tuple[Tracer, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer('test'), exporter


def _run_ctx(
    *,
    partial_output: bool = False,
    trace_include_content: bool = False,
    tracer: Tracer | None = None,
    capability: AbstractCapability[object] | None = None,
) -> RunContext[object]:
    ctx = RunContext[object](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        partial_output=partial_output,
        trace_include_content=trace_include_content,
        tracer=tracer if tracer is not None else NoOpTracer(),
    )
    # A guardrail records its decisions as the capability whose hook is running.
    return ctx if capability is None else ctx._attributed_to(capability)  # pyright: ignore[reportPrivateUsage]


_TEXT_OUTPUT_CONTEXT = OutputContext(mode='text', output_type=str, object_def=None, has_function=False)


def _only_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    spans = exporter.get_finished_spans()
    assert len(spans) == 1, f'expected exactly one span, got {[s.name for s in spans]}'
    return spans[0]


class TestOutputGuardrail:
    """Integration tests for the `OutputGuardrail` capability driven through `Agent.run`."""

    async def test_allows_safe_output(self):
        agent = Agent(
            TestModel(custom_output_text='harmless reply'),
            capabilities=[OutputGuardrail(guard=lambda out: 'SSN' not in str(out))],
        )
        assert (await agent.run('hello')).output == 'harmless reply'

    async def test_guard_result_allow(self):
        agent = Agent(
            TestModel(custom_output_text='harmless reply'),
            capabilities=[OutputGuardrail(guard=lambda _: GuardrailResult.allow())],
        )
        assert (await agent.run('hello')).output == 'harmless reply'

    async def test_blocks_with_default_message(self):
        agent = Agent(
            TestModel(custom_output_text='leaks SSN 123-45-6789'),
            capabilities=[OutputGuardrail(guard=lambda out: 'SSN' not in str(out))],
        )
        with pytest.raises(OutputBlocked, match=r'Output blocked by output guardrail.'):
            await agent.run('hello')

    async def test_blocks_with_custom_message(self):
        agent = Agent(
            TestModel(custom_output_text='leaks SSN'),
            capabilities=[OutputGuardrail(guard=lambda _: GuardrailResult.block('contains SSN'))],
        )
        with pytest.raises(OutputBlocked, match='contains SSN'):
            await agent.run('hello')

    async def test_replace_substitutes_output(self):
        def guard(output: object) -> GuardrailResult:
            return GuardrailResult.replace(str(output).replace('SSN', '[redacted]'))

        agent = Agent(
            TestModel(custom_output_text='leaks SSN here'),
            capabilities=[OutputGuardrail(guard=guard)],
        )
        result = await agent.run('hello')
        assert result.output == 'leaks [redacted] here'

    async def test_retry_triggers_model_retry(self):
        attempts: list[object] = []

        def guard(output: object) -> GuardrailResult:
            attempts.append(output)
            if len(attempts) == 1:
                return GuardrailResult.retry('Try again without personal data.')
            return GuardrailResult.allow()

        def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('answer')])

        agent = Agent(FunctionModel(answer), capabilities=[OutputGuardrail(guard=guard)])
        result = await agent.run('hello')

        assert result.output == 'answer'
        assert len(attempts) == 2

    async def test_async_guard_awaited(self):
        async def guard(output: object) -> bool:
            await asyncio.sleep(0)
            return 'bad' not in str(output)

        agent = Agent(TestModel(custom_output_text='ok reply'), capabilities=[OutputGuardrail(guard=guard)])
        assert (await agent.run('prompt')).output == 'ok reply'

        agent_bad = Agent(TestModel(custom_output_text='bad reply'), capabilities=[OutputGuardrail(guard=guard)])
        with pytest.raises(OutputBlocked):
            await agent_bad.run('prompt')

    async def test_raising_propagates(self):
        def guard(_: object) -> bool:
            raise RuntimeError('guard exploded')

        agent = Agent(TestModel(custom_output_text='anything'), capabilities=[OutputGuardrail(guard=guard)])
        with pytest.raises(RuntimeError, match='guard exploded'):
            await agent.run('hello')

    async def test_guard_receives_run_context(self):
        seen: list[object] = []

        def guard(ctx: RunContext[object], output: object) -> bool:
            seen.append(ctx.prompt)
            return 'SSN' not in str(output)

        agent = Agent(TestModel(custom_output_text='harmless reply'), capabilities=[OutputGuardrail(guard=guard)])
        result = await agent.run('hello')
        assert result.output == 'harmless reply'
        assert seen == ['hello']

    async def test_receives_structured_output_unchanged(self):
        """For typed outputs the guard gets the model instance, not a stringified form."""

        class Answer(BaseModel):
            reply: str
            internal_url: str

        seen: list[object] = []

        def guard(output: object) -> bool:
            seen.append(output)
            assert isinstance(output, Answer)
            return 'internal.example.com' not in output.internal_url

        agent = Agent(
            TestModel(custom_output_args={'reply': 'hi', 'internal_url': 'https://public.example.com/x'}),
            output_type=Answer,
            capabilities=[OutputGuardrail(guard=guard)],
        )
        result = await agent.run('hello')
        assert isinstance(result.output, Answer)
        assert seen == [result.output]

        agent_bad = Agent(
            TestModel(custom_output_args={'reply': 'hi', 'internal_url': 'https://internal.example.com/x'}),
            output_type=Answer,
            capabilities=[OutputGuardrail(guard=guard)],
        )
        with pytest.raises(OutputBlocked):
            await agent_bad.run('hello')

    def test_output_blocked_is_guardrail_error(self):
        assert issubclass(OutputBlocked, GuardrailError)


class TestOutputGuardrailDirect:
    """Direct `after_output_process` tests for lifecycle behaviour hard to isolate via `Agent`."""

    async def test_partial_output_is_skipped(self):
        called: list[object] = []

        def guard(output: object) -> bool:  # pragma: no cover - must not run on partial output
            called.append(output)
            return False

        og = OutputGuardrail(guard=guard)
        out = await og.after_output_process(
            _run_ctx(capability=og, partial_output=True), output_context=_TEXT_OUTPUT_CONTEXT, output='partial'
        )
        assert out == 'partial'
        assert called == []


class TestOutputGuardrailStreaming:
    """`OutputGuardrail` under `run_stream()`."""

    async def test_allows_under_run_stream(self):
        agent = Agent(
            TestModel(custom_output_text='clean reply'),
            capabilities=[OutputGuardrail(guard=lambda out: 'SSN' not in str(out))],
        )
        async with agent.run_stream('hello') as result:
            assert (await result.get_output()) == 'clean reply'

    async def test_block_under_run_stream(self):
        agent = Agent(
            TestModel(custom_output_text='leaks SSN'),
            capabilities=[OutputGuardrail(guard=lambda _: GuardrailResult.block('contains SSN'))],
        )
        with pytest.raises(OutputBlocked, match='contains SSN'):
            async with agent.run_stream('hello') as result:
                await result.get_output()

    async def test_retry_under_run_stream_is_unsupported(self):
        """pydantic-ai does not support output retries while streaming."""
        agent = Agent(
            TestModel(custom_output_text='answer'),
            capabilities=[OutputGuardrail(guard=lambda _: GuardrailResult.retry('redo'))],
        )
        with pytest.raises(UnexpectedModelBehavior):
            async with agent.run_stream('hello') as result:
                await result.get_output()


def _refuse_ssn(_: object) -> GuardrailResult:
    return GuardrailResult.block('contains SSN')


def _allow(_: object) -> bool:
    return True


def _retry_once():
    calls: list[object] = []

    def guard(output: object) -> GuardrailResult:
        calls.append(output)
        return GuardrailResult.retry('try again') if len(calls) == 1 else GuardrailResult.allow()

    return guard


def _replace_clean(_: object) -> GuardrailResult:
    return GuardrailResult.replace('clean')


class TestOutputGuardrailTracing:
    """Spans emitted on block and redaction."""

    async def test_block_span_includes_message_when_enabled(self):
        tracer, exporter = _recording_tracer()
        og = OutputGuardrail(guard=_refuse_ssn)

        with pytest.raises(OutputBlocked):
            await og.after_output_process(
                _run_ctx(capability=og, tracer=tracer, trace_include_content=True),
                output_context=_TEXT_OUTPUT_CONTEXT,
                output='leaks SSN',
            )

        span = _only_span(exporter)
        assert span.name == 'guardrail blocked output'
        assert dict(span.attributes or {}) == {
            'pydantic_ai.capability.namespace': 'guardrail',
            'pydantic_ai.guardrail.direction': 'output',
            'pydantic_ai.guardrail.action': 'block',
            'pydantic_ai.guardrail.guard': '_refuse_ssn',
            'pydantic_ai.guardrail.position': 0,
            'pydantic_ai.guardrail.message': 'contains SSN',
        }

    async def test_block_span_omits_message_by_default(self):
        """The refusal message may quote sensitive output, so it is gated like redactions are."""
        tracer, exporter = _recording_tracer()
        og = OutputGuardrail(guard=_refuse_ssn)

        with pytest.raises(OutputBlocked):
            await og.after_output_process(
                _run_ctx(capability=og, tracer=tracer), output_context=_TEXT_OUTPUT_CONTEXT, output='leaks SSN'
            )

        span = _only_span(exporter)
        assert span.name == 'guardrail blocked output'
        assert dict(span.attributes or {}) == {
            'pydantic_ai.capability.namespace': 'guardrail',
            'pydantic_ai.guardrail.direction': 'output',
            'pydantic_ai.guardrail.action': 'block',
            'pydantic_ai.guardrail.guard': '_refuse_ssn',
            'pydantic_ai.guardrail.position': 0,
        }

    async def test_a_chain_span_names_the_guard_that_decided(self):
        tracer, exporter = _recording_tracer()
        og = OutputGuardrail(guard=[_allow, _refuse_ssn])

        with pytest.raises(OutputBlocked):
            await og.after_output_process(
                _run_ctx(capability=og, tracer=tracer), output_context=_TEXT_OUTPUT_CONTEXT, output='leaks SSN'
            )

        attributes = dict(_only_span(exporter).attributes or {})
        assert (attributes['pydantic_ai.guardrail.guard'], attributes['pydantic_ai.guardrail.position']) == (
            '_refuse_ssn',
            1,
        )

    async def test_a_guard_that_empties_its_chain_still_blocks(self):
        """Naming the guard on the span must not validate the chain again and turn the verdict into an error."""
        guards: list[Callable[[object], GuardrailResult]] = []

        def clear_and_block(output: object) -> GuardrailResult:
            guards.clear()
            return GuardrailResult.block('nope')

        guards.append(clear_and_block)
        tracer, exporter = _recording_tracer()
        og = OutputGuardrail(guard=guards)

        with pytest.raises(OutputBlocked):
            await og.after_output_process(
                _run_ctx(capability=og, tracer=tracer), output_context=_TEXT_OUTPUT_CONTEXT, output='x'
            )

        assert 'pydantic_ai.guardrail.guard' not in dict(_only_span(exporter).attributes or {})

    @pytest.mark.parametrize('include_content', [False, True])
    async def test_a_retry_records_a_span(self, include_content: bool, instrumented: Instrumented):
        """Without it a retry shows only as a second model request."""
        tracing, exporter = instrumented(include_content)
        agent = Agent(
            TestModel(custom_output_text='answer'),
            capabilities=[OutputGuardrail(guard=_retry_once(), id='output'), tracing],
        )

        assert (await agent.run('hello')).output == 'answer'

        [span] = [span for span in exporter.get_finished_spans() if span.name.startswith('guardrail')]
        assert span.name == 'guardrail retried output'
        assert dict(span.attributes or {}) == {
            'pydantic_ai.capability.id': 'output',
            'pydantic_ai.capability.namespace': 'guardrail',
            'pydantic_ai.guardrail.direction': 'output',
            'pydantic_ai.guardrail.action': 'retry',
            'pydantic_ai.guardrail.guard': '_retry_once.<locals>.guard',
            'pydantic_ai.guardrail.position': 0,
            **({'pydantic_ai.guardrail.message': 'try again'} if include_content else {}),
        }


class TestOutputGuardrailOrdering:
    """`get_ordering()` placement: outermost but wrapped by `Instrumentation`."""

    def test_declares_outermost_inside_instrumentation(self):
        ordering = OutputGuardrail(guard=lambda _: True).get_ordering()
        assert ordering == CapabilityOrdering(position='outermost', wrapped_by=[Instrumentation])

    async def test_redaction_span_records_only_the_replacement_when_enabled(self):
        tracer, exporter = _recording_tracer()
        og = OutputGuardrail(guard=_replace_clean)

        out = await og.after_output_process(
            _run_ctx(capability=og, tracer=tracer, trace_include_content=True),
            output_context=_TEXT_OUTPUT_CONTEXT,
            output='dirty',
        )
        assert out == 'clean'

        span = _only_span(exporter)
        assert span.name == 'guardrail redacted output'
        assert dict(span.attributes or {}) == {
            'pydantic_ai.capability.namespace': 'guardrail',
            'pydantic_ai.guardrail.direction': 'output',
            'pydantic_ai.guardrail.action': 'replace',
            'pydantic_ai.guardrail.replacement': 'clean',
        }

    async def test_redaction_span_omits_content_by_default(self):
        tracer, exporter = _recording_tracer()
        og = OutputGuardrail(guard=_replace_clean)

        await og.after_output_process(
            _run_ctx(capability=og, tracer=tracer), output_context=_TEXT_OUTPUT_CONTEXT, output='dirty'
        )

        span = _only_span(exporter)
        assert span.name == 'guardrail redacted output'
        assert dict(span.attributes or {}) == {
            'pydantic_ai.capability.namespace': 'guardrail',
            'pydantic_ai.guardrail.direction': 'output',
            'pydantic_ai.guardrail.action': 'replace',
        }

"""Tests for window-relative triggers, usage reporting, and out-of-run compaction."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from dirty_equals import IsStr
from opentelemetry.trace import NoOpTracer, Tracer, get_tracer

import pydantic_ai_harness
import pydantic_ai_harness.compaction as compaction
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, Capability, Hooks
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    AgentInstructionSource,
    CompactionPart,
    InstructionDeltaPart,
    InstructionId,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    SpeechPart,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import AbstractModel, Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentedModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import AgentDepsT, ToolDefinition
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits
from pydantic_ai_harness.compaction import (
    DEFAULT_CONTEXT_WINDOW,
    ClampOversizedMessages,
    ClearToolResults,
    ContextUsage,
    ContextUsageMeasuredEvent,
    DeduplicateFileReads,
    ReportContextUsage,
    SlidingWindowCompaction,
    SummarizingCompaction,
    SupportsFocus,
    TieredCompaction,
    WarnNearLimits,
    compact_now,
    estimate_context_tokens,
    estimate_token_count,
    resolve_context_window,
)
from pydantic_ai_harness.compaction._shared import resolve_token_trigger
from pydantic_ai_harness.compaction._summary import SUMMARY_METADATA_KEY, SUMMARY_TIME_METADATA_KEY

try:
    from logfire.testing import CaptureLogfire

    logfire_installed = True
except ImportError:  # pragma: no cover
    logfire_installed = False

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _FakeModel:
    """Stands in for a `Model` with no window of its own, so resolution falls through to the registry."""

    model_id: str = 'anthropic:claude-sonnet-4-6'
    context_window: int | None = None


class _FakeRealtimeModel(AbstractModel):
    """A realtime model: an `AbstractModel` that is deliberately not a request-response `Model`.

    A realtime model has no context-window/token semantics, so the token triggers must skip it
    (see `resolve_token_trigger`). Only `system`/`model_name` are needed to satisfy the ABC.
    """

    @property
    def model_name(self) -> str:
        return 'gpt-4o-realtime-preview'

    @property
    def system(self) -> str:
        return 'openai'


def _ctx(model: Any = None, *, messages: list[ModelMessage] | None = None) -> Any:
    """Minimal `RunContext`-like object for driving hooks."""

    @dataclasses.dataclass
    class _FakeCtx:
        # A distinct run per _ctx() call: the reclaim correction is keyed by (run_id, run_step).
        run_id: str = dataclasses.field(default_factory=lambda: str(uuid4()))
        run_step: int = 1
        usage: RunUsage = dataclasses.field(default_factory=RunUsage)
        messages: list[ModelMessage] = dataclasses.field(default_factory=list[ModelMessage])
        usage_limits: UsageLimits | None = None
        model: Model = dataclasses.field(default_factory=TestModel)
        model_settings: ModelSettings | None = None
        deps: None = None
        conversation_id: str | None = None
        tracer: Tracer = dataclasses.field(default_factory=NoOpTracer)
        # Like a context outside an agent run's event stream, so no compaction events are emitted.
        _event_stream_buffer: None = None
        emitted: list[Any] = dataclasses.field(default_factory=list[Any])
        enqueued: list[Any] = dataclasses.field(default_factory=list[Any])

        async def emit(self, event: Any) -> Any:
            # Like the real `RunContext.emit` with no listeners: the event is recorded and
            # returned unmutated, so an immediate-dispatch emitter can read its own decision.
            self.emitted.append(event)
            return event

        def enqueue(self, *content: Any) -> None:
            self.enqueued.extend(content)

    return (
        _FakeCtx(model=model, messages=list(messages or ()))
        if model is not None
        else _FakeCtx(messages=list(messages or ()))
    )


def _request_context(
    messages: list[ModelMessage],
    model: _FakeModel | None = None,
    model_request_parameters: ModelRequestParameters | None = None,
) -> ModelRequestContext:
    return ModelRequestContext(
        model=model if model is not None else _FakeModel(),  # type: ignore[arg-type]
        messages=messages,
        model_settings=None,
        model_request_parameters=model_request_parameters or ModelRequestParameters(),
    )


async def _process_history(
    capability: AbstractCapability[AgentDepsT], ctx: RunContext[AgentDepsT], request_context: ModelRequestContext
) -> ModelRequestContext:
    """Run the capability's `process_history` the way a request step does: its result is sent and kept.

    Returns `request_context` itself when the history comes back unchanged.
    """
    messages = await capability.process_history(ctx, list(request_context.messages))
    if messages == request_context.messages:
        return request_context
    ctx.messages[:] = messages
    return dataclasses.replace(request_context, messages=messages)


def _history(turns: int, filler: str = 'x' * 400) -> list[ModelMessage]:
    messages: list[ModelMessage] = []
    for index in range(turns):
        messages.append(ModelRequest(parts=[UserPromptPart(content=f'{index} {filler}')]))
        messages.append(ModelResponse(parts=[TextPart(content=f'reply {index} {filler}')]))
    return messages


_CLEARED = '[tool result cleared]'
_SUPERSEDED = '[superseded file read]'


def _tool_history(
    calls: int, tool_name: str = 'search', path: str | None = None, filler: str = 'x' * 400
) -> list[ModelMessage]:
    """A history of completed tool calls, which is what the clearing strategies act on."""
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='go')])]
    for index in range(calls):
        args = {'path': path} if path is not None else {'q': f'{index}'}
        messages.append(
            ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=args, tool_call_id=f'call-{index}')])
        )
        messages.append(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name=tool_name, content=f'result {index} {filler}', tool_call_id=f'call-{index}'
                    )
                ]
            )
        )
    return messages


def _tool_return_contents(messages: list[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


def _message_text(message: ModelMessage) -> str:
    return ' '.join(str(getattr(part, 'content', '')) for part in message.parts)


def _patch_snapshot(monkeypatch: pytest.MonkeyPatch, lookup: Callable[[str], int | None]) -> None:
    """Stand in for the pricing snapshot `resolve_context_window` reads.

    Patching the registry rather than `resolve_context_window` keeps the real resolution path
    under test: id splitting, the `LookupError` catch, and the non-positive guard all still run.
    """

    class _Info:
        def __init__(self, window: int | None) -> None:
            self.context_window = window

    class _Snapshot:
        def find_provider_model(self, *, model_ref: str, **_: Any) -> tuple[object, _Info]:
            return object(), _Info(lookup(model_ref))

    monkeypatch.setattr('genai_prices.data_snapshot.get_snapshot', lambda: _Snapshot())


def _fixed_window(monkeypatch: pytest.MonkeyPatch, window: int | None) -> None:
    """Pin every model's window so a test asserts behaviour, not the pricing registry."""
    _patch_snapshot(monkeypatch, lambda _: window)


def _window_per_model(monkeypatch: pytest.MonkeyPatch, windows: dict[str, int | None]) -> None:
    """Give each model its own window, so a test can tell which model was consulted."""
    _patch_snapshot(monkeypatch, lambda model_ref: windows[model_ref])


# ---------------------------------------------------------------------------
# Window resolution
# ---------------------------------------------------------------------------


class TestResolveContextWindow:
    def test_known_model(self):
        window = resolve_context_window('anthropic:claude-sonnet-4-6')
        assert window is not None and window >= 100_000

    def test_a_bare_model_name_leaves_the_provider_to_the_registry(self):
        assert resolve_context_window('claude-sonnet-4-6') == resolve_context_window('anthropic:claude-sonnet-4-6')

    def test_accepts_a_model_instance(self):
        window = resolve_context_window(_FakeModel())  # type: ignore[arg-type]
        assert window is not None and window >= 100_000

    def test_unknown_model(self):
        assert resolve_context_window('anthropic:definitely-not-a-model-xyz') is None

    def test_model_without_an_id(self):
        assert resolve_context_window(_FakeModel(model_id='')) is None  # type: ignore[arg-type]

    def test_a_fallback_model_without_known_windows_does_not_resolve(self):
        """No candidate has a window, and the composite `fallback:...` id matches no registry entry.

        Built from a real `FallbackModel` rather than a hand-written id, so the test tracks
        whatever composite core actually emits.
        """
        fallback = FallbackModel(TestModel(), TestModel())
        assert fallback.model_id.startswith('fallback:')
        assert resolve_context_window(fallback) is None

    def test_the_model_profile_window_wins_over_the_registry(self, monkeypatch: pytest.MonkeyPatch):
        """A window set on the model's profile, here a user override, is the one the model accepts."""
        _fixed_window(monkeypatch, 1_000_000)
        model = FunctionModel(
            lambda _, __: ModelResponse(parts=[]), model_name='gpt-4.1', profile={'context_window': 32_000}
        )
        assert resolve_context_window(model) == 32_000

    def test_a_fallback_model_resolves_to_its_smallest_candidate_window(self):
        """Any candidate may answer, so core reports the smallest window, and a fraction must fit it."""
        fallback = FallbackModel(
            FunctionModel(lambda _, __: ModelResponse(parts=[]), profile={'context_window': 32_000}),
            FunctionModel(lambda _, __: ModelResponse(parts=[]), profile={'context_window': 400_000}),
        )
        assert resolve_context_window(fallback) == 32_000

    def test_a_test_model_does_not_resolve(self):
        """`TestModel` is what every downstream suite runs against, and `test:test` is unknown."""
        assert resolve_context_window(TestModel()) is None

    def test_known_model_without_a_recorded_window(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, None)
        assert resolve_context_window('openai:gpt-4.1') is None

    def test_non_positive_window_is_treated_as_absent(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 0)
        assert resolve_context_window('openai:gpt-4.1') is None


# ---------------------------------------------------------------------------
# Trigger validation
# ---------------------------------------------------------------------------


class TestTriggerValidation:
    """The shared validator, exercised through the constructors that call it."""

    def test_rejects_both(self):
        with pytest.raises(ValueError, match='Set at most one of max_tokens or max_fraction'):
            SlidingWindowCompaction(max_tokens=1_000, max_fraction=0.5)

    def test_rejects_non_positive_tokens(self):
        with pytest.raises(ValueError, match='max_tokens must be positive'):
            SlidingWindowCompaction(max_tokens=0)

    def test_rejects_fraction_above_one(self):
        with pytest.raises(ValueError, match='max_fraction must be greater than 0 and at most 1'):
            SlidingWindowCompaction(max_fraction=1.5)

    def test_rejects_zero_fraction(self):
        with pytest.raises(ValueError, match='max_fraction must be greater than 0 and at most 1'):
            SlidingWindowCompaction(max_fraction=0.0)

    def test_accepts_neither(self):
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(max_messages=10)
        assert (capability.max_tokens, capability.max_fraction) == (None, None)

    def test_reports_the_caller_field_names(self):
        with pytest.raises(ValueError, match='Set at most one of target_tokens or target_fraction'):
            TieredCompaction(tiers=[SlidingWindowCompaction(max_tokens=1)], target_tokens=1, target_fraction=0.5)

    def test_rejects_a_non_positive_fallback(self):
        with pytest.raises(ValueError, match='fallback_context_window must be positive'):
            SlidingWindowCompaction(max_fraction=0.5, fallback_context_window=0)


# ---------------------------------------------------------------------------
# Strategies driven by a fraction
# ---------------------------------------------------------------------------


class TestFractionTriggers:
    async def test_sliding_window_trims_when_over_the_fraction(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(max_fraction=0.1, keep_messages=2)
        request_context = _request_context(_history(6))

        request_context = await _process_history(capability, _ctx(messages=request_context.messages), request_context)

        assert len(request_context.messages) < 12

    async def test_sliding_window_leaves_a_small_history_alone(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000_000)
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(max_fraction=0.9, keep_messages=2)
        request_context = _request_context(_history(6))

        request_context = await _process_history(capability, _ctx(messages=request_context.messages), request_context)

        assert len(request_context.messages) == 12

    async def test_the_same_fraction_scales_with_the_window(self, monkeypatch: pytest.MonkeyPatch):
        """One configuration, two models: the trigger follows the window."""
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(max_fraction=0.5, keep_messages=2)

        _fixed_window(monkeypatch, 100)
        small = _request_context(_history(6))
        small = await _process_history(capability, _ctx(messages=small.messages), small)

        _fixed_window(monkeypatch, 10_000_000)
        large = _request_context(_history(6))
        large = await _process_history(capability, _ctx(messages=large.messages), large)

        assert len(small.messages) < len(large.messages)

    async def test_clear_tool_results_accepts_a_fraction(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000_000)
        capability: ClearToolResults[None] = ClearToolResults(max_fraction=0.9)
        request_context = _request_context(_history(2))

        assert (
            await _process_history(capability, _ctx(messages=request_context.messages), request_context)
            is request_context
        )

    async def test_clear_tool_results_clears_when_over_the_fraction(self, monkeypatch: pytest.MonkeyPatch):
        """Asserting the negative alone cannot tell a working trigger from one that never fires."""
        _fixed_window(monkeypatch, 1_000)
        capability: ClearToolResults[None] = ClearToolResults(max_fraction=0.1, keep_pairs=1)
        request_context = _request_context(_tool_history(4))

        request_context = await _process_history(capability, _ctx(messages=request_context.messages), request_context)

        assert _tool_return_contents(request_context.messages).count(_CLEARED) == 3

    async def test_deduplicate_file_reads_gates_on_a_fraction(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000_000)
        capability: DeduplicateFileReads[None] = DeduplicateFileReads(file_key=lambda call: None, max_fraction=0.9)
        request_context = _request_context(_history(2))

        assert (
            await _process_history(capability, _ctx(messages=request_context.messages), request_context)
            is request_context
        )

    async def test_deduplicate_file_reads_drops_stale_reads_over_the_fraction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _fixed_window(monkeypatch, 1_000)
        capability: DeduplicateFileReads[None] = DeduplicateFileReads(
            file_key=lambda call: str(call.args.get('path')) if isinstance(call.args, dict) else None,
            max_fraction=0.1,
        )
        request_context = _request_context(_tool_history(3, tool_name='read_file', path='a.py'))

        request_context = await _process_history(capability, _ctx(messages=request_context.messages), request_context)

        contents = _tool_return_contents(request_context.messages)
        assert contents.count(_SUPERSEDED) == 2, 'only the newest read of a.py should survive'

    def test_summarizing_compaction_accepts_a_fraction_alone(self):
        capability: SummarizingCompaction[None] = SummarizingCompaction(max_fraction=0.9)
        assert capability.max_fraction == 0.9

    async def test_summarizing_compaction_summarizes_when_over_the_fraction(self, monkeypatch: pytest.MonkeyPatch):
        """The headline example of the PR, and the one whose trigger nothing exercised."""
        _fixed_window(monkeypatch, 1_000)
        capability: SummarizingCompaction[None] = SummarizingCompaction(
            model='test:m', max_fraction=0.1, keep_messages=2, incremental=False
        )
        request_context = _request_context(_history(6))

        # Stand in for the summarizing sub-agent, as the sibling compaction tests do.
        summary = AsyncMock()
        summary.output = 'a summary'
        with patch('pydantic_ai.Agent') as agent_class:
            agent_class.return_value.run = AsyncMock(return_value=summary)
            request_context = await capability.before_model_request(
                _ctx(messages=request_context.messages), request_context
            )

        assert len(request_context.messages) < 12
        assert any('a summary' in _message_text(message) for message in request_context.messages)

    def test_a_fraction_alone_satisfies_the_trigger_requirement(self):
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(max_fraction=0.9)
        assert capability.max_tokens is None

    def test_rejects_both_triggers(self):
        with pytest.raises(ValueError, match='Set at most one of max_tokens or max_fraction'):
            SlidingWindowCompaction(max_tokens=1_000, max_fraction=0.9)


class TestThroughAnAgentRun:
    """The fraction path driven end to end, against real models and the real registry.

    The hook-level tests above pin the window, so none of them would notice a model whose id
    the registry answers differently than expected. These run the id core actually emits.
    """

    @pytest.fixture
    def anyio_backend(self) -> str:
        # These run a real `agent.run`; trio hits a TestModel event-loop quirk in core
        # unrelated to compaction.
        return 'asyncio'

    @pytest.mark.parametrize('stream', [False, True])
    async def test_reused_run_id_does_not_reuse_compaction_reclaim(self, stream: bool):
        seen: list[ContextUsage] = []
        agent = Agent(
            TestModel(),
            capabilities=[
                SlidingWindowCompaction(max_messages=3, keep_messages=2, preserve_first_user_message=False),
                ReportContextUsage(on_usage=seen.append, context_window=20_000),
            ],
        )
        history: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='x' * 4_000)]),
            ModelResponse(parts=[TextPart(content='old reply')]),
            ModelRequest(parts=[UserPromptPart(content='recent prompt')]),
            ModelResponse(parts=[TextPart(content='done')], usage=RequestUsage(input_tokens=10_000)),
        ]

        for messages, run_id in [(history, 'reused'), (history[-2:], 'reused'), (history[-2:], 'fresh')]:
            if stream:
                async with agent.run_stream('go', message_history=messages, run_id=run_id) as result:
                    await result.get_output()
            else:
                await agent.run('go', message_history=messages, run_id=run_id)

        assert seen[0].used_tokens < seen[2].used_tokens
        assert seen[1] == seen[2]

    async def test_a_fraction_compacts_a_real_run(self):
        history = _history(6)
        agent = Agent(
            TestModel(),
            capabilities=[SlidingWindowCompaction(max_fraction=0.1, fallback_context_window=1_000, keep_messages=2)],
        )

        result = await agent.run('go', message_history=history)

        assert len(result.all_messages()) < len(history)

    async def test_a_generous_fraction_leaves_a_real_run_alone(self):
        history = _history(6)
        agent = Agent(
            TestModel(),
            capabilities=[
                SlidingWindowCompaction(max_fraction=0.9, fallback_context_window=10_000_000, keep_messages=2)
            ],
        )

        result = await agent.run('go', message_history=history)

        assert len(result.all_messages()) == len(history) + 2

    async def test_test_model_resolves_to_the_fallback(self):
        """`test:test` is not in the registry, so `max_fraction` is inert without a fallback."""
        seen: list[ContextUsage] = []
        agent = Agent(TestModel(), capabilities=[ReportContextUsage(on_usage=seen.append)])

        await agent.run('go')

        assert (seen[0].window_tokens, seen[0].resolved) == (DEFAULT_CONTEXT_WINDOW, False)

    async def test_a_model_profile_window_resolves(self):
        seen: list[ContextUsage] = []
        agent = Agent(
            FunctionModel(lambda _, __: ModelResponse(parts=[TextPart('ok')]), profile={'context_window': 32_000}),
            capabilities=[ReportContextUsage(on_usage=seen.append)],
        )

        await agent.run('go')

        assert (seen[0].window_tokens, seen[0].resolved) == (32_000, True)

    async def test_a_real_fallback_model_uses_the_configured_fallback(self):
        """A real `FallbackModel` reports a composite id, so resolution fails and the fallback stands in."""
        seen: list[ContextUsage] = []
        agent = Agent(
            FallbackModel(TestModel(), TestModel()),
            capabilities=[ReportContextUsage(on_usage=seen.append, fallback_context_window=32_000)],
        )

        await agent.run('go', message_history=_history(2))

        assert (seen[0].window_tokens, seen[0].resolved) == (32_000, False)


class TestRequestModelIsTheOneResolved:
    """A capability may replace `ModelRequestContext.model`, and that is where the request goes.

    Each test gives the run's model and the request's model different windows, so a strategy
    that consults the wrong model reaches the opposite conclusion from the correct one.

    `SlidingWindowCompaction`, `ClearToolResults` and `DeduplicateFileReads` edit the history in `process_history`,
    which sees the run's model and not the request's, so their windows resolve against the run's model.
    """

    RUN = _FakeModel('run-model')
    REQUEST = _FakeModel('request-model')

    def _windows(self, monkeypatch: pytest.MonkeyPatch, *, run: int, request: int) -> None:
        _window_per_model(monkeypatch, {'run-model': run, 'request-model': request})

    async def test_sliding_window_trims_on_the_run_model(self, monkeypatch: pytest.MonkeyPatch):
        self._windows(monkeypatch, run=1_000, request=10_000_000)
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(max_fraction=0.1, keep_messages=2)
        request_context = _request_context(_history(6), self.REQUEST)

        request_context = await _process_history(
            capability, _ctx(self.RUN, messages=request_context.messages), request_context
        )

        assert len(request_context.messages) < 12, "the run model's 1,000-token window should have triggered"

    async def test_sliding_window_stays_quiet_on_the_run_model(self, monkeypatch: pytest.MonkeyPatch):
        self._windows(monkeypatch, run=10_000_000, request=1_000)
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(max_fraction=0.1, keep_messages=2)
        request_context = _request_context(_history(6), self.REQUEST)

        request_context = await _process_history(
            capability, _ctx(self.RUN, messages=request_context.messages), request_context
        )

        assert len(request_context.messages) == 12, "the request model's 1,000-token window must not trigger"

    async def test_summarizing_compaction(self, monkeypatch: pytest.MonkeyPatch):
        self._windows(monkeypatch, run=1_000, request=10_000_000)
        capability: SummarizingCompaction[None] = SummarizingCompaction(max_fraction=0.1)
        request_context = _request_context(_history(6), self.REQUEST)

        assert (
            await capability.before_model_request(_ctx(self.RUN, messages=request_context.messages), request_context)
            is request_context
        )

    async def test_clear_tool_results(self, monkeypatch: pytest.MonkeyPatch):
        self._windows(monkeypatch, run=1_000, request=10_000_000)
        capability: ClearToolResults[None] = ClearToolResults(max_fraction=0.1, keep_pairs=1)
        request_context = _request_context(_tool_history(4), self.REQUEST)

        request_context = await _process_history(
            capability, _ctx(self.RUN, messages=request_context.messages), request_context
        )

        assert _tool_return_contents(request_context.messages).count(_CLEARED) == 3, (
            "the run model's 1,000-token window should have cleared the old results"
        )

    async def test_clear_tool_results_stays_quiet_on_the_run_model(self, monkeypatch: pytest.MonkeyPatch):
        self._windows(monkeypatch, run=10_000_000, request=1_000)
        capability: ClearToolResults[None] = ClearToolResults(max_fraction=0.1, keep_pairs=1)
        request_context = _request_context(_tool_history(4), self.REQUEST)

        request_context = await _process_history(
            capability, _ctx(self.RUN, messages=request_context.messages), request_context
        )

        assert _tool_return_contents(request_context.messages).count(_CLEARED) == 0, (
            "the request model's 1,000-token window must not trigger"
        )

    async def test_deduplicate_file_reads(self, monkeypatch: pytest.MonkeyPatch):
        self._windows(monkeypatch, run=1_000, request=10_000_000)
        capability: DeduplicateFileReads[None] = DeduplicateFileReads(
            file_key=lambda call: str(call.args.get('path')) if isinstance(call.args, dict) else None,
            max_fraction=0.1,
        )
        request_context = _request_context(_tool_history(3, tool_name='read_file', path='a.py'), self.REQUEST)

        request_context = await _process_history(
            capability, _ctx(self.RUN, messages=request_context.messages), request_context
        )

        assert _tool_return_contents(request_context.messages).count(_SUPERSEDED) == 2, (
            "the run model's 1,000-token window should have superseded the older reads"
        )

    async def test_deduplicate_file_reads_stays_quiet_on_the_run_model(self, monkeypatch: pytest.MonkeyPatch):
        self._windows(monkeypatch, run=10_000_000, request=1_000)
        capability: DeduplicateFileReads[None] = DeduplicateFileReads(
            file_key=lambda call: str(call.args.get('path')) if isinstance(call.args, dict) else None,
            max_fraction=0.1,
        )
        request_context = _request_context(_tool_history(3, tool_name='read_file', path='a.py'), self.REQUEST)

        request_context = await _process_history(
            capability, _ctx(self.RUN, messages=request_context.messages), request_context
        )

        assert _tool_return_contents(request_context.messages).count(_SUPERSEDED) == 0, (
            "the request model's 1,000-token window must not trigger"
        )

    async def test_tiered_compaction(self, monkeypatch: pytest.MonkeyPatch):
        self._windows(monkeypatch, run=10_000_000, request=1_000)
        capability: TieredCompaction[None] = TieredCompaction(
            tiers=[SlidingWindowCompaction(max_tokens=1, keep_messages=2)],
            target_fraction=0.1,
        )
        request_context = _request_context(_history(6), self.REQUEST)

        request_context = await capability.before_model_request(
            _ctx(self.RUN, messages=request_context.messages), request_context
        )

        assert len(request_context.messages) < 12

    async def test_a_nested_tiered_strategy_resolves_the_same_model(self, monkeypatch: pytest.MonkeyPatch):
        """A tier reached through `compact` gets the request's context, not the run's.

        The outer target is absolute, so only the nested strategy's `target_fraction` decides
        whether the inner tier runs. Resolving it against the run's model leaves the history
        alone.
        """
        self._windows(monkeypatch, run=10_000_000, request=1_000)
        capability: TieredCompaction[None] = TieredCompaction(
            tiers=[
                TieredCompaction(
                    tiers=[SlidingWindowCompaction(max_tokens=1, keep_messages=2)],
                    target_fraction=0.1,
                )
            ],
            target_tokens=1,
        )
        request_context = _request_context(_history(6), self.REQUEST)

        request_context = await capability.before_model_request(
            _ctx(self.RUN, messages=request_context.messages), request_context
        )

        assert len(request_context.messages) < 12

    async def test_a_summarizing_tier_calls_the_request_model(self, monkeypatch: pytest.MonkeyPatch):
        """The same rule for the model a summarizing tier inherits when it has none of its own."""
        self._windows(monkeypatch, run=10_000_000, request=1_000)
        seen: list[Model] = []

        class _Recording:
            async def compact(self, messages: list[ModelMessage], ctx: Any) -> list[ModelMessage]:
                seen.append(ctx.model)
                return messages[:1]

        capability: TieredCompaction[None] = TieredCompaction(tiers=[_Recording()], target_fraction=0.1)

        request_context = _request_context(_history(6), self.REQUEST)
        await capability.before_model_request(_ctx(self.RUN, messages=request_context.messages), request_context)

        assert seen == [self.REQUEST]

    async def test_limit_warner(self, monkeypatch: pytest.MonkeyPatch):
        self._windows(monkeypatch, run=10_000_000, request=1_000)
        capability: WarnNearLimits[None] = WarnNearLimits(max_context_fraction=0.1, warning_threshold=0.5)
        # A request to warn on ends with the `ModelRequest` it's about to send.
        request_context = _request_context([*_history(6), ModelRequest(parts=[UserPromptPart('next')])], self.REQUEST)

        ctx = _ctx(self.RUN)
        await capability.before_model_request(ctx, request_context)

        assert 'Context window:' in ctx.enqueued[-1].content

    async def test_report_context_usage(self, monkeypatch: pytest.MonkeyPatch):
        self._windows(monkeypatch, run=10_000_000, request=1_000)
        seen: list[ContextUsage] = []
        monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=seen.append)

        await monitor.before_model_request(_ctx(self.RUN), _request_context(_history(2), self.REQUEST))

        assert seen[0].window_tokens == 1_000


_FallbackFactory = Callable[[int], object]

_FALLBACK_FACTORIES: list[tuple[str, _FallbackFactory]] = [
    ('SlidingWindowCompaction', lambda w: SlidingWindowCompaction(max_fraction=0.9, fallback_context_window=w)),
    ('SummarizingCompaction', lambda w: SummarizingCompaction(max_fraction=0.9, fallback_context_window=w)),
    ('ClearToolResults', lambda w: ClearToolResults(max_fraction=0.9, fallback_context_window=w)),
    (
        'DeduplicateFileReads',
        lambda w: DeduplicateFileReads(file_key=lambda call: None, max_fraction=0.9, fallback_context_window=w),
    ),
    (
        'TieredCompaction',
        lambda w: TieredCompaction(
            tiers=[SlidingWindowCompaction(max_tokens=1)], target_fraction=0.9, fallback_context_window=w
        ),
    ),
    ('WarnNearLimits', lambda w: WarnNearLimits(max_context_fraction=0.9, fallback_context_window=w)),
]
"""Every capability that resolves a fraction, so the guard below cannot miss a new one."""

_OVERRIDE_FACTORIES: list[tuple[str, _FallbackFactory]] = [
    ('SlidingWindowCompaction', lambda w: SlidingWindowCompaction(max_fraction=0.9, context_window=w)),
    ('SummarizingCompaction', lambda w: SummarizingCompaction(max_fraction=0.9, context_window=w)),
    ('ClearToolResults', lambda w: ClearToolResults(max_fraction=0.9, context_window=w)),
    (
        'DeduplicateFileReads',
        lambda w: DeduplicateFileReads(file_key=lambda call: None, max_fraction=0.9, context_window=w),
    ),
    (
        'TieredCompaction',
        lambda w: TieredCompaction(
            tiers=[SlidingWindowCompaction(max_tokens=1)], target_fraction=0.9, context_window=w
        ),
    ),
    ('WarnNearLimits', lambda w: WarnNearLimits(max_context_fraction=0.9, context_window=w)),
]
"""The same registry for the override, so a capability cannot grow a fraction without one."""


class TestStrategyFallbackWindow:
    """A window the registry cannot resolve is the caller's to supply, not just the monitor's."""

    async def test_sliding_window_uses_the_configured_fallback(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, None)
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(
            max_fraction=0.9, keep_messages=2, fallback_context_window=10_000_000
        )
        request_context = _request_context(_history(6))

        await _process_history(capability, _ctx(messages=request_context.messages), request_context)

        assert len(request_context.messages) == 12, 'the 200K default would have triggered'

    async def test_tiered_compaction_uses_the_configured_fallback(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, None)
        capability: TieredCompaction[None] = TieredCompaction(
            tiers=[SlidingWindowCompaction(max_tokens=1, keep_messages=2)],
            target_fraction=0.9,
            fallback_context_window=10_000_000,
        )
        request_context = _request_context(_history(6))

        assert (
            await capability.before_model_request(_ctx(messages=request_context.messages), request_context)
            is request_context
        )

    async def test_limit_warner_uses_the_configured_fallback(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, None)
        capability: WarnNearLimits[None] = WarnNearLimits(max_context_fraction=0.9, fallback_context_window=10_000_000)
        request_context = _request_context([*_history(6), ModelRequest(parts=[UserPromptPart('next')])])

        ctx = _ctx(messages=request_context.messages)
        request_context = await capability.before_model_request(ctx, request_context)

        assert ctx.enqueued == [], 'the 200K default would have warned'

    @pytest.mark.parametrize(('name', 'factory'), _FALLBACK_FACTORIES, ids=[n for n, _ in _FALLBACK_FACTORIES])
    def test_every_strategy_rejects_a_non_positive_fallback(self, name: str, factory: _FallbackFactory):
        factory(1)
        with pytest.raises(ValueError, match='fallback_context_window must be positive'):
            factory(0)


class TestTriggerBoundary:
    """`exceeds` is strict, and the docstrings now say so."""

    async def test_a_history_exactly_at_the_trigger_does_not_compact(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        messages = _history(3)
        exact = estimate_token_count(messages)
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(
            max_fraction=1.0, keep_messages=2, context_window=exact
        )
        request_context = _request_context(messages)

        assert await _process_history(capability, _ctx(), request_context) is request_context
        assert len(request_context.messages) == 6

    async def test_one_token_over_the_trigger_compacts(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        messages = _history(3)
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(
            max_fraction=1.0, keep_messages=2, context_window=estimate_token_count(messages) - 1
        )
        request_context = _request_context(messages)

        request_context = await _process_history(capability, _ctx(messages=request_context.messages), request_context)

        assert len(request_context.messages) < 6


def test_an_instruction_change_before_a_summary_in_its_request_is_not_estimated():
    """A merged request can hold an earlier window's instruction change ahead of the summary that opened the
    current one; core doesn't render it, so it isn't counted, while the change after the summary is."""
    state = InstructionId(AgentInstructionSource(), name='state')
    old = InstructionDeltaPart(id=state, content='superseded ' * 500)
    new = InstructionDeltaPart(id=state, content='current')
    summary = CompactionPart(content='Summary.')

    with_old = estimate_token_count([ModelRequest(parts=[old, summary, new])])

    assert with_old == estimate_token_count([ModelRequest(parts=[summary, new])])
    assert with_old > estimate_token_count([ModelRequest(parts=[summary])])


def test_tool_availability_delta_adds_nothing_to_the_estimate():
    """The part itself carries no message text, so it adds nothing to the estimate.

    This is a statement about the part, not about the reveal being free: the schemas of the
    revealed tools do travel in the request, and this estimator counts no tool definitions at
    all, so a mid-run reveal has a context cost it cannot see. That gap is tracked separately.

    It is also the only `ModelRequestPart` without a `content` attribute, so before this
    was handled the estimator raised `AttributeError` on any history in which a deferred
    capability had loaded (#577).

    Built with no arguments deliberately: the estimator rejects the part on its type and
    never reads the names it carries, and the field holding them was renamed
    (`added` -> `tools_added`) in pydantic-ai 2.26. Naming it here would pin the test to a
    release later than the floor the runtime actually needs.
    """
    messages = _history(1)
    first = messages[0]
    assert isinstance(first, ModelRequest)
    augmented: list[ModelMessage] = [
        ModelRequest(parts=[*first.parts, ToolAvailabilityDeltaPart()]),
        *messages[1:],
    ]

    assert estimate_token_count(augmented) == estimate_token_count(messages)


class TestProgressiveToolSchemas:
    async def test_a_history_editor_does_not_count_a_schema_it_cannot_see(self):
        """`process_history` is not handed the request's tool definitions, so a reveal's schema isn't in its count.

        The provider's usage for the response counts it from the next request on.
        """
        tool = ToolDefinition(
            name='read_workspace',
            description='x' * 1_000,
            parameters_json_schema={'type': 'object', 'properties': {'path': {'type': 'string'}}},
            defer_loading=True,
        )
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='start')]),
            ModelResponse(parts=[TextPart(content='done')], usage=RequestUsage(input_tokens=100, output_tokens=10)),
            ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['read_workspace'])]),
        ]
        parameters = ModelRequestParameters(function_tools=[tool])
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(
            max_tokens=200, keep_messages=1, preserve_first_user_message=False
        )
        request_context = _request_context(messages, model_request_parameters=parameters)

        request_context = await _process_history(capability, _ctx(messages=request_context.messages), request_context)

        assert len(request_context.messages) == 3

    def test_a_tool_reveal_without_usage_counts_the_new_schema(self):
        tool = ToolDefinition(
            name='read_workspace',
            description='x' * 1_000,
            parameters_json_schema={'type': 'object', 'properties': {'path': {'type': 'string'}}},
            defer_loading=True,
        )
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='start')]),
            ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['read_workspace'])]),
        ]
        parameters = ModelRequestParameters(function_tools=[tool])

        assert estimate_context_tokens(messages, model_request_parameters=parameters) > estimate_token_count(messages)

    async def test_load_capability_reveal_is_counted_through_a_real_run(self):
        """Contract for the hand-built reveals above: a real `load_capability` produces what they encode.

        They assume core records a reveal as a `ToolAvailabilityDeltaPart` and sends the revealed
        tool's definition in the next request's parameters. If either stops holding, the schema
        drops out of this estimate.
        """
        capability = Capability[object](id='workspace', description='Workspace tools.', defer_loading=True)

        @capability.tool_plain(description='x' * 1_000)
        def read_workspace(path: str) -> str:
            return path  # pragma: no cover - only the schema matters

        # Read the request where a compaction capability would: before the model maps deltas away.
        hooks = Hooks[object]()
        schema_tokens: list[int] = []

        @hooks.on.before_model_request
        async def measure(ctx: RunContext[object], request_context: ModelRequestContext) -> ModelRequestContext:
            messages = request_context.messages
            parameters = request_context.model_request_parameters
            with_schemas = estimate_context_tokens(messages, model_request_parameters=parameters)
            schema_tokens.append(with_schemas - estimate_context_tokens(messages))
            return request_context

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart(tool_name='load_capability', args={'id': 'workspace'})])
            return ModelResponse(parts=[TextPart(content='done')])

        agent: Agent[object, str] = Agent(FunctionModel(model_fn), capabilities=[capability, hooks])
        await agent.run('start')

        [before_load, after_load] = schema_tokens
        assert before_load == 0
        assert after_load >= 1_000 // 4


class TestStrategyWindowOverride:
    """A window the registry resolves *wrongly* is the caller's to correct.

    `fallback_context_window` cannot: it is consulted only when resolution fails, and a
    beta-gated maximum or a self-hosted endpoint resolves to a confident wrong number.
    """

    async def test_the_override_beats_a_resolved_window(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000_000)
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(
            max_fraction=0.1, keep_messages=2, context_window=1_000
        )
        request_context = _request_context(_history(6))

        request_context = await _process_history(capability, _ctx(messages=request_context.messages), request_context)

        assert len(request_context.messages) < 12, 'the resolved 1M window would not have triggered'

    async def test_the_override_beats_the_fallback_too(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, None)
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(
            max_fraction=0.1, keep_messages=2, context_window=10_000_000, fallback_context_window=1_000
        )
        request_context = _request_context(_history(6))

        await _process_history(capability, _ctx(messages=request_context.messages), request_context)

        assert len(request_context.messages) == 12, 'the fallback would have triggered'

    async def test_the_override_is_ignored_without_a_fraction(self, monkeypatch: pytest.MonkeyPatch):
        """`context_window` only scales a fraction; an absolute `max_tokens` is the trigger as given."""
        _fixed_window(monkeypatch, 1_000_000)
        messages = _history(3)
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(
            max_tokens=estimate_token_count(messages) + 1, keep_messages=2, context_window=10
        )
        request_context = _request_context(messages)

        assert (
            await _process_history(capability, _ctx(messages=request_context.messages), request_context)
            is request_context
        )
        assert len(request_context.messages) == 6, 'a trigger scaled by context_window=10 would have compacted'

    @pytest.mark.parametrize(('name', 'factory'), _OVERRIDE_FACTORIES, ids=[n for n, _ in _OVERRIDE_FACTORIES])
    def test_every_strategy_takes_the_override_and_rejects_a_non_positive_one(
        self, name: str, factory: _FallbackFactory
    ):
        factory(1)
        with pytest.raises(ValueError, match='context_window must be positive'):
            factory(0)


class TestTieredTargetFraction:
    async def test_escalates_against_a_resolved_target(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        capability: TieredCompaction[None] = TieredCompaction(
            tiers=[SlidingWindowCompaction(max_tokens=1, keep_messages=2)],
            target_fraction=0.1,
        )
        request_context = _request_context(_history(6))

        request_context = await capability.before_model_request(
            _ctx(messages=request_context.messages), request_context
        )

        assert len(request_context.messages) < 12

    async def test_leaves_a_history_under_target_alone(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000_000)
        capability: TieredCompaction[None] = TieredCompaction(
            tiers=[SlidingWindowCompaction(max_tokens=1, keep_messages=2)],
            target_fraction=0.9,
        )
        request_context = _request_context(_history(2))

        assert (
            await capability.before_model_request(_ctx(messages=request_context.messages), request_context)
            is request_context
        )

    def test_requires_one_target(self):
        with pytest.raises(ValueError, match='One of target_tokens or target_fraction must be set'):
            TieredCompaction(tiers=[SlidingWindowCompaction(max_tokens=1)])

    def test_rejects_both_targets(self):
        with pytest.raises(ValueError, match='Set at most one of target_tokens or target_fraction'):
            TieredCompaction(tiers=[SlidingWindowCompaction(max_tokens=1)], target_tokens=100, target_fraction=0.5)


class TestLimitWarnerFraction:
    async def test_warns_against_the_resolved_window(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        capability: WarnNearLimits[None] = WarnNearLimits(max_context_fraction=0.1, warning_threshold=0.5)
        request_context = _request_context([*_history(6), ModelRequest(parts=[UserPromptPart('next')])])

        ctx = _ctx(messages=request_context.messages)
        await capability.before_model_request(ctx, request_context)

        assert 'Context window:' in ctx.enqueued[-1].content

    async def test_stays_quiet_below_the_threshold(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 10_000_000)
        capability: WarnNearLimits[None] = WarnNearLimits(max_context_fraction=0.9)
        request_context = _request_context([*_history(2), ModelRequest(parts=[UserPromptPart('next')])])

        ctx = _ctx(messages=request_context.messages)
        await capability.before_model_request(ctx, request_context)

        assert ctx.enqueued == []

    def test_a_fraction_alone_satisfies_the_limit_requirement(self):
        capability: WarnNearLimits[None] = WarnNearLimits(max_context_fraction=0.9)
        assert 'context_window' in capability._active_kinds  # pyright: ignore[reportPrivateUsage]

    def test_rejects_both_context_limits(self):
        with pytest.raises(ValueError, match='Set at most one of max_context_tokens or max_context_fraction'):
            WarnNearLimits(max_context_tokens=1_000, max_context_fraction=0.9)

    def test_warn_on_accepts_a_fraction_configured_kind(self):
        capability: WarnNearLimits[None] = WarnNearLimits(max_context_fraction=0.9, warn_on=['context_window'])
        assert capability._active_kinds == ('context_window',)  # pyright: ignore[reportPrivateUsage]

    def test_requires_at_least_one_limit(self):
        with pytest.raises(ValueError, match='At least one of max_iterations, max_context_tokens'):
            WarnNearLimits()


# ---------------------------------------------------------------------------
# Usage reporting
# ---------------------------------------------------------------------------


class TestContextUsage:
    def test_fraction_is_used_over_window(self):
        assert ContextUsage(used_tokens=250, window_tokens=1_000, resolved=True).fraction == 0.25


class TestReportContextUsage:
    async def test_emits_without_a_callback(self, monkeypatch: pytest.MonkeyPatch):
        """The documented shape: no `on_usage`, so the event is the only reading."""
        _fixed_window(monkeypatch, 1_000)
        monitor: ReportContextUsage[None] = ReportContextUsage()
        ctx = _ctx()

        request_context = _request_context(_history(2))
        assert await monitor.before_model_request(ctx, request_context) is request_context

        assert [type(event) for event in ctx.emitted] == [ContextUsageMeasuredEvent]
        event = ctx.emitted[0]
        assert event.window_tokens == 1_000
        assert event.used_tokens > 0
        assert event.resolved is True

    async def test_reports_before_each_request(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        seen: list[ContextUsage] = []
        monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=seen.append)

        request_context = _request_context(_history(2))
        assert await monitor.before_model_request(_ctx(), request_context) is request_context

        assert len(seen) == 1
        assert seen[0].window_tokens == 1_000
        assert seen[0].used_tokens > 0
        assert seen[0].resolved is True

    async def test_never_edits_the_history(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=lambda _: None)
        messages = _history(3)
        request_context = _request_context(messages)

        await monitor.before_model_request(_ctx(messages=request_context.messages), request_context)

        assert request_context.messages == messages

    async def test_after_a_compactor_reports_the_rewritten_anchored_history(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        seen: list[ContextUsage] = []
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='x' * 4_000)]),
            ModelResponse(parts=[TextPart(content='done')], usage=RequestUsage(input_tokens=10_000, output_tokens=0)),
            ModelRequest(parts=[UserPromptPart(content='continue')]),
        ]
        request_context = _request_context(messages)
        compactor: SlidingWindowCompaction[None] = SlidingWindowCompaction(
            max_messages=2, keep_messages=2, preserve_first_user_message=False
        )
        monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=seen.append)
        second_monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=seen.append)
        before = estimate_token_count(messages)
        ctx = _ctx(messages=messages)

        request_context = await _process_history(compactor, ctx, request_context)
        await monitor.before_model_request(ctx, request_context)
        await second_monitor.before_model_request(ctx, request_context)

        expected = estimate_context_tokens(messages) - (before - estimate_token_count(request_context.messages))
        assert [usage.used_tokens for usage in seen] == [expected, expected]

    async def test_accumulates_reclaim_from_multiple_compactors(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        seen: list[ContextUsage] = []
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='x' * 4_000)]),
            ModelResponse(parts=[TextPart(content='old reply ' + 'x' * 4_000)]),
            ModelRequest(parts=[UserPromptPart(content='before anchor ' + 'x' * 4_000)]),
            ModelResponse(parts=[TextPart(content='done')], usage=RequestUsage(input_tokens=10_000, output_tokens=0)),
            ModelRequest(parts=[UserPromptPart(content='after anchor ' + 'x' * 4_000)]),
            ModelResponse(parts=[TextPart(content='new reply ' + 'x' * 4_000)]),
            ModelRequest(parts=[UserPromptPart(content='continue')]),
        ]
        request_context = _request_context(messages)
        first_compactor: SlidingWindowCompaction[None] = SlidingWindowCompaction(
            max_messages=6, keep_messages=6, preserve_first_user_message=False
        )
        second_compactor: SlidingWindowCompaction[None] = SlidingWindowCompaction(
            max_messages=4, keep_messages=4, preserve_first_user_message=False
        )
        monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=seen.append)
        before = estimate_token_count(messages)
        ctx = _ctx(messages=messages)

        request_context = await _process_history(first_compactor, ctx, request_context)
        request_context = await _process_history(second_compactor, ctx, request_context)
        await monitor.before_model_request(ctx, request_context)

        expected = estimate_context_tokens(messages) - (before - estimate_token_count(request_context.messages))
        assert [usage.used_tokens for usage in seen] == [expected]

    async def test_a_clamp_between_compactor_and_reporter_keeps_the_reclaim(self, monkeypatch: pytest.MonkeyPatch):
        """A strategy that replaces the context without recording must carry the correction."""
        _fixed_window(monkeypatch, 1_000)
        seen: list[ContextUsage] = []
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='x' * 4_000)]),
            ModelResponse(parts=[TextPart(content='done')], usage=RequestUsage(input_tokens=10_000, output_tokens=0)),
            ModelRequest(parts=[UserPromptPart(content='continue')]),
        ]
        request_context = _request_context(messages)
        compactor: SlidingWindowCompaction[None] = SlidingWindowCompaction(
            max_messages=2, keep_messages=2, preserve_first_user_message=False
        )
        clamp: ClampOversizedMessages[None] = ClampOversizedMessages(max_part_chars=100_000)
        monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=seen.append)
        before = estimate_token_count(messages)
        ctx = _ctx(messages=messages)

        request_context = await _process_history(compactor, ctx, request_context)
        request_context = await _process_history(clamp, ctx, request_context)
        await monitor.before_model_request(ctx, request_context)

        expected = estimate_context_tokens(messages) - (before - estimate_token_count(request_context.messages))
        assert [usage.used_tokens for usage in seen] == [expected]

    async def test_ignores_reclaim_from_a_different_request_context(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        compacted_context = _request_context(
            [
                ModelRequest(parts=[UserPromptPart(content='x' * 4_000)]),
                ModelResponse(
                    parts=[TextPart(content='done')], usage=RequestUsage(input_tokens=10_000, output_tokens=0)
                ),
                ModelRequest(parts=[UserPromptPart(content='continue')]),
            ]
        )
        compactor: SlidingWindowCompaction[None] = SlidingWindowCompaction(
            max_messages=2, keep_messages=2, preserve_first_user_message=False
        )
        seen: list[ContextUsage] = []
        monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=seen.append)
        unrelated_context = _request_context(
            [
                ModelRequest(parts=[UserPromptPart(content='different request')]),
                ModelResponse(parts=[TextPart(content='done')], usage=RequestUsage(input_tokens=500, output_tokens=0)),
                ModelRequest(parts=[UserPromptPart(content='continue')]),
            ]
        )

        compacted_context = await _process_history(
            compactor, _ctx(messages=compacted_context.messages), compacted_context
        )
        await monitor.before_model_request(_ctx(), unrelated_context)

        assert [usage.used_tokens for usage in seen] == [estimate_context_tokens(unrelated_context.messages)]

    async def test_after_a_compactor_reports_the_rewritten_unanchored_history(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        seen: list[ContextUsage] = []
        messages: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content='x' * 4_000)]),
            ModelResponse(parts=[TextPart(content='done')]),
            ModelRequest(parts=[UserPromptPart(content='continue')]),
        ]
        request_context = _request_context(messages)
        compactor: SlidingWindowCompaction[None] = SlidingWindowCompaction(
            max_messages=2, keep_messages=2, preserve_first_user_message=False
        )
        monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=seen.append)
        ctx = _ctx(messages=messages)

        request_context = await _process_history(compactor, ctx, request_context)
        await monitor.before_model_request(ctx, request_context)

        assert seen[0].used_tokens == estimate_context_tokens(request_context.messages)

    async def test_an_async_callback_is_awaited(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        seen: list[ContextUsage] = []

        async def record(usage: ContextUsage) -> None:
            seen.append(usage)

        monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=record)

        await monitor.before_model_request(_ctx(), _request_context(_history(2)))

        assert len(seen) == 1

    async def test_override_skips_resolution(self, monkeypatch: pytest.MonkeyPatch):
        def _explode(_model_ref: str) -> int | None:  # pragma: no cover -- must not be called
            raise AssertionError('an explicit window must not consult the registry')

        _patch_snapshot(monkeypatch, _explode)
        seen: list[ContextUsage] = []
        monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=seen.append, context_window=4_242)

        await monitor.before_model_request(_ctx(), _request_context(_history(2)))

        assert (seen[0].window_tokens, seen[0].resolved) == (4_242, True)

    async def test_falls_back_for_an_unknown_model(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, None)
        seen: list[ContextUsage] = []
        monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=seen.append)

        await monitor.before_model_request(_ctx(), _request_context(_history(2)))

        assert (seen[0].window_tokens, seen[0].resolved) == (DEFAULT_CONTEXT_WINDOW, False)

    async def test_custom_fallback(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, None)
        seen: list[ContextUsage] = []
        monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=seen.append, fallback_context_window=32_000)

        await monitor.before_model_request(_ctx(), _request_context(_history(2)))

        assert seen[0].window_tokens == 32_000

    async def test_each_request_resolves_independently(self, monkeypatch: pytest.MonkeyPatch):
        seen: list[ContextUsage] = []
        monitor: ReportContextUsage[None] = ReportContextUsage(on_usage=seen.append)

        _fixed_window(monkeypatch, 1_000)
        await monitor.before_model_request(_ctx(), _request_context(_history(2)))
        _fixed_window(monkeypatch, 2_000)
        await monitor.before_model_request(_ctx(), _request_context(_history(2)))

        assert [reading.window_tokens for reading in seen] == [1_000, 2_000]

    def test_rejects_a_non_positive_window(self):
        with pytest.raises(ValueError, match='context_window must be positive'):
            ReportContextUsage(on_usage=lambda _: None, context_window=0)

    def test_rejects_a_non_positive_fallback(self):
        with pytest.raises(ValueError, match='fallback_context_window must be positive'):
            ReportContextUsage(on_usage=lambda _: None, fallback_context_window=0)


# ---------------------------------------------------------------------------
# Out-of-run compaction
# ---------------------------------------------------------------------------


class _RecordingStrategy:
    """Captures what it was handed, so the throwaway context can be inspected."""

    def __init__(self) -> None:
        self.seen_model: Any = None
        self.seen_deps: Any = None
        self.seen_usage: RunUsage | None = None

    async def compact(self, messages: list[ModelMessage], ctx: Any) -> list[ModelMessage]:
        self.seen_model = ctx.model
        self.seen_deps = ctx.deps
        self.seen_usage = ctx.usage
        return messages[:1]


class TestCompactNow:
    async def test_runs_without_an_agent_run(self):
        strategy = _RecordingStrategy()
        messages = _history(3)

        result = await compact_now(strategy, messages, model=TestModel())

        assert len(result) == 1
        assert isinstance(strategy.seen_model, TestModel)

    async def test_resolves_a_model_name(self):
        strategy = _RecordingStrategy()

        await compact_now(strategy, _history(1), model='test')

        assert strategy.seen_model is not None

    async def test_passes_deps_and_usage_through(self):
        strategy = _RecordingStrategy()
        usage = RunUsage(requests=3)

        await compact_now(strategy, _history(1), model=TestModel(), deps='my-deps', usage=usage)

        assert strategy.seen_deps == 'my-deps'
        assert strategy.seen_usage is usage

    async def test_focus_is_ignored_by_a_strategy_that_cannot_honour_it(self):
        strategy = _RecordingStrategy()

        result = await compact_now(strategy, _history(2), model=TestModel(), focus='auth')

        assert len(result) == 1

    async def test_focus_steers_a_summarizing_strategy(self):
        seen: list[str] = []

        class _Focusable(_RecordingStrategy):
            def with_focus(self, focus: str) -> _Focusable:
                seen.append(focus)
                return self

        await compact_now(_Focusable(), _history(1), model=TestModel(), focus='the auth refactor')

        assert seen == ['the auth refactor']


class TestCompactNowSummarizes:
    """`compact_now` driving a strategy that really calls a model."""

    @pytest.fixture
    def anyio_backend(self) -> str:
        # These run a real `agent.run`; trio hits a TestModel event-loop quirk in core
        # unrelated to compaction.
        return 'asyncio'

    async def test_a_summary_call_lands_on_the_supplied_usage(self):
        """The documented reason `usage` exists: an out-of-run summary stays on someone's counter."""
        usage = RunUsage()
        strategy: SummarizingCompaction[None] = SummarizingCompaction(max_messages=1, keep_messages=2)

        await compact_now(strategy, _history(4), model=TestModel(), usage=usage)

        assert usage.requests == 1
        assert usage.total_tokens > 0

    async def test_the_history_is_replaced_by_a_summary(self):
        strategy: SummarizingCompaction[None] = SummarizingCompaction(max_messages=1, keep_messages=2)

        result = await compact_now(strategy, _history(4), model=TestModel())

        assert len(result) < 8

    async def test_files_the_summary_run_under_the_given_conversation(self):
        summary_conversations: set[str | None] = set()

        def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            summary_conversations.update(m.conversation_id for m in messages)
            return ModelResponse(parts=[TextPart(content='the summary')])

        strategy: SummarizingCompaction[None] = SummarizingCompaction(
            max_messages=4, keep_messages=1, preserve_first_user_message=False
        )

        await compact_now(strategy, _history(5), model=FunctionModel(summarize), conversation_id='conversation-1')

        assert summary_conversations == {'conversation-1'}


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
class TestCompactNowSpan:
    """An out-of-run compaction emits the same span the in-run path does."""

    @pytest.fixture
    def anyio_backend(self) -> str:
        return 'asyncio'

    def _spans(self, capfire: CaptureLogfire) -> list[dict[str, Any]]:
        return [s for s in capfire.exporter.exported_spans_as_dict() if s['name'] == 'compact_messages']

    async def test_emits_the_compaction_span(self, capfire: CaptureLogfire):

        strategy: SlidingWindowCompaction[None] = SlidingWindowCompaction(max_tokens=1, keep_messages=2)

        await compact_now(strategy, _history(4), model=TestModel(), tracer=get_tracer('test'))

        spans = self._spans(capfire)
        assert len(spans) == 1
        attrs = spans[0]['attributes']
        assert attrs['gen_ai.conversation.compacted'] is True
        assert attrs['compaction.strategy'] == 'sliding_window'
        assert attrs['compaction.messages_before'] > attrs['compaction.messages_after']

    async def test_the_span_is_measured_with_the_tokenizer_it_was_given(self, capfire: CaptureLogfire):
        """Without it the manual path reports the heuristic where the in-run path reported a real count."""

        strategy: SlidingWindowCompaction[None] = SlidingWindowCompaction(max_tokens=1, keep_messages=2)
        messages = _history(4)
        characters = sum(len(_message_text(message)) for message in messages)

        await compact_now(strategy, messages, model=TestModel(), tracer=get_tracer('test'), tokenizer=len)

        attributes = self._spans(capfire)[0]['attributes']
        assert attributes['compaction.tokens_before'] == characters, 'the 4-characters heuristic was used instead'

    async def test_no_span_when_the_history_is_unchanged(self, capfire: CaptureLogfire):

        tiered: TieredCompaction[None] = TieredCompaction(
            tiers=[SlidingWindowCompaction(max_tokens=1, keep_messages=2)],
            target_tokens=1_000_000,
        )

        await compact_now(tiered, _history(3, filler='x' * 40), model=TestModel(), tracer=get_tracer('test'))

        assert self._spans(capfire) == []

    async def test_the_span_names_the_focused_strategy(self, capfire: CaptureLogfire):

        tiered: TieredCompaction[None] = TieredCompaction(
            tiers=[SlidingWindowCompaction(max_tokens=1, keep_messages=2)],
            target_tokens=1,
        )

        await compact_now(tiered, _history(6), model=TestModel(), focus='auth', tracer=get_tracer('test'))

        assert self._spans(capfire)[0]['attributes']['compaction.strategy'] == 'tiered'

    async def test_a_default_tracer_records_nothing(self, capfire: CaptureLogfire):
        strategy: SlidingWindowCompaction[None] = SlidingWindowCompaction(max_tokens=1, keep_messages=2)

        await compact_now(strategy, _history(4), model=TestModel())

        assert self._spans(capfire) == []


class TestWithFocus:
    def test_appends_the_focus_to_the_prompt(self):
        capability: SummarizingCompaction[None] = SummarizingCompaction(max_fraction=0.9)
        focused = capability.with_focus('the auth refactor')
        assert 'the auth refactor' in focused.summary_prompt

    def test_leaves_the_original_untouched(self):
        capability: SummarizingCompaction[None] = SummarizingCompaction(max_fraction=0.9)
        original = capability.summary_prompt
        capability.with_focus('anything')
        assert capability.summary_prompt == original

    def test_braces_survive_prompt_formatting(self):
        capability: SummarizingCompaction[None] = SummarizingCompaction(max_fraction=0.9)
        focused = capability.with_focus('the {config} dict')
        assert 'the {config} dict' in focused.summary_prompt.format(messages='...')


class TestNewExports:
    def test_capability_exposed_at_top_level(self):

        assert pydantic_ai_harness.ReportContextUsage is compaction.ReportContextUsage


class TestPositionalCompatibility:
    """Only a strategy's subject is positional; the old positional calls still work, with a warning, until 1.0.

    Every other field is keyword-only, so adding a field can't shift an existing positional argument.
    """

    def test_sliding_window(self):
        with pytest.warns(
            pydantic_ai_harness.HarnessDeprecationWarning, match='positionally to `SlidingWindowCompaction`'
        ):
            strategy = SlidingWindowCompaction(None, 1_000, 40)  # pyright: ignore[reportCallIssue]
        assert strategy == SlidingWindowCompaction(max_tokens=1_000, keep_messages=40)

    def test_summarizing_compaction(self):
        with pytest.warns(
            pydantic_ai_harness.HarnessDeprecationWarning, match='positionally to `SummarizingCompaction`'
        ):
            strategy = SummarizingCompaction('openai:gpt-4o', None, 1_000, 15, None, '{messages}', len)  # pyright: ignore[reportCallIssue]
        assert strategy.keep_messages == 15
        assert strategy.tokenizer is len

    def test_clear_tool_results(self):
        with pytest.warns(pydantic_ai_harness.HarnessDeprecationWarning, match='positionally to `ClearToolResults`'):
            strategy = ClearToolResults(None, 1_000, 5)  # pyright: ignore[reportCallIssue]
        assert strategy == ClearToolResults(max_tokens=1_000, keep_pairs=5)

    def test_deduplicate_file_reads(self):
        def file_key(call: ToolCallPart) -> str | None:
            raise NotImplementedError

        with pytest.warns(
            pydantic_ai_harness.HarnessDeprecationWarning, match='positionally to `DeduplicateFileReads`'
        ):
            strategy = DeduplicateFileReads(file_key, '[superseded]', None, 1_000)  # pyright: ignore[reportCallIssue]
        assert strategy.max_tokens == 1_000

    def test_tiered_compaction(self):
        with pytest.warns(pydantic_ai_harness.HarnessDeprecationWarning, match='positionally to `TieredCompaction`'):
            strategy = TieredCompaction([SlidingWindowCompaction(max_tokens=1)], 100, len)  # pyright: ignore[reportCallIssue]
        assert strategy.tokenizer is len

    def test_limit_warner(self):
        with pytest.warns(pydantic_ai_harness.HarnessDeprecationWarning, match='positionally to `WarnNearLimits`'):
            warner = WarnNearLimits(10, 1_000, 2_000)  # pyright: ignore[reportCallIssue]
        assert warner == WarnNearLimits(max_iterations=10, max_context_tokens=1_000, max_total_tokens=2_000)

    def test_only_the_subject_is_positional(self):
        positional = {
            cls.__name__: [f.name for f in dataclasses.fields(cls) if f.init and not f.kw_only]
            for cls in (
                SlidingWindowCompaction,
                SummarizingCompaction,
                ClearToolResults,
                DeduplicateFileReads,
                TieredCompaction,
                WarnNearLimits,
            )
        }
        assert positional == {
            'SlidingWindowCompaction': [],
            'SummarizingCompaction': ['model'],
            'ClearToolResults': [],
            'DeduplicateFileReads': [],
            'TieredCompaction': ['tiers'],
            'WarnNearLimits': [],
        }

    def test_the_new_fields_stay_keyword_only(self):

        cases = [
            (SlidingWindowCompaction, 'max_fraction'),
            (SummarizingCompaction, 'max_fraction'),
            (SummarizingCompaction, 'instructions'),
            (ClearToolResults, 'max_fraction'),
            (DeduplicateFileReads, 'max_fraction'),
            (TieredCompaction, 'target_fraction'),
            (WarnNearLimits, 'max_context_fraction'),
            (SlidingWindowCompaction, 'fallback_context_window'),
            (SummarizingCompaction, 'fallback_context_window'),
            (ClearToolResults, 'fallback_context_window'),
            (DeduplicateFileReads, 'fallback_context_window'),
            (TieredCompaction, 'fallback_context_window'),
            (WarnNearLimits, 'fallback_context_window'),
        ]
        for cls, name in cases:
            field = next(f for f in dataclasses.fields(cls) if f.name == name)
            assert field.kw_only, f'{cls.__name__}.{name} must stay keyword-only'


class TestFocusPropagation:
    """A composing strategy has to pass the focus down to the tier that writes the summary."""

    def _tiered(self) -> TieredCompaction[None]:
        return TieredCompaction(
            tiers=[SlidingWindowCompaction(max_tokens=1, keep_messages=2), SummarizingCompaction(max_messages=1)],
            target_tokens=100,
        )

    def test_tiered_is_focusable(self):
        assert isinstance(self._tiered(), SupportsFocus)

    def test_focus_reaches_the_summarizing_tier(self):
        focused = self._tiered().with_focus('the auth flow')
        summarizer = focused.tiers[1]
        assert isinstance(summarizer, SummarizingCompaction)
        assert 'the auth flow' in summarizer.summary_prompt

    def test_tiers_that_cannot_be_focused_pass_through(self):
        tiered = self._tiered()
        assert tiered.with_focus('anything').tiers[0] is tiered.tiers[0]

    def test_the_original_is_left_alone(self):
        tiered = self._tiered()
        tiered.with_focus('the auth flow')
        summarizer = tiered.tiers[1]
        assert isinstance(summarizer, SummarizingCompaction)
        assert 'the auth flow' not in summarizer.summary_prompt

    def test_nesting_propagates_all_the_way_down(self):
        outer = TieredCompaction(tiers=[self._tiered()], target_tokens=100)
        focused = outer.with_focus('nested topic')
        inner = focused.tiers[0]
        assert isinstance(inner, TieredCompaction)
        summarizer = inner.tiers[1]
        assert isinstance(summarizer, SummarizingCompaction)
        assert 'nested topic' in summarizer.summary_prompt

    async def test_compact_now_focuses_through_a_tiered_strategy(self):
        seen: list[str] = []

        class _Tier:
            def with_focus(self, focus: str) -> _Tier:
                seen.append(focus)
                return self

            async def compact(self, messages: list[ModelMessage], ctx: Any) -> list[ModelMessage]:
                return messages[:1]

        tiered = TieredCompaction(tiers=[_Tier()], target_tokens=1)
        await compact_now(tiered, _history(4), model=TestModel(), focus='the auth flow')

        assert seen == ['the auth flow']


class TestManualCompactionSemantics:
    """`compact_now` adds no trigger; a strategy's own stop condition still applies."""

    def _short_history(self) -> list[ModelMessage]:
        return _history(3, filler='x' * 40)

    async def test_an_unconditional_strategy_runs_whatever_the_size(self):
        history = self._short_history()
        strategy: SlidingWindowCompaction[None] = SlidingWindowCompaction(max_tokens=1_000_000, keep_messages=2)

        result = await compact_now(strategy, history, model=TestModel())

        assert len(result) < len(history), 'no trigger of its own means it runs regardless'

    async def test_a_tiered_strategy_honours_its_own_target(self):
        """Already under target is not a missed compaction: there is nothing left to reclaim."""
        history = self._short_history()
        tiered: TieredCompaction[None] = TieredCompaction(
            tiers=[SlidingWindowCompaction(max_tokens=1, keep_messages=2)],
            target_tokens=1_000_000,
        )

        result = await compact_now(tiered, history, model=TestModel())

        assert result == history

    async def test_a_tiered_strategy_over_target_still_escalates(self):
        tiered: TieredCompaction[None] = TieredCompaction(
            tiers=[SlidingWindowCompaction(max_tokens=1, keep_messages=2)],
            target_tokens=1,
        )

        result = await compact_now(tiered, _history(6), model=TestModel())

        assert len(result) < 12


# ---------------------------------------------------------------------------
# Realtime models (#585)
# ---------------------------------------------------------------------------


class TestInstructionDeltaCounting:
    def test_superseded_updates_do_not_count(self) -> None:
        history = ModelMessagesTypeAdapter.validate_python(
            [
                {
                    'kind': 'request',
                    'parts': [{'part_kind': 'instruction-delta', 'id': 'agent:state', 'content': 'B' * 400}],
                },
                {'kind': 'response', 'parts': [{'part_kind': 'text', 'content': 'done'}]},
                {
                    'kind': 'request',
                    'parts': [
                        {'part_kind': 'user-prompt', 'content': 'Continue.'},
                        {'part_kind': 'instruction-baseline', 'instructions': []},
                    ],
                    'instructions': 'C',
                },
            ]
        )
        assert estimate_token_count(history, len) == estimate_token_count(TestModel().prepare_messages(history), len)

    @pytest.mark.parametrize(
        ('content', 'rendered'),
        [
            ('New state', '<pyai:context id="agent:state">\nNew state\n</pyai:context>'),
            (None, '<pyai:context id="agent:state">\nThis context has been withdrawn.\n</pyai:context>'),
        ],
    )
    def test_rendered_updates_count(self, content: str | None, rendered: str) -> None:
        history = ModelMessagesTypeAdapter.validate_python(
            [
                {
                    'kind': 'request',
                    'parts': [{'part_kind': 'instruction-delta', 'id': 'agent:state', 'content': content}],
                }
            ]
        )
        assert estimate_token_count(history, len) == len(rendered)


class TestSpeechPartCounting:
    """A `SpeechPart` transcript is text the provider bills, so the estimator counts it."""

    def test_a_speech_transcript_counts_like_equivalent_text(self):
        transcript = 'tell me about the weather today ' * 8
        spoken: list[ModelMessage] = [
            ModelRequest(parts=[SpeechPart(speaker='user', transcript=transcript)]),
            ModelResponse(parts=[SpeechPart(speaker='assistant', transcript=transcript)]),
        ]
        as_text: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content=transcript)]),
            ModelResponse(parts=[TextPart(content=transcript)]),
        ]
        assert estimate_token_count(spoken) == estimate_token_count(as_text) > 0

    def test_audio_only_speech_contributes_no_text(self):
        """`transcript` is optional; an audio-only turn has no characters to count."""
        silent: list[ModelMessage] = [
            ModelRequest(parts=[SpeechPart(speaker='user')]),
            ModelResponse(parts=[SpeechPart(speaker='assistant')]),
        ]
        assert estimate_token_count(silent) == 0


class TestRealtimeModelSkipsTokenTriggers:
    """A realtime session never compacts (its history can't change mid-run), so this is a
    type-level guard: `resolve_token_trigger` returns `None` for a realtime model however it is
    configured."""

    def test_a_realtime_model_resolves_to_no_trigger(self):
        model = _FakeRealtimeModel()
        # A genuine `AbstractModel` identity, not a mock: it is skipped for being a non-`Model`.
        assert model.model_id == 'openai:gpt-4o-realtime-preview'
        assert resolve_token_trigger(None, 0.5, model) is None  # fraction
        assert resolve_token_trigger(1_000, None, model) is None  # absolute budget

    def test_a_request_response_model_still_resolves(self):
        assert resolve_token_trigger(1_000, None, TestModel()) == 1_000

    async def test_sliding_window_leaves_a_realtime_run_untouched(self, monkeypatch: pytest.MonkeyPatch):
        """A fraction that trims a normal run does not fire when the run's model is realtime.

        `process_history` sees only the run context, so the run model decides, not the request's.
        """
        _fixed_window(monkeypatch, 1_000)
        capability: SlidingWindowCompaction[None] = SlidingWindowCompaction(max_fraction=0.1, keep_messages=2)
        # The request carries an ordinary model, so only the run's realtime model can stop the trim.
        request_context = ModelRequestContext(
            model=TestModel(),
            messages=_history(6),
            model_settings=None,
            model_request_parameters=ModelRequestParameters(),
        )

        result = await _process_history(capability, _ctx(model=_FakeRealtimeModel()), request_context)

        assert len(result.messages) == 12, 'no token trigger means nothing is trimmed'

    async def test_tiered_compaction_does_not_compact_a_realtime_run(self):
        tiered: TieredCompaction[None] = TieredCompaction(
            tiers=[SlidingWindowCompaction(max_tokens=1, keep_messages=2)],
            target_fraction=0.1,
        )
        history = _history(6)

        result = await compact_now(tiered, history, model=_FakeRealtimeModel())  # type: ignore[arg-type]

        assert result == history, 'no token target means the tiers never escalate'

    async def test_summarizing_compaction_requires_a_model_for_a_realtime_run(self):
        """With no summarizer `model=` configured, a realtime run cannot summarize -- say so."""
        capability: SummarizingCompaction[None] = SummarizingCompaction(max_messages=1)
        ctx = _ctx(model=_FakeRealtimeModel())

        with pytest.raises(UserError, match='needs a request-response model'):
            await capability._summarize(_history(2), ctx)  # pyright: ignore[reportPrivateUsage]


def _textless_model() -> FunctionModel:
    """A model that answers only structured output, like a decision model such as TypeSafe's Jev."""

    def answer(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': True})])

    return FunctionModel(answer, model_name='textless', profile={'supports_text_output': False})


class TestSummarizerMustWriteText:
    """Without `model=`, `SummarizingCompaction` summarizes with the run's model, which must write text."""

    @pytest.fixture
    def anyio_backend(self) -> str:
        # These run a real `agent.run`; trio hits a TestModel event-loop quirk in core
        # unrelated to compaction.
        return 'asyncio'

    @pytest.mark.parametrize(
        'model',
        [
            pytest.param(_textless_model(), id='plain'),
            pytest.param(FallbackModel(_textless_model(), TestModel()), id='fallback'),
            pytest.param(InstrumentedModel(FallbackModel(_textless_model(), TestModel())), id='instrumented-fallback'),
        ],
    )
    async def test_a_textless_run_model_asks_for_a_summarizer(self, model: Model):
        agent = Agent(
            model,
            output_type=bool,
            capabilities=[SummarizingCompaction(max_messages=3, keep_messages=1)],
        )

        with pytest.raises(UserError, match=r'cannot produce text\. Set `model=` on SummarizingCompaction'):
            await agent.run('go', message_history=_history(2))

    async def test_a_summarizer_model_lets_a_textless_run_compact(self):
        agent = Agent(
            _textless_model(),
            output_type=bool,
            capabilities=[
                SummarizingCompaction(
                    model=TestModel(custom_output_text='Summary.'),
                    max_messages=3,
                    keep_messages=1,
                    preserve_first_user_message=False,
                )
            ],
        )

        result = await agent.run('go', message_history=_history(2))

        assert result.output is True
        first = result.all_messages()[0]
        assert isinstance(first, ModelRequest)
        assert first.parts == [
            CompactionPart(
                content='Summary.', metadata={SUMMARY_METADATA_KEY: True, SUMMARY_TIME_METADATA_KEY: IsStr()}
            )
        ]


pytestmark = [pytest.mark.filterwarnings('ignore::pydantic_ai_harness.HarnessDeprecationWarning')]

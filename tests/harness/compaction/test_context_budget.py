"""Tests for context-window resolution, token estimates, usage reporting, window-relative targets, and `compact_now`."""

from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterator, Callable
from typing import Any, NoReturn

import pytest
from dirty_equals import IsStr
from inline_snapshot import snapshot
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from typing_extensions import TypeVar

import pydantic_ai_harness
import pydantic_ai_harness.compaction as compaction
from pydantic_ai import Agent, RunContext
from pydantic_ai._context_size import mark_context_window
from pydantic_ai.capabilities import AbstractCapability, Capability, CompactionRequest, CompactionResult, Hooks
from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
from pydantic_ai.messages import (
    AgentInstructionSource,
    CompactionPart,
    CompactionReason,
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
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings, InstrumentedModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.compaction import (
    DEFAULT_CONTEXT_WINDOW,
    ContextUsageMeasuredEvent,
    RelevanceCompaction,
    ReportContextUsage,
    SlidingWindowCompaction,
    SummarizingCompaction,
    TieredCompaction,
    WarnNearLimits,
    compact_now,
    estimate_context_tokens,
    estimate_token_count,
    resolve_context_window,
)
from pydantic_ai_harness.compaction._summary import SUMMARY_METADATA_KEY, SUMMARY_TIME_METADATA_KEY
from tests.durable_exec.test_durable_unit_side_effects import JournalDurability

from ._compact import CompactPastMessages, compacted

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

    @property
    def model_name(self) -> str:
        return self.model_id.rpartition(':')[2]


def _ctx(model: Any = None, *, emitted: list[ContextUsageMeasuredEvent] | None = None) -> Any:
    """Minimal `RunContext`-like object for driving a monitor's `before_model_request` hook."""

    @dataclasses.dataclass
    class _FakeCtx:
        model: Model | _FakeModel | None = None
        usage: RunUsage = dataclasses.field(default_factory=RunUsage)
        emitted: list[Any] = dataclasses.field(default_factory=list[Any])
        enqueued: list[Any] = dataclasses.field(default_factory=list[Any])

        async def emit(self, event: Any) -> Any:
            # Like the real `RunContext.emit` with no listeners: the event is recorded and returned unmutated.
            self.emitted.append(event)
            return event

        def enqueue(self, *content: Any) -> None:
            self.enqueued.extend(content)

    ctx = _FakeCtx(model=model)
    if emitted is not None:
        ctx.emitted = emitted
    return ctx


def _usage_hooks() -> tuple[Hooks[object], list[ContextUsageMeasuredEvent]]:
    hooks = Hooks[object]()
    seen: list[ContextUsageMeasuredEvent] = []

    @hooks.on.event(ContextUsageMeasuredEvent)
    async def record(ctx: RunContext[object], event: ContextUsageMeasuredEvent) -> None:
        seen.append(event)

    return hooks, seen


def _request_context(messages: list[ModelMessage], model: _FakeModel | None = None) -> ModelRequestContext:
    return ModelRequestContext(
        model=model if model is not None else _FakeModel(),  # type: ignore[arg-type]
        messages=messages,
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )


def _history(turns: int, filler: str = 'x' * 400) -> list[ModelMessage]:
    messages: list[ModelMessage] = []
    for index in range(turns):
        messages.append(ModelRequest(parts=[UserPromptPart(content=f'{index} {filler}')]))
        messages.append(ModelResponse(parts=[TextPart(content=f'reply {index} {filler}')]))
    return messages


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

        def calc(self, *_: object, **__: object) -> NoReturn:
            raise LookupError('the stand-in registry prices nothing')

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
# Usage reporting in a run
# ---------------------------------------------------------------------------


class TestReportContextUsageInARun:
    """The monitor on a real agent run, against real models and the real registry.

    The hook-level tests below pin the window, so none of them would notice a model whose id
    the registry answers differently than expected. These run the id core actually emits.
    """

    @pytest.fixture
    def anyio_backend(self) -> str:
        # These run a real `agent.run`; trio hits a TestModel event-loop quirk in core
        # unrelated to compaction.
        return 'asyncio'

    async def test_test_model_resolves_to_the_fallback(self):
        """`test:test` is not in the registry, so `max_fraction` is inert without a fallback."""
        hooks, seen = _usage_hooks()
        agent = Agent(TestModel(), capabilities=[ReportContextUsage(), hooks])

        await agent.run('go')

        assert (seen[0].window_tokens, seen[0].resolved) == (DEFAULT_CONTEXT_WINDOW, False)

    async def test_a_model_profile_window_resolves(self):
        hooks, seen = _usage_hooks()
        agent = Agent(TestModel(profile={'context_window': 32_000}), capabilities=[ReportContextUsage(), hooks])

        await agent.run('go')

        assert (seen[0].window_tokens, seen[0].resolved) == (32_000, True)

    async def test_a_real_fallback_model_uses_the_configured_fallback(self):
        """A real `FallbackModel` reports a composite id, so resolution fails and the fallback stands in."""
        hooks, seen = _usage_hooks()
        agent = Agent(
            FallbackModel(TestModel(), TestModel()),
            capabilities=[ReportContextUsage(fallback_context_window=32_000), hooks],
        )

        await agent.run('go', message_history=_history(2))

        assert (seen[0].window_tokens, seen[0].resolved) == (32_000, False)

    async def test_by_default_a_compaction_is_not_measured_again(self):
        """Without `measure_after_compaction` there's no event listener, so a model that can't stream still works."""

        def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('ok')])

        monitor: ReportContextUsage[None] = ReportContextUsage(context_window=20_000)
        agent = Agent(
            FunctionModel(respond),
            deps_type=type(None),
            capabilities=[CompactPastMessages(3), SlidingWindowCompaction(keep_messages=2), monitor],
        )

        await agent.run('go', message_history=_history(6))

        assert not monitor.has_on_event
        hooks, seen = _usage_hooks()
        agent = Agent(
            TestModel(),
            deps_type=type(None),
            capabilities=[CompactPastMessages(3), SlidingWindowCompaction(keep_messages=2), monitor, hooks],
        )
        await agent.run('go', message_history=_history(6))
        assert [reading.used_tokens for reading in seen] == snapshot([1215])

    async def test_a_compaction_is_followed_by_a_reading_of_the_compacted_history(self):
        hooks, seen = _usage_hooks()
        monitor: ReportContextUsage[None] = ReportContextUsage(context_window=20_000, measure_after_compaction=True)
        agent = Agent(
            TestModel(),
            deps_type=type(None),
            capabilities=[CompactPastMessages(3), SlidingWindowCompaction(keep_messages=2), monitor, hooks],
        )

        await agent.run('go', message_history=_history(6))

        assert monitor.has_on_event
        assert [reading.used_tokens for reading in seen] == snapshot([1215, 215])

    async def test_recovery_after_a_tool_unit_measures_the_same_readings(self):
        """A recovery replays the journaled tool call, and the monitor measures each compaction as the first run did.

        `before_model_request` keeps the request's parameters in run state for the reading after the compaction, which
        counts the schema of the tool the first response revealed from them. The worker crashes on the request after
        the tool calls, once a compaction ran for it, and the recovered run, taking the first response and the tool call
        from the journal, reports what a run that never crashed reports.
        """
        tool_runs: list[str] = []

        async def readings(journal: dict[tuple[str, int], object], *, crash: bool) -> list[int]:
            hooks, seen = _usage_hooks()
            workspace = Capability[None](id='workspace', description='Workspace tools.', defer_loading=True)

            @workspace.tool_plain(description='x' * 1_000)
            def read_workspace(path: str) -> str:
                return path  # pragma: no cover - only the schema matters

            async def stream(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
                if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
                    yield {
                        0: DeltaToolCall(name='load_capability', json_args='{"id": "workspace"}', tool_call_id='l1'),
                        1: DeltaToolCall(name='look', json_args='{}', tool_call_id='look-1'),
                    }
                    return
                if crash:
                    raise RuntimeError('worker crashed')
                yield 'done'

            agent = Agent(
                FunctionModel(stream_function=stream),
                name='report_context_usage_journal',
                deps_type=type(None),
                capabilities=[
                    workspace,
                    CompactPastMessages(4),
                    SlidingWindowCompaction(keep_messages=2),
                    ReportContextUsage(context_window=20_000, measure_after_compaction=True),
                    hooks,
                    JournalDurability(journal),
                ],
            )

            @agent.tool_plain
            def look() -> str:
                tool_runs.append('look')
                return 'seen'

            await agent.run('go', message_history=_history(2))
            return [reading.used_tokens for reading in seen]

        uninterrupted = await readings({}, crash=False)
        # The last reading measures the compacted history with the revealed schema counted.
        assert uninterrupted == snapshot([449, 258, 358, 468])
        assert tool_runs == ['look']

        journal: dict[tuple[str, int], object] = {}
        with pytest.raises(RuntimeError, match='worker crashed'):
            await readings(journal, crash=True)
        assert tool_runs == ['look', 'look']

        assert await readings(journal, crash=False) == uninterrupted
        # The tool call came from the journal.
        assert tool_runs == ['look', 'look']


class TestRequestModelIsTheOneResolved:
    """A capability may replace `ModelRequestContext.model`, and that is where the request goes.

    Each test gives the run's model and the request's model different windows, so a monitor
    that consults the run's model reaches the opposite conclusion from the correct one.
    """

    RUN = _FakeModel('run-model')
    REQUEST = _FakeModel('request-model')

    def _windows(self, monkeypatch: pytest.MonkeyPatch, *, run: int, request: int) -> None:
        _window_per_model(monkeypatch, {'run-model': run, 'request-model': request})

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
        seen: list[ContextUsageMeasuredEvent] = []
        monitor: ReportContextUsage[None] = ReportContextUsage()

        await monitor.before_model_request(_ctx(self.RUN, emitted=seen), _request_context(_history(2), self.REQUEST))

        assert seen[0].window_tokens == 1_000


_WindowFactory = Callable[[int | None, int], object]
"""Builds a capability from its `context_window` and `fallback_context_window`."""

_WINDOW_SIZED: list[tuple[str, _WindowFactory]] = [
    (
        'TieredCompaction',
        lambda window, fallback: TieredCompaction[None](
            tiers=[SlidingWindowCompaction()],
            target_fraction=0.9,
            context_window=window,
            fallback_context_window=fallback,
        ),
    ),
    (
        'RelevanceCompaction',
        lambda window, fallback: RelevanceCompaction[None](
            TestModel(), target_fraction=0.9, context_window=window, fallback_context_window=fallback
        ),
    ),
    (
        'WarnNearLimits',
        lambda window, fallback: WarnNearLimits[None](
            max_context_fraction=0.9, context_window=window, fallback_context_window=fallback
        ),
    ),
    (
        'ReportContextUsage',
        lambda window, fallback: ReportContextUsage[None](context_window=window, fallback_context_window=fallback),
    ),
]
"""Every capability that sizes against a window, so the guard below cannot miss a new one."""


class TestWindowSettings:
    """A window the registry cannot resolve, or resolves wrongly, is the caller's to supply."""

    async def test_limit_warner_uses_the_configured_fallback(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, None)
        capability: WarnNearLimits[None] = WarnNearLimits(max_context_fraction=0.9, fallback_context_window=10_000_000)
        request_context = _request_context([*_history(6), ModelRequest(parts=[UserPromptPart('next')])])

        ctx = _ctx()
        await capability.before_model_request(ctx, request_context)

        assert ctx.enqueued == [], 'the 200K default would have warned'

    @pytest.mark.parametrize(
        ('window', 'fallback', 'field'),
        [(0, DEFAULT_CONTEXT_WINDOW, 'context_window'), (None, 0, 'fallback_context_window')],
        ids=['context_window', 'fallback_context_window'],
    )
    @pytest.mark.parametrize(('name', 'factory'), _WINDOW_SIZED, ids=[n for n, _ in _WINDOW_SIZED])
    def test_every_capability_rejects_a_non_positive_window(
        self, name: str, factory: _WindowFactory, window: int | None, fallback: int, field: str
    ):
        factory(1, 1)
        with pytest.raises(ValueError, match=rf'^{field} must be positive'):
            factory(window, fallback)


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


class TestTieredTargetFraction:
    """`target_fraction` sizes how far `TieredCompaction` escalates, against the request model's window."""

    async def test_escalates_against_a_resolved_target(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        tiered = TieredCompaction(tiers=[SlidingWindowCompaction(keep_messages=2)], target_fraction=0.1)
        history = _history(6)

        assert len(await compacted(tiered, history, reason='threshold')) < len(history)

    async def test_leaves_a_history_under_target_alone(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000_000)
        tiered = TieredCompaction(tiers=[SlidingWindowCompaction(keep_messages=2)], target_fraction=0.9)
        history = _history(2)

        assert await compacted(tiered, history, reason='threshold') == history

    async def test_the_window_override_beats_a_resolved_window(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000_000)
        tiered = TieredCompaction(
            tiers=[SlidingWindowCompaction(keep_messages=2)], target_fraction=0.1, context_window=1_000
        )
        history = _history(6)

        compacted_history = await compacted(tiered, history, reason='threshold')

        assert len(compacted_history) < len(history), 'the resolved 1M window would have left it alone'

    async def test_the_fallback_sizes_an_unresolved_window(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, None)
        tiered = TieredCompaction(
            tiers=[SlidingWindowCompaction(keep_messages=2)], target_fraction=0.1, fallback_context_window=1_000
        )
        history = _history(6)

        compacted_history = await compacted(tiered, history, reason='threshold')

        assert len(compacted_history) < len(history), 'the 200K default would have left it alone'

    def test_requires_one_target(self):
        with pytest.raises(ValueError, match='One of target_tokens or target_fraction must be set'):
            TieredCompaction(tiers=[SlidingWindowCompaction()])

    def test_rejects_both_targets(self):
        with pytest.raises(ValueError, match='Set at most one of target_tokens or target_fraction'):
            TieredCompaction(tiers=[SlidingWindowCompaction()], target_tokens=100, target_fraction=0.5)


class TestLimitWarnerFraction:
    async def test_warns_against_the_resolved_window(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        capability: WarnNearLimits[None] = WarnNearLimits(max_context_fraction=0.1, warning_threshold=0.5)
        request_context = _request_context([*_history(6), ModelRequest(parts=[UserPromptPart('next')])])

        ctx = _ctx()
        await capability.before_model_request(ctx, request_context)

        assert 'Context window:' in ctx.enqueued[-1].content

    async def test_context_window_overrides_the_models(self, monkeypatch: pytest.MonkeyPatch):
        """An explicit `context_window` wins over the resolved one.

        At the hook, not VCR: a recorded request can't give a model a deliberately wrong registry window.
        """
        _fixed_window(monkeypatch, 10_000_000)
        capability: WarnNearLimits[None] = WarnNearLimits(
            max_context_fraction=0.1, context_window=1_000, warning_threshold=0.5
        )
        request_context = _request_context([*_history(6), ModelRequest(parts=[UserPromptPart('next')])])

        ctx = _ctx()
        await capability.before_model_request(ctx, request_context)

        assert 'Context window:' in ctx.enqueued[-1].content

    async def test_a_recorded_window_wins_over_the_models(self, monkeypatch: pytest.MonkeyPatch):
        """The window the history recorded for the request's model is read first, as `CompactionThreshold` reads it.

        A durable replay then warns as the recorded run did, even when the model now reports another window.

        Not a VCR test: the window is chosen from metadata on the recorded history before any provider exchange, and a
        recorded request can't give a model a registry window that differs from the one its history recorded.
        """
        _fixed_window(monkeypatch, 10_000_000)
        capability: WarnNearLimits[None] = WarnNearLimits(max_context_fraction=0.1, warning_threshold=0.5)
        model = _FakeModel()
        history = _history(6)
        response = history[-1]
        assert isinstance(response, ModelResponse)
        mark_context_window(response, model.model_name, 1_000)
        request_context = _request_context([*history, ModelRequest(parts=[UserPromptPart('next')])], model)

        ctx = _ctx()
        await capability.before_model_request(ctx, request_context)

        assert 'Context window:' in ctx.enqueued[-1].content, 'the resolved 10M window would have stayed quiet'

    async def test_a_window_recorded_for_another_model_is_ignored(self, monkeypatch: pytest.MonkeyPatch):
        """Only a window recorded for the request's model counts; one recorded for another model is skipped.

        Not a VCR test: the window is chosen from metadata on the recorded history before any provider exchange.
        """
        _fixed_window(monkeypatch, 10_000_000)
        capability: WarnNearLimits[None] = WarnNearLimits(max_context_fraction=0.1, warning_threshold=0.5)
        history = _history(6)
        response = history[-1]
        assert isinstance(response, ModelResponse)
        mark_context_window(response, 'another-model', 1_000)
        request_context = _request_context([*history, ModelRequest(parts=[UserPromptPart('next')])])

        ctx = _ctx()
        await capability.before_model_request(ctx, request_context)

        assert ctx.enqueued == []

    async def test_stays_quiet_below_the_threshold(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 10_000_000)
        capability: WarnNearLimits[None] = WarnNearLimits(max_context_fraction=0.9)
        request_context = _request_context([*_history(2), ModelRequest(parts=[UserPromptPart('next')])])

        ctx = _ctx()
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
# Usage reporting on a single request
# ---------------------------------------------------------------------------


class TestReportContextUsage:
    async def test_emits_without_a_callback(self, monkeypatch: pytest.MonkeyPatch):
        """The event is the only reading."""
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
        seen: list[ContextUsageMeasuredEvent] = []
        monitor: ReportContextUsage[None] = ReportContextUsage()

        request_context = _request_context(_history(2))
        assert await monitor.before_model_request(_ctx(emitted=seen), request_context) is request_context

        assert len(seen) == 1
        assert seen[0].window_tokens == 1_000
        assert seen[0].used_tokens > 0
        assert seen[0].resolved is True

    async def test_never_edits_the_history(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, 1_000)
        monitor: ReportContextUsage[None] = ReportContextUsage()
        messages = _history(3)
        request_context = _request_context(messages)

        await monitor.before_model_request(_ctx(), request_context)

        assert request_context.messages == messages

    async def test_override_skips_resolution(self, monkeypatch: pytest.MonkeyPatch):
        def _explode(_model_ref: str) -> int | None:  # pragma: no cover -- must not be called
            raise AssertionError('an explicit window must not consult the registry')

        _patch_snapshot(monkeypatch, _explode)
        seen: list[ContextUsageMeasuredEvent] = []
        monitor: ReportContextUsage[None] = ReportContextUsage(context_window=4_242)

        await monitor.before_model_request(_ctx(emitted=seen), _request_context(_history(2)))

        assert (seen[0].window_tokens, seen[0].resolved) == (4_242, True)

    async def test_falls_back_for_an_unknown_model(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, None)
        seen: list[ContextUsageMeasuredEvent] = []
        monitor: ReportContextUsage[None] = ReportContextUsage()

        await monitor.before_model_request(_ctx(emitted=seen), _request_context(_history(2)))

        assert (seen[0].window_tokens, seen[0].resolved) == (DEFAULT_CONTEXT_WINDOW, False)

    async def test_custom_fallback(self, monkeypatch: pytest.MonkeyPatch):
        _fixed_window(monkeypatch, None)
        seen: list[ContextUsageMeasuredEvent] = []
        monitor: ReportContextUsage[None] = ReportContextUsage(fallback_context_window=32_000)

        await monitor.before_model_request(_ctx(emitted=seen), _request_context(_history(2)))

        assert seen[0].window_tokens == 32_000

    async def test_each_request_resolves_independently(self, monkeypatch: pytest.MonkeyPatch):
        seen: list[ContextUsageMeasuredEvent] = []
        monitor: ReportContextUsage[None] = ReportContextUsage()

        _fixed_window(monkeypatch, 1_000)
        await monitor.before_model_request(_ctx(emitted=seen), _request_context(_history(2)))
        _fixed_window(monkeypatch, 2_000)
        await monitor.before_model_request(_ctx(emitted=seen), _request_context(_history(2)))

        assert [reading.window_tokens for reading in seen] == [1_000, 2_000]


# ---------------------------------------------------------------------------
# Out-of-run compaction
# ---------------------------------------------------------------------------


_RecordingDepsT = TypeVar('_RecordingDepsT', default=None)


@dataclasses.dataclass
class _Recording(AbstractCapability[_RecordingDepsT]):
    """A handler keeping the last two messages after a note, recording the context and request it was handed."""

    contexts: list[RunContext[_RecordingDepsT]] = dataclasses.field(default_factory=list[RunContext[_RecordingDepsT]])
    requests: list[CompactionRequest] = dataclasses.field(default_factory=list[CompactionRequest])

    async def compact_history(
        self, ctx: RunContext[_RecordingDepsT], request: CompactionRequest
    ) -> CompactionResult | None:
        self.contexts.append(ctx)
        self.requests.append(request)
        part = CompactionPart(content='Earlier messages were left out.')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), *request.messages[-2:]], part=part, handler='recording', kept_from=1
        )


def _summarizer(prompts: list[str] | None = None, summary: str = 'the summary') -> FunctionModel:
    recorded = [] if prompts is None else prompts

    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        recorded.append(_message_text(messages[-1]))
        return ModelResponse(parts=[TextPart(content=summary)])

    return FunctionModel(summarize)


class TestCompactNow:
    """`compact_now` compacts with one strategy on a throwaway agent, as a `/compact` command does."""

    async def test_runs_a_manual_compaction_without_an_agent_run(self):
        strategy = _Recording()

        result = await compact_now(strategy, _history(3), model=TestModel())

        assert len(result) == 2
        [request] = strategy.requests
        assert request.reason == 'manual'
        assert isinstance(request.conversation_request.model, TestModel)

    async def test_resolves_a_model_name(self):
        strategy = _Recording()

        await compact_now(strategy, _history(1), model='test')

        assert isinstance(strategy.requests[0].conversation_request.model, TestModel)

    async def test_passes_deps_and_focus_through(self):
        strategy = _Recording[str]()

        await compact_now(strategy, _history(1), model=TestModel(), deps='my-deps', focus='the auth refactor')

        assert strategy.contexts[0].deps == 'my-deps'
        assert strategy.requests[0].focus == 'the auth refactor'

    async def test_returns_the_history_itself_when_the_strategy_declines(self):
        history = _history(2)

        assert await compact_now(SlidingWindowCompaction(keep_messages=40), history, model=TestModel()) is history

    async def test_a_summary_call_lands_on_the_supplied_usage(self):
        """The documented reason `usage` exists: an out-of-run summary stays on someone's counter."""
        usage = RunUsage()

        await compact_now(SummarizingCompaction(keep_messages=2), _history(4), model=TestModel(), usage=usage)

        assert usage.requests == 1
        assert usage.total_tokens > 0

    async def test_the_history_is_replaced_by_a_summary(self):
        result = await compact_now(SummarizingCompaction(keep_messages=2), _history(4), model=_summarizer())

        assert len(result) < 8
        first = result[0]
        assert isinstance(first, ModelRequest)
        assert first.parts == [
            CompactionPart(
                content='the summary', metadata={SUMMARY_METADATA_KEY: True, SUMMARY_TIME_METADATA_KEY: IsStr()}
            )
        ]

    async def test_files_the_summary_run_under_the_given_conversation(self):
        summary_conversations: set[str | None] = set()

        def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            summary_conversations.update(m.conversation_id for m in messages)
            return ModelResponse(parts=[TextPart(content='the summary')])

        await compact_now(
            SummarizingCompaction(keep_messages=1),
            _history(5),
            model=FunctionModel(summarize),
            conversation_id='conversation-1',
        )

        assert summary_conversations == {'conversation-1'}

    async def test_focus_reaches_the_summarizing_tier_of_a_tiered_strategy(self):
        prompts: list[str] = []
        tiered = TieredCompaction(
            tiers=[
                SlidingWindowCompaction(keep_messages=6),
                SummarizingCompaction(_summarizer(prompts), keep_messages=2),
            ],
            target_tokens=1,
        )

        await compact_now(tiered, _history(6), model=TestModel(), focus='the auth flow')

        [prompt] = prompts
        assert 'Give particular weight to: the auth flow' in prompt

    async def test_records_the_span_on_the_given_tracer(self):
        """As Pax's `/compact` does: the `compact_messages` span goes to `tracer`, without the agent instrumented."""
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        strategy = SlidingWindowCompaction(keep_messages=2)

        result = await compact_now(strategy, _history(4), model=TestModel(), tracer=provider.get_tracer('test'))

        [span] = [span for span in exporter.get_finished_spans() if span.name == 'compact_messages']
        assert span.attributes is not None
        assert span.attributes['pydantic_ai.compaction.strategy'] == 'sliding_window'
        assert span.attributes['pydantic_ai.compaction.reason'] == 'manual'
        assert span.attributes['pydantic_ai.compaction.handler'] == 'sliding_window'
        assert len(result) < 8

    async def test_tokenizer_is_removed(self):
        with pytest.raises(TypeError, match='tokenizer'):
            await compact_now(SlidingWindowCompaction(keep_messages=2), _history(4), model=TestModel(), tokenizer=len)  # pyright: ignore[reportCallIssue]


class TestManualCompactionSemantics:
    """`compact_now` asks for a compaction by hand: the strategy runs, and its summary failures surface."""

    async def test_a_strategy_runs_whatever_the_size(self):
        history = _history(3, filler='x' * 40)

        result = await compact_now(SlidingWindowCompaction(keep_messages=2), history, model=TestModel())

        assert len(result) < len(history), 'no threshold is consulted on a manual compaction'

    async def test_a_summary_failure_raises(self):
        def no_text(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart('lookup', {})])

        with pytest.raises(UnexpectedModelBehavior):
            await compact_now(
                SummarizingCompaction(FunctionModel(no_text), keep_messages=2), _history(4), model=TestModel()
            )

    @pytest.mark.parametrize(('reason', 'applied'), [('manual', True), ('threshold', False)])
    async def test_a_summary_that_is_not_smaller_is_only_applied_by_hand(self, reason: CompactionReason, applied: bool):
        history = _history(3, filler='x' * 40)
        strategy = SummarizingCompaction(_summarizer(summary='word ' * 2_000), keep_messages=2)

        result = await compacted(strategy, history, reason=reason)

        assert (result != history) is applied
        if applied:
            assert estimate_token_count(result) > estimate_token_count(history)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
class TestCompactNowSpan:
    """An out-of-run compaction emits the same span the in-run path does."""

    def _spans(self, capfire: CaptureLogfire) -> list[dict[str, Any]]:
        return [s for s in capfire.exporter.exported_spans_as_dict() if s['name'] == 'compact_messages']

    @pytest.mark.usefixtures('instrument_all_agents')
    async def test_emits_the_compaction_span(self, capfire: CaptureLogfire):
        await compact_now(SlidingWindowCompaction(keep_messages=2), _history(4), model=TestModel())

        [span] = self._spans(capfire)
        attributes = span['attributes']
        assert {
            key: value
            for key, value in attributes.items()
            if key.startswith('pydantic_ai.compaction.') or key == 'gen_ai.conversation.compacted'
        } == snapshot(
            {
                'gen_ai.conversation.compacted': True,
                'pydantic_ai.compaction.strategy': 'sliding_window',
                'pydantic_ai.compaction.handler': 'sliding_window',
                'pydantic_ai.compaction.reason': 'manual',
                'pydantic_ai.compaction.messages_before': 9,
                'pydantic_ai.compaction.messages_after': 5,
                'pydantic_ai.compaction.tokens_before': 810,
                'pydantic_ai.compaction.tokens_after': 314,
            }
        )

    @pytest.mark.usefixtures('instrument_all_agents')
    async def test_the_span_is_measured_with_the_strategy_tokenizer(self, capfire: CaptureLogfire):
        messages = _history(4)
        characters = sum(len(_message_text(message)) for message in messages)

        await compact_now(SlidingWindowCompaction(keep_messages=2, tokenizer=len), messages, model=TestModel())

        attributes = self._spans(capfire)[0]['attributes']
        assert attributes['pydantic_ai.compaction.tokens_before'] == characters, (
            'the 4-characters heuristic was used instead'
        )

    @pytest.mark.parametrize('instrument', [True, 'settings'], ids=['default', 'settings'])
    async def test_records_only_the_statistics_span_not_the_history(
        self, capfire: CaptureLogfire, instrument: bool | str
    ):
        """The agent `compact_now` compacts on isn't instrumented, so no run span exports the history it was given."""
        history = _history(4)

        Agent.instrument_all(True if instrument is True else InstrumentationSettings())
        try:
            await compact_now(SlidingWindowCompaction(keep_messages=2), history, model=TestModel())
        finally:
            Agent.instrument_all(False)

        spans = capfire.exporter.exported_spans_as_dict()
        assert [span['name'] for span in spans] == ['compact_messages']
        assert _message_text(history[0]) not in str(spans)

    @pytest.mark.usefixtures('instrument_all_agents')
    async def test_no_span_when_the_strategy_declines(self, capfire: CaptureLogfire):
        await compact_now(SlidingWindowCompaction(keep_messages=40), _history(3), model=TestModel())

        assert self._spans(capfire) == []

    @pytest.mark.usefixtures('instrument_all_agents')
    async def test_the_span_names_the_outer_strategy(self, capfire: CaptureLogfire):
        tiered = TieredCompaction(tiers=[SlidingWindowCompaction(keep_messages=2)], target_tokens=1)

        await compact_now(tiered, _history(6), model=TestModel(), focus='auth')

        [span] = self._spans(capfire)
        assert (
            span['attributes']['pydantic_ai.compaction.strategy'],
            span['attributes']['pydantic_ai.compaction.handler'],
        ) == (
            'tiered',
            'tiered',
        )

    async def test_an_uninstrumented_agent_records_nothing(self, capfire: CaptureLogfire):
        await compact_now(SlidingWindowCompaction(keep_messages=2), _history(4), model=TestModel())

        assert self._spans(capfire) == []


class TestNewExports:
    def test_capability_exposed_at_top_level(self):

        assert pydantic_ai_harness.ReportContextUsage is compaction.ReportContextUsage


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
            capabilities=[CompactPastMessages(3), SummarizingCompaction(keep_messages=1)],
        )

        with pytest.raises(UserError, match=r'cannot produce text\. Set `model=` on SummarizingCompaction'):
            await agent.run('go', message_history=_history(2))

    async def test_a_summarizer_model_lets_a_textless_run_compact(self):
        agent = Agent(
            _textless_model(),
            output_type=bool,
            capabilities=[
                CompactPastMessages(3),
                SummarizingCompaction(model=TestModel(custom_output_text='Summary.'), keep_messages=1),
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


class _RealtimeModel(AbstractModel):
    """A realtime model: an `AbstractModel` that isn't a request-response `Model`."""

    # Required by the ABC, never read here.
    @property
    def model_name(self) -> str:  # pragma: no cover
        return 'gpt-realtime'

    # Required by the ABC, never read here.
    @property
    def system(self) -> str:  # pragma: no cover
        return 'openai'


@pytest.mark.parametrize(
    'strategy',
    [
        pytest.param(SummarizingCompaction[None](keep_messages=1), id='summarizing'),
        pytest.param(RelevanceCompaction[None](TestModel(), keep_tokens=1), id='relevance'),
    ],
)
async def test_compact_now_refuses_a_realtime_model(strategy: AbstractCapability[None]) -> None:
    """A realtime session never compacts, so there's no request to compact a history for."""
    with pytest.raises(UserError, match='is a realtime model: a realtime session never compacts'):
        await compact_now(strategy, _history(3), model=_RealtimeModel())  # type: ignore[arg-type]

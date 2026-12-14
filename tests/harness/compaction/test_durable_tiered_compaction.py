"""Regression tests for #14743: a summarizer nested in a composing strategy is recorded as a durable operation.

A strategy nested as a `TieredCompaction` tier or in a `FallbackCompaction` chain is not registered on the
agent, so its own durable operations don't bind; the outermost composite runs a nested `SummarizingCompaction`'s
bounded summary prompts via `summarize_strategy` (and any other nested durable strategy via `compact_strategy`),
which needs the composite's `id`. A direct summarizer keeps its own `summarize` operation, and an anonymous
composition without durable operations adds no step.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Coroutine, Generator
from dataclasses import dataclass
from pathlib import Path

import pytest

try:
    from dbos import DBOS, DBOSConfig, SetWorkflowID

    from pydantic_ai.durable_exec.dbos import DBOSDurability
except ImportError:  # pragma: lax no cover
    pytest.skip('dbos not installed', allow_module_level=True)

from pydantic_ai import Agent, ModelSettings
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
    ModelFallback,
    ResolveModelId,
    durable_operation,
)
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UserError
from pydantic_ai.messages import (
    BinaryContent,
    CompactionPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestContext, ModelResolutionContext
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import RunContext
from pydantic_ai_harness.compaction import (
    ClearToolResults,
    FallbackCompaction,
    SummarizingCompaction,
    TieredCompaction,
)

pytestmark = [pytest.mark.xdist_group(name='harness-dbos')]


@pytest.fixture
def dbos(tmp_path: Path) -> Generator[DBOS, None, None]:
    config: DBOSConfig = {
        'name': 'durable_tiered_compaction',
        'system_database_url': f'sqlite:///{tmp_path / "dbos.sqlite"}',
    }
    instance = DBOS(config=config)
    DBOS.launch()
    try:
        yield instance
    finally:
        DBOS.destroy()


def _history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart('first')]),
        ModelResponse(parts=[TextPart('response')]),
        ModelRequest(parts=[UserPromptPart('second')]),
        ModelResponse(parts=[TextPart('response')]),
    ]


_summary_calls: list[str] = []


def _local_errors() -> tuple[type[Exception], type[Exception]]:
    """An exception class defined in a function, which can't be imported by name, and a subclass of it."""

    class SummaryError(Exception):
        pass

    class SummaryTimeout(SummaryError):
        pass

    return SummaryError, SummaryTimeout


_SummaryError, _SummaryTimeout = _local_errors()


class _NeedsArgs(ModelAPIError):
    """A `ModelAPIError` whose `__new__` needs an argument of its own, so it can't be rebuilt from the record."""

    def __new__(cls, model_name: str, extra: int) -> _NeedsArgs:
        return super().__new__(cls, model_name, 'needs args')

    def __init__(self, model_name: str, extra: int) -> None:
        super().__init__(model_name, 'needs args')


class _UnrebuildableError(Exception):
    """A direct `Exception` subclass whose `__new__` requires an argument, so restoring it falls through to `Exception`."""

    def __new__(cls, extra: int) -> _UnrebuildableError:
        return super().__new__(cls, f'unrebuildable {extra}')

    def __init__(self, extra: int) -> None:
        super().__init__(f'unrebuildable {extra}')


def _summarizer(
    label: str, *, fail: bool = False, error: Callable[[str], Exception] | None = None, keep_messages: int = 1
) -> SummarizingCompaction[None]:
    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        _summary_calls.append(label)
        if error is not None:
            raise error(label)
        if fail:
            raise ModelHTTPError(503, label, 'unavailable')
        return ModelResponse(parts=[TextPart(f'{label} summary')])

    return SummarizingCompaction(model=FunctionModel(summarize), keep_messages=keep_messages)


def _all_candidates_down(label: str) -> SummarizingCompaction[None]:
    """A summarizer whose `FallbackModel` candidates all fail, so it raises a `FallbackExceptionGroup`."""

    def down(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        _summary_calls.append(label)
        raise ModelHTTPError(503, label, 'unavailable')

    return SummarizingCompaction(
        model=FallbackModel(FunctionModel(down), FunctionModel(down)),
        keep_messages=1,
    )


@dataclass(kw_only=True)
class _CustomDurableStrategy(AbstractCapability[None]):
    """A non-summarizer strategy with a durable operation, routed through `compact_strategy` when nested."""

    label: str
    fail: bool = False
    decline: bool = False
    id: str | None = 'custom_durable'

    async def compact_history(self, ctx: RunContext[None], request: CompactionRequest) -> CompactionResult | None:
        return await self._run(ctx, request.messages)

    @durable_operation('run')
    async def _run(self, ctx: RunContext[None], messages: list[ModelMessage]) -> CompactionResult | None:
        _summary_calls.append(self.label)
        if self.fail:
            raise ModelAPIError(self.label, 'custom failed')
        if self.decline:
            return None
        part = CompactionPart(content=f'{self.label} custom')
        return CompactionResult(
            messages=[ModelRequest(parts=[part]), messages[-1]],
            part=part,
            handler='custom',
            kept_from=1,
        )


def _respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('done')])


def _agent(name: str, *capabilities: AbstractCapability[None]) -> Agent[None, str]:
    return Agent(
        FunctionModel(_respond),
        name=name,
        deps_type=type(None),
        capabilities=[CompactionThreshold(tokens=1), *capabilities, DBOSDurability[None]()],
    )


def _workflow(
    name: str, agent: Agent[None, str], *, compact: bool = False
) -> Callable[[], Coroutine[object, object, list[str]]]:
    @DBOS.workflow(name=name)
    async def run() -> list[str]:
        result = await agent.run('continue', message_history=_history(), compact=compact)
        return [
            part.content
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, CompactionPart) and part.content is not None
        ]

    return run


_tiered = _workflow(
    'nested_tiered',
    _agent(
        'nested_tiered',
        TieredCompaction(tiers=[ClearToolResults(), _summarizer('tier')], target_tokens=1, id='tiers'),
    ),
)
_fallback = _workflow(
    'nested_fallback',
    _agent('nested_fallback', FallbackCompaction([_summarizer('chain')], id='chain')),
)
_tiered_fallback = _workflow(
    'nested_tiered_fallback',
    _agent(
        'nested_tiered_fallback',
        TieredCompaction(
            tiers=[ClearToolResults(), FallbackCompaction([_summarizer('inner')])], target_tokens=1, id='tiers'
        ),
    ),
)
_two_tiers = _workflow(
    'nested_two_tiers',
    _agent(
        'nested_two_tiers',
        TieredCompaction(
            tiers=[_summarizer('cheap', keep_messages=3), _summarizer('strong')],
            target_tokens=1,
            id='tiers',
        ),
    ),
)
_direct = _workflow('direct_summary', _agent('direct_summary', _summarizer('direct')))
_cheap_tiers_only = _workflow(
    'cheap_tiers_only',
    _agent('cheap_tiers_only', TieredCompaction(tiers=[ClearToolResults()], target_tokens=1)),
)
_declining_summarizer = _workflow(
    'declining_summarizer',
    _agent(
        'declining_summarizer',
        TieredCompaction(tiers=[_summarizer('unused', keep_messages=20)], target_tokens=1, id='tiers'),
    ),
)
_exhausted = _workflow(
    'exhausted_fallback',
    _agent('exhausted_fallback', FallbackCompaction([_summarizer('down', fail=True)], id='chain')),
    compact=True,
)
_local_error = _workflow(
    'local_error_fallback',
    _agent(
        'local_error_fallback',
        FallbackCompaction(
            [_summarizer('timeout', error=_SummaryTimeout), _summarizer('next')],
            fallback_on=(_SummaryError,),
            id='chain',
        ),
    ),
)
_group_error = _workflow(
    'group_error_fallback',
    _agent(
        'group_error_fallback',
        FallbackCompaction([_all_candidates_down('group'), _summarizer('next')], id='chain'),
    ),
    compact=True,
)
_fallback_around_tiered = _workflow(
    'fallback_around_tiered',
    _agent(
        'fallback_around_tiered',
        FallbackCompaction(
            [
                TieredCompaction(tiers=[_summarizer('tier', fail=True)], target_tokens=1),
                _summarizer('backup'),
            ],
            id='outer',
        ),
    ),
    compact=True,
)
_needs_args = _workflow(
    'needs_args_fallback',
    _agent(
        'needs_args_fallback',
        FallbackCompaction(
            [_summarizer('odd', error=lambda label: _NeedsArgs(label, 1)), _summarizer('next')],
            id='chain',
        ),
    ),
    compact=True,
)
_unrebuildable = _workflow(
    'unrebuildable_fallback',
    _agent(
        'unrebuildable_fallback',
        FallbackCompaction(
            [_summarizer('unrebuildable', error=lambda _: _UnrebuildableError(1)), _summarizer('next')],
            fallback_on=(_UnrebuildableError,),
            id='chain',
        ),
    ),
    compact=True,
)
_custom_durable_fallback = _workflow(
    'custom_durable_fallback',
    _agent(
        'custom_durable_fallback',
        FallbackCompaction(
            [
                _CustomDurableStrategy(label='declined', decline=True),
                _CustomDurableStrategy(label='failed', fail=True),
                _CustomDurableStrategy(label='winner'),
            ],
            id='chain',
        ),
    ),
)
_anonymous_tiered = _workflow(
    'anonymous_nested_tiered',
    _agent('anonymous_nested_tiered', TieredCompaction(tiers=[_summarizer('tier')], target_tokens=1)),
)
_anonymous_fallback = _workflow(
    'anonymous_nested_fallback',
    _agent('anonymous_nested_fallback', FallbackCompaction([_summarizer('chain')])),
)

_settings_observed: list[ModelSettings | None] = []


def _respond_recording_settings(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    _settings_observed.append(info.model_settings)
    if any(
        isinstance(part, UserPromptPart) and isinstance(part.content, str) and '<messages>' in part.content
        for message in messages
        for part in message.parts
    ):
        return ModelResponse(parts=[TextPart('summary with settings')])
    return ModelResponse(parts=[TextPart('done')])


_nested_settings_agent: Agent[None, str] = Agent(
    FunctionModel(_respond_recording_settings),
    name='nested_summary_settings',
    deps_type=type(None),
    capabilities=[
        CompactionThreshold(tokens=1),
        TieredCompaction(tiers=[SummarizingCompaction(keep_messages=1)], target_tokens=1, id='tiers'),
        DBOSDurability[None](),
    ],
)


@DBOS.workflow(name='nested_summary_settings')
async def _nested_settings_workflow() -> str:
    return (
        await _nested_settings_agent.run(
            'continue',
            message_history=_history(),
            model_settings=ModelSettings(extra_headers={'x-tenant': 'acme'}, tool_choice='none', temperature=1.0),
        )
    ).output


_routed_calls: list[tuple[str, str, dict[str, str] | None]] = []


def _is_summary_prompt(messages: list[ModelMessage]) -> bool:
    return any(
        isinstance(part, UserPromptPart) and isinstance(part.content, str) and '<messages>' in part.content
        for message in messages
        for part in message.parts
    )


def _routed_model(name: str, *, fail_conversation: bool = False) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        kind = 'summary' if _is_summary_prompt(messages) else 'conversation'
        headers = info.model_settings.get('extra_headers') if info.model_settings else None
        _routed_calls.append((name, kind, dict(headers) if headers else None))
        if fail_conversation and kind == 'conversation':
            raise ModelAPIError(name, 'primary down')
        return ModelResponse(parts=[TextPart(f'{name} {kind}')])

    return FunctionModel(respond, model_name=name)


@dataclass
class _TagBackupHeaders(AbstractCapability[None]):
    """Attach endpoint-specific `extra_headers` and request compaction once `ModelFallback` routes to `backup`."""

    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if request_context.model.model_name == 'backup':
            request_context.model_settings = ModelSettings(extra_headers={'x-endpoint': 'backup'})
            ctx.request_compaction(reason='threshold')
        return request_context


def _resolve_routed_alias(_ctx: ModelResolutionContext[None], model_id: str) -> Model | None:
    if model_id == 'primary':
        return _routed_model('primary', fail_conversation=True)
    if model_id == 'backup':
        return _routed_model('backup')
    return None  # pragma: no cover


def _fallback_routed_agent(name: str, compaction: AbstractCapability[None]) -> Agent[None, str]:
    return Agent(
        'primary',
        name=name,
        deps_type=type(None),
        capabilities=[
            ResolveModelId(_resolve_routed_alias),
            ModelFallback('backup'),
            _TagBackupHeaders(),
            compaction,
            DBOSDurability[None](),
        ],
    )


_nested_fallback_routed_agent = _fallback_routed_agent(
    'fallback_routed_compaction',
    TieredCompaction(tiers=[SummarizingCompaction(keep_messages=1)], target_tokens=1, id='tiers'),
)
_direct_fallback_routed_agent = _fallback_routed_agent(
    'direct_fallback_routed_compaction', SummarizingCompaction(keep_messages=1)
)


@DBOS.workflow(name='fallback_routed_compaction')
async def _nested_fallback_routed_workflow() -> str:
    return (await _nested_fallback_routed_agent.run('continue', message_history=_history())).output


@DBOS.workflow(name='direct_fallback_routed_compaction')
async def _direct_fallback_routed_workflow() -> str:
    return (await _direct_fallback_routed_agent.run('continue', message_history=_history())).output


_hook_primary_model = _routed_model('hook_primary')
_hook_backup_model = _routed_model('hook_backup')


@dataclass
class _RouteToRegisteredBackup(AbstractCapability[None]):
    """Swap `request_context.model` to a registered model without touching `request_context.model_id`."""

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        request_context.model = _hook_backup_model
        request_context.model_settings = ModelSettings(extra_headers={'x-endpoint': 'hook-backup'})
        return request_context


_hook_routed_agent: Agent[None, str] = Agent(
    'primary',
    name='hook_routed_compaction',
    deps_type=type(None),
    capabilities=[
        _RouteToRegisteredBackup(),
        CompactionThreshold(tokens=1),
        FallbackCompaction([SummarizingCompaction(keep_messages=1)], id='chain'),
        DBOSDurability[None](models={'primary': _hook_primary_model, 'backup': _hook_backup_model}),
    ],
)


@DBOS.workflow(name='hook_routed_compaction')
async def _hook_routed_workflow() -> str:
    return (await _hook_routed_agent.run('continue', message_history=_history())).output


_TAIL_SENTINEL = 'RETAINED_TAIL_SENTINEL_NEVER_IN_SUMMARY_OP'
_bounded_prompts: list[str] = []


def _bounded_summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    prompt = ''.join(
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, str)
    )
    _bounded_prompts.append(prompt)
    return ModelResponse(parts=[TextPart(f'chunk {len(_bounded_prompts)} summary')])


def _huge_history() -> list[ModelMessage]:
    """2,000 messages plus binary attachments and a large retained tail."""
    messages: list[ModelMessage] = []
    # Older messages with bulky binary attachments (stripped from the text transcript before the op).
    for index in range(998):
        if index < 4:
            messages.append(
                ModelRequest(
                    parts=[
                        UserPromptPart(
                            [f'turn {index}', BinaryContent(data=b'B' * 8_000, media_type='application/octet-stream')]
                        )
                    ]
                )
            )
        else:
            messages.append(ModelRequest(parts=[UserPromptPart(f'turn {index} ' + 'a' * 120)]))
        messages.append(ModelResponse(parts=[TextPart(f'reply {index} ' + 'b' * 120)]))
    # Retained tail: must never appear in any recorded summary operation payload.
    messages.append(ModelRequest(parts=[UserPromptPart(f'{_TAIL_SENTINEL} ' + 'Z' * 20_000)]))
    messages.append(ModelResponse(parts=[TextPart(f'{_TAIL_SENTINEL} response ' + 'Z' * 20_000)]))
    return messages


def _bounded_summarizer() -> SummarizingCompaction[None]:
    return SummarizingCompaction(
        model=FunctionModel(_bounded_summarize, profile=ModelProfile(context_window=60_000)),
        keep_messages=4,
    )


_huge_tiered_agent = _agent(
    'huge_tiered',
    TieredCompaction(tiers=[_bounded_summarizer()], target_tokens=1, id='tiers'),
)
_huge_fallback_agent = _agent(
    'huge_fallback',
    FallbackCompaction([_bounded_summarizer()], id='chain'),
)


@DBOS.workflow(name='huge_tiered')
async def _huge_tiered() -> list[str]:
    result = await _huge_tiered_agent.run('continue', message_history=_huge_history())
    return [
        part.content
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, CompactionPart) and part.content is not None
    ]


@DBOS.workflow(name='huge_fallback')
async def _huge_fallback() -> list[str]:
    result = await _huge_fallback_agent.run('continue', message_history=_huge_history())
    return [
        part.content
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, CompactionPart) and part.content is not None
    ]


async def _run_twice(
    dbos: DBOS, workflow: Callable[[], Coroutine[object, object, list[str]]]
) -> tuple[list[str], list[str]]:
    _summary_calls.clear()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        first = await workflow()
    with SetWorkflowID(workflow_id):
        assert await workflow() == first
    steps = [step['function_name'] for step in await dbos.list_workflow_steps_async(workflow_id)]
    return first, [step for step in steps if '__capability__' in step]


async def test_tiered_records_a_nested_summarizer_as_its_summarize_strategy_step(dbos: DBOS) -> None:
    summaries, operations = await _run_twice(dbos, _tiered)

    assert summaries == ['tier summary']
    assert _summary_calls == ['tier']
    assert operations == ['nested_tiered__capability__tiers.summarize_strategy']


async def test_fallback_records_a_nested_summarizer_as_its_summarize_strategy_step(dbos: DBOS) -> None:
    summaries, operations = await _run_twice(dbos, _fallback)

    assert summaries == ['chain summary']
    assert _summary_calls == ['chain']
    assert operations == ['nested_fallback__capability__chain.summarize_strategy']


async def test_fallback_nested_in_tiered_records_under_the_outer_id(dbos: DBOS) -> None:
    summaries, operations = await _run_twice(dbos, _tiered_fallback)

    assert summaries == ['inner summary']
    assert _summary_calls == ['inner']
    assert operations == ['nested_tiered_fallback__capability__tiers.summarize_strategy']


async def test_two_summarizer_tiers_keep_escalating(dbos: DBOS) -> None:
    """The cheap tier keeps more messages, so the target of 1 token escalates to the strong tier on its result."""
    summaries, operations = await _run_twice(dbos, _two_tiers)

    assert summaries == ['strong summary']
    assert _summary_calls == ['cheap', 'strong']
    assert operations == ['nested_two_tiers__capability__tiers.summarize_strategy'] * 2


async def test_direct_summarizer_keeps_its_summarize_step(dbos: DBOS) -> None:
    summaries, operations = await _run_twice(dbos, _direct)

    assert summaries == ['direct summary']
    assert _summary_calls == ['direct']
    assert operations == ['direct_summary__capability__summarizing_compaction.summarize']


async def test_anonymous_tiers_without_durable_operations_add_no_step(dbos: DBOS) -> None:
    summaries, operations = await _run_twice(dbos, _cheap_tiers_only)

    assert summaries == []
    assert operations == []


async def test_declining_nested_summarizer_schedules_no_step(dbos: DBOS) -> None:
    """When cutoff preparation declines in workflow code, no `summarize_strategy` step is scheduled."""
    summaries, operations = await _run_twice(dbos, _declining_summarizer)

    assert summaries == []
    assert _summary_calls == []
    assert operations == []


async def test_exhausted_fallback_reraises_the_original_error_class(dbos: DBOS) -> None:
    """The failure crosses the step as data and leaves the composite as the exception the summarizer raised."""
    _summary_calls.clear()
    with SetWorkflowID(str(uuid.uuid4())):
        with pytest.raises(ModelHTTPError) as raised:
            await _exhausted()
    assert type(raised.value) is ModelHTTPError
    # The provider's body stays out of workflow history.
    assert (raised.value.status_code, raised.value.model_name, raised.value.body) == (503, 'down', None)
    assert _summary_calls == ['down']


async def test_fallback_matches_a_handled_class_that_cant_be_imported(dbos: DBOS) -> None:
    """A subclass of a `fallback_on` class defined in a function still falls back after crossing the step."""
    summaries, operations = await _run_twice(dbos, _local_error)

    assert summaries == ['next summary']
    assert _summary_calls == ['timeout', 'next']
    assert operations == ['local_error_fallback__capability__chain.summarize_strategy'] * 2


async def test_anonymous_composite_holding_a_summarizer_asks_for_an_id(dbos: DBOS) -> None:
    _summary_calls.clear()
    with SetWorkflowID(str(uuid.uuid4())):
        with pytest.raises(UserError, match=r'`TieredCompaction` holds a strategy with durable operations'):
            await _anonymous_tiered()
    with SetWorkflowID(str(uuid.uuid4())):
        with pytest.raises(UserError, match=r'`FallbackCompaction` holds a strategy with durable operations'):
            await _anonymous_fallback()
    assert _summary_calls == []


async def test_fallback_matches_an_exception_group_after_crossing_the_step(dbos: DBOS) -> None:
    """A summarizer's `FallbackExceptionGroup` crosses the step as data and is matched by `fallback_on` again."""
    summaries, operations = await _run_twice(dbos, _group_error)

    assert summaries == ['next summary']
    assert _summary_calls == ['group', 'group', 'next']
    assert operations == ['group_error_fallback__capability__chain.summarize_strategy'] * 2


async def test_an_outer_fallback_moves_on_from_a_tier_that_raised(dbos: DBOS) -> None:
    """A tier that raises inside the step is captured for the outer `FallbackCompaction`, which falls back."""
    summaries, operations = await _run_twice(dbos, _fallback_around_tiered)

    assert summaries == ['backup summary']
    assert _summary_calls == ['tier', 'backup']
    assert operations == ['fallback_around_tiered__capability__outer.summarize_strategy'] * 2


async def test_an_error_that_cant_be_rebuilt_falls_back_to_a_base_class(dbos: DBOS) -> None:
    """A `fallback_on` error whose `__new__` needs arguments is rebuilt as its nearest base the composite handles."""
    summaries, operations = await _run_twice(dbos, _needs_args)

    assert summaries == ['next summary']
    assert _summary_calls == ['odd', 'next']
    assert operations == ['needs_args_fallback__capability__chain.summarize_strategy'] * 2


async def test_non_summarizer_durable_strategy_uses_compact_strategy_step(dbos: DBOS) -> None:
    """A non-`SummarizingCompaction` durable strategy keeps using `compact_strategy` with decline and fallback."""
    summaries, operations = await _run_twice(dbos, _custom_durable_fallback)

    assert summaries == ['winner custom']
    assert _summary_calls == ['declined', 'failed', 'winner']
    assert operations == ['custom_durable_fallback__capability__chain.compact_strategy'] * 3


async def test_nested_summarizer_inherits_allowlisted_run_settings(dbos: DBOS) -> None:
    _settings_observed.clear()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await _nested_settings_workflow() == 'done'
    with SetWorkflowID(workflow_id):
        assert await _nested_settings_workflow() == 'done'

    assert _settings_observed == [
        ModelSettings(extra_headers={'x-tenant': 'acme'}, tool_choice='none'),
        ModelSettings(extra_headers={'x-tenant': 'acme'}, tool_choice='none', temperature=1.0),
    ]


async def test_nested_summarizer_records_bounded_prompts_not_full_history(dbos: DBOS) -> None:
    """A huge history is cut and chunked in workflow code; neither the retained tail nor attachments enter the step."""
    whole_history_bytes = len(ModelMessagesTypeAdapter.dump_json(_huge_history()))
    for workflow, expected_step in [
        (_huge_tiered, 'huge_tiered__capability__tiers.summarize_strategy'),
        (_huge_fallback, 'huge_fallback__capability__chain.summarize_strategy'),
    ]:
        _bounded_prompts.clear()
        summaries, operations = await _run_twice(dbos, workflow)
        assert summaries == [f'chunk {len(_bounded_prompts)} summary']
        assert len(operations) == len(_bounded_prompts) >= 2
        assert all(op == expected_step for op in operations)
        assert all(_TAIL_SENTINEL not in prompt for prompt in _bounded_prompts)
        assert all('B' * 500 not in prompt for prompt in _bounded_prompts)
        assert sum(len(prompt) for prompt in _bounded_prompts) < whole_history_bytes // 2


async def test_unrebuildable_root_error_falls_back_to_plain_exception(dbos: DBOS) -> None:
    """An unrebuildable `fallback_on` class with no handled base restores as a plain `Exception` and aborts the chain."""
    _summary_calls.clear()
    with SetWorkflowID(str(uuid.uuid4())):
        with pytest.raises(Exception) as raised:
            await _unrebuildable()
    assert type(raised.value) is Exception
    assert _summary_calls == ['unrebuildable']


@pytest.mark.parametrize('workflow', [_nested_fallback_routed_workflow, _direct_fallback_routed_workflow])
async def test_summarizer_uses_fallback_routed_model_not_initial_model_id(
    dbos: DBOS, workflow: Callable[[], Awaitable[str]]
) -> None:
    """When `ModelFallback` routes from string model A to B, a nested or direct summarizer calls B with B's headers."""
    _routed_calls.clear()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await workflow() == 'backup conversation'
    with SetWorkflowID(workflow_id):
        assert await workflow() == 'backup conversation'

    assert _routed_calls == [
        ('primary', 'conversation', None),
        ('backup', 'summary', {'x-endpoint': 'backup'}),
        ('backup', 'conversation', {'x-endpoint': 'backup'}),
    ]


async def test_nested_summarizer_uses_hook_routed_registered_model(dbos: DBOS) -> None:
    """When a hook swaps `request_context.model` to registered model B, a nested summarizer calls B, not A."""
    _routed_calls.clear()
    workflow_id = str(uuid.uuid4())
    with SetWorkflowID(workflow_id):
        assert await _hook_routed_workflow() == 'hook_backup conversation'
    with SetWorkflowID(workflow_id):
        assert await _hook_routed_workflow() == 'hook_backup conversation'

    assert _routed_calls == [
        ('hook_backup', 'summary', {'x-endpoint': 'hook-backup'}),
        ('hook_backup', 'conversation', {'x-endpoint': 'hook-backup'}),
    ]

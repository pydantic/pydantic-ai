"""Harness capability constructors take only their subject positionally.

Every other argument is keyword-only, so 1.0 doesn't freeze the field order (#12986). Until then a call that still
passes them positionally, in the order the constructor used to take them, builds the same capability with a
`HarnessDeprecationWarning`.
"""

from __future__ import annotations

import dataclasses
import inspect
import pickle
import warnings
from collections.abc import Callable
from typing import Any

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness import (
    ClampOversizedMessages,
    ClearToolResults,
    CodeMode,
    DeduplicateFileReads,
    ExaSearch,
    FileSystem,
    HarnessDeprecationWarning,
    InputGuardrail,
    Macroscope,
    Memory,
    Planning,
    RepoContext,
    ReportContextUsage,
    Shell,
    SlidingWindowCompaction,
    SpendLimits,
    StepPersistence,
    SubAgent,
    SubAgents,
    SummarizingCompaction,
    TieredCompaction,
    ToolGuardrail,
    ToolOutputLimits,
    WarnNearLimits,
)
from pydantic_ai_harness.guardrails import ToolCallInfo
from pydantic_ai_harness.memory import InMemoryMemoryStore
from pydantic_ai_harness.spend_limits import InMemorySpendStore
from pydantic_ai_harness.step_persistence import InMemoryStepStore

_MEMORY_STORE = InMemoryMemoryStore()
_STEP_STORE = InMemoryStepStore()
_SPEND_STORE = InMemorySpendStore()
_AGENT = Agent(TestModel())
_TIERS = [SlidingWindowCompaction(max_tokens=1)]


def _file_key(call: ToolCallPart) -> str | None:
    return call.tool_name


def _allow_call(call: ToolCallInfo) -> bool:
    return True


def _allow_prompt(prompt: str) -> bool:
    return True


def _usage(usage: object) -> None:
    pass


# Each case: the old positional call, the same call by keyword (with only the subject positional), and the
# arguments the old call passes positionally that are now keyword-only.
CASES = [
    pytest.param(
        lambda: FileSystem('.', None, ['*.py']),  # pyright: ignore[reportCallIssue]
        lambda: FileSystem('.', cwd=None, allowed_patterns=['*.py']),
        ('cwd', 'allowed_patterns'),
        id='FileSystem',
    ),
    pytest.param(
        lambda: Shell(None, ['ls']),  # pyright: ignore[reportCallIssue]
        lambda: Shell(cwd=None, allowed_commands=['ls']),
        ('cwd', 'allowed_commands'),
        id='Shell',
    ),
    pytest.param(
        lambda: RepoContext(None, None, ['AGENTS.md']),  # pyright: ignore[reportCallIssue]
        lambda: RepoContext(workspace_dir=None, home_dir=None, filenames=['AGENTS.md']),
        ('workspace_dir', 'home_dir', 'filenames'),
        id='RepoContext',
    ),
    pytest.param(
        lambda: SubAgents((), {}, ()),  # pyright: ignore[reportCallIssue]
        lambda: SubAgents((), models={}, agent_folders=()),
        ('models', 'agent_folders'),
        id='SubAgents',
    ),
    pytest.param(
        lambda: SubAgent(_AGENT, 'helper', 'Helps.'),  # pyright: ignore[reportCallIssue]
        lambda: SubAgent(_AGENT, name='helper', description='Helps.'),
        ('name', 'description'),
        id='SubAgent',
    ),
    pytest.param(
        lambda: Memory(_MEMORY_STORE, None, 'main', 'tenant'),  # pyright: ignore[reportCallIssue]
        lambda: Memory(_MEMORY_STORE, store_resolver=None, agent_name='main', namespace='tenant'),
        ('store_resolver', 'agent_name', 'namespace'),
        id='Memory',
    ),
    pytest.param(
        lambda: ToolOutputLimits((), {}, 'all'),  # pyright: ignore[reportCallIssue]
        lambda: ToolOutputLimits(bands=(), per_tool={}, tool_filter='all'),
        ('bands', 'per_tool', 'tool_filter'),
        id='ToolOutputLimits',
    ),
    pytest.param(
        lambda: ClearToolResults(None, 1_000, 5),  # pyright: ignore[reportCallIssue]
        lambda: ClearToolResults(max_messages=None, max_tokens=1_000, keep_pairs=5),
        ('max_messages', 'max_tokens', 'keep_pairs'),
        id='ClearToolResults',
    ),
    pytest.param(
        lambda: WarnNearLimits(10, 1_000, 2_000),  # pyright: ignore[reportCallIssue]
        lambda: WarnNearLimits(max_iterations=10, max_context_tokens=1_000, max_total_tokens=2_000),
        ('max_iterations', 'max_context_tokens', 'max_total_tokens'),
        id='WarnNearLimits',
    ),
    pytest.param(
        lambda: DeduplicateFileReads(_file_key, '[superseded]', None, 1_000),  # pyright: ignore[reportCallIssue]
        lambda: DeduplicateFileReads(
            file_key=_file_key, placeholder='[superseded]', max_messages=None, max_tokens=1_000
        ),
        ('file_key', 'placeholder', 'max_messages', 'max_tokens'),
        id='DeduplicateFileReads',
    ),
    pytest.param(
        lambda: ClampOversizedMessages(1_000, None),  # pyright: ignore[reportCallIssue]
        lambda: ClampOversizedMessages(max_part_tokens=1_000, max_part_chars=None),
        ('max_part_tokens', 'max_part_chars'),
        id='ClampOversizedMessages',
    ),
    pytest.param(
        lambda: SummarizingCompaction('test', None, 1_000, 15),  # pyright: ignore[reportCallIssue]
        lambda: SummarizingCompaction('test', max_messages=None, max_tokens=1_000, keep_messages=15),
        ('max_messages', 'max_tokens', 'keep_messages'),
        id='SummarizingCompaction',
    ),
    pytest.param(
        lambda: SlidingWindowCompaction(None, 1_000, 40),  # pyright: ignore[reportCallIssue]
        lambda: SlidingWindowCompaction(max_messages=None, max_tokens=1_000, keep_messages=40),
        ('max_messages', 'max_tokens', 'keep_messages'),
        id='SlidingWindowCompaction',
    ),
    pytest.param(
        lambda: TieredCompaction(_TIERS, 100, len),  # pyright: ignore[reportCallIssue]
        lambda: TieredCompaction(_TIERS, target_tokens=100, tokenizer=len),
        ('target_tokens', 'tokenizer'),
        id='TieredCompaction',
    ),
    pytest.param(
        lambda: ReportContextUsage(None, 100_000),  # pyright: ignore[reportCallIssue]
        lambda: ReportContextUsage(on_usage=None, context_window=100_000),
        ('on_usage', 'context_window'),
        id='ReportContextUsage',
    ),
    pytest.param(
        lambda: Planning('Plan first.', None),  # pyright: ignore[reportCallIssue]
        lambda: Planning(guidance='Plan first.', cache_ttl=None),
        ('guidance', 'cache_ttl'),
        id='Planning',
    ),
    pytest.param(
        lambda: StepPersistence(_STEP_STORE, 'researcher'),  # pyright: ignore[reportCallIssue]
        lambda: StepPersistence(_STEP_STORE, agent_name='researcher'),
        ('agent_name',),
        id='StepPersistence',
    ),
    pytest.param(
        lambda: ExaSearch(3, 1_000),  # pyright: ignore[reportCallIssue]
        lambda: ExaSearch(max_results=3, max_text_chars=1_000),
        ('max_results', 'max_text_chars'),
        id='ExaSearch',
    ),
    pytest.param(
        lambda: SpendLimits((), _SPEND_STORE),  # pyright: ignore[reportCallIssue]
        lambda: SpendLimits((), store=_SPEND_STORE),
        ('store',),
        id='SpendLimits',
    ),
    pytest.param(
        lambda: CodeMode('all', 5),  # pyright: ignore[reportCallIssue]
        lambda: CodeMode('all', max_retries=5),
        ('max_retries',),
        id='CodeMode',
    ),
    pytest.param(
        lambda: ToolGuardrail(_allow_call, None, ['search']),  # pyright: ignore[reportCallIssue]
        lambda: ToolGuardrail(_allow_call, result_guard=None, tools=['search']),
        ('result_guard', 'tools'),
        id='ToolGuardrail',
    ),
    pytest.param(
        lambda: InputGuardrail(_allow_prompt, True),  # pyright: ignore[reportCallIssue]
        lambda: InputGuardrail(_allow_prompt, parallel=True),
        ('parallel',),
        id='InputGuardrail',
    ),
    pytest.param(
        lambda: Macroscope('main', 'macroscope'),  # pyright: ignore[reportCallIssue]
        lambda: Macroscope(base='main', command='macroscope'),
        ('base', 'command'),
        id='Macroscope',
    ),
]


def _init_values(instance: Any) -> dict[str, object]:
    return {f.name: getattr(instance, f.name) for f in dataclasses.fields(instance) if f.init}


@pytest.mark.parametrize(('positional', 'keyword', 'names'), CASES)
def test_a_positional_call_warns_and_builds_the_keyword_call(
    positional: Callable[[], object], keyword: Callable[[], object], names: tuple[str, ...]
) -> None:
    with pytest.warns(HarnessDeprecationWarning) as caught:
        built = positional()
    listed = ', '.join(f'`{name}`' for name in names)
    owner = type(built).__name__
    pronoun = 'it' if len(names) == 1 else 'them'
    assert [(str(w.message), w.filename) for w in caught] == [
        (
            f'Passing {listed} positionally to `{owner}` is deprecated; pass {pronoun} by keyword. '
            'Positional arguments will stop working in 1.0.',
            __file__,
        )
    ]
    assert _init_values(built) == _init_values(keyword())


@pytest.mark.parametrize(('positional', 'keyword', 'names'), CASES)
def test_a_keyword_call_does_not_warn(
    positional: Callable[[], object], keyword: Callable[[], object], names: tuple[str, ...]
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        keyword()


@pytest.mark.parametrize(
    ('construct', 'field', 'value'),
    [
        pytest.param(lambda: Shell('.'), 'cwd', '.', id='Shell'),  # pyright: ignore[reportCallIssue]
        pytest.param(lambda: FileSystem('.', '.'), 'cwd', '.', id='FileSystem'),  # pyright: ignore[reportCallIssue]
        pytest.param(lambda: RepoContext('.'), 'workspace_dir', '.', id='RepoContext'),  # pyright: ignore[reportCallIssue]
        pytest.param(lambda: ReportContextUsage(_usage), 'on_usage', _usage, id='ReportContextUsage'),  # pyright: ignore[reportCallIssue]
        pytest.param(lambda: Macroscope(None, 'macroscope', '.'), 'cwd', '.', id='Macroscope'),  # pyright: ignore[reportCallIssue]
        pytest.param(lambda: Planning(None, '5m'), 'cache_ttl', '5m', id='Planning'),  # pyright: ignore[reportCallIssue]
        pytest.param(
            lambda: SpendLimits((), _SPEND_STORE, None, _usage),  # pyright: ignore[reportCallIssue]
            'on_spend',
            _usage,
            id='SpendLimits',
        ),
        pytest.param(
            lambda: SubAgents((), {}, None, {}, None, True, True),  # pyright: ignore[reportCallIssue]
            'inherit_tools',
            True,
            id='SubAgents',
        ),
    ],
)
def test_a_positional_argument_cannot_shift_onto_the_next_field(
    construct: Callable[[], object], field: str, value: object
) -> None:
    """A positional argument in a deprecated parameter's slot lands in that parameter, never in the one after it.

    #12997 removes these parameters at 1.0. Their names stay in each class's recorded positional order, so from then
    on the same call raises `TypeError` instead of rebinding the argument to the next field.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', HarnessDeprecationWarning)
        assert getattr(construct(), field) == value


def test_a_positional_and_keyword_value_for_one_argument_raises() -> None:
    with pytest.raises(TypeError, match="ClearToolResults\\(\\) got multiple values for argument 'max_messages'"):
        ClearToolResults(10, max_messages=20)  # pyright: ignore[reportCallIssue]


def test_more_positional_arguments_than_the_old_order_took_raise() -> None:
    with pytest.raises(TypeError, match='positional argument'):
        TieredCompaction(_TIERS, 100, len, None)  # pyright: ignore[reportCallIssue]


def test_the_signature_is_keyword_only_after_the_subject() -> None:
    assert [
        name
        for name, parameter in inspect.signature(SummarizingCompaction).parameters.items()
        if parameter.kind is not parameter.KEYWORD_ONLY
    ] == ['model']
    assert [
        name
        for name, parameter in inspect.signature(SubAgent).parameters.items()
        if parameter.kind is not parameter.KEYWORD_ONLY
    ] == ['agent']


def test_replace_and_pickle_keep_working() -> None:
    capability = ClearToolResults(max_messages=10)
    assert dataclasses.replace(capability, max_tokens=500).max_tokens == 500
    assert pickle.loads(pickle.dumps(capability)) == capability


def test_spec_loading_passes_the_subject_positionally_and_the_rest_by_keyword() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert FileSystem.from_spec('.') == FileSystem('.')
        assert ClearToolResults.from_spec(max_messages=4) == ClearToolResults(max_messages=4)
        Agent.from_spec(
            {'model': 'test', 'capabilities': [{'FileSystem': '.'}, {'ClearToolResults': {'max_messages': 4}}]},
            custom_capability_types=[FileSystem, ClearToolResults],
        )

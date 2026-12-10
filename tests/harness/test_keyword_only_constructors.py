"""Harness capability constructors take only their subject positionally (#12986)."""

from __future__ import annotations

import dataclasses
import inspect
import pickle
import warnings
from collections.abc import Callable

import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness import (
    ClampOversizedMessages,
    ClearToolResults,
    CodeMode,
    Coder,
    DeduplicateFileReads,
    ExaSearch,
    FileSystem,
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
    WarnOnCacheBusts,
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
    raise NotImplementedError


def _allow_call(call: ToolCallInfo) -> bool:
    raise NotImplementedError


def _allow_prompt(prompt: str) -> bool:
    raise NotImplementedError


@dataclasses.dataclass(frozen=True)
class _Case:
    name: str
    positional: Callable[[], object]
    keyword: Callable[[], object]


# Each case: a call passing keyword-only arguments positionally, and the same call by keyword.
CASES: tuple[_Case, ...] = (
    _Case(
        'FileSystem',
        lambda: FileSystem('.', ['*.py']),  # pyright: ignore[reportCallIssue]
        lambda: FileSystem('.', allowed_patterns=['*.py']),
    ),
    _Case(
        'Shell',
        lambda: Shell(['ls']),  # pyright: ignore[reportCallIssue]
        lambda: Shell(allowed_commands=['ls']),
    ),
    _Case(
        'RepoContext',
        lambda: RepoContext(None, ['AGENTS.md']),  # pyright: ignore[reportCallIssue]
        lambda: RepoContext(home_dir=None, filenames=['AGENTS.md']),
    ),
    _Case(
        'SubAgents',
        lambda: SubAgents((), {}, ()),  # pyright: ignore[reportCallIssue]
        lambda: SubAgents[None]((), models={}, agent_folders=()),
    ),
    _Case(
        'SubAgent',
        lambda: SubAgent(_AGENT, 'helper', 'Helps.'),  # pyright: ignore[reportCallIssue]
        lambda: SubAgent(_AGENT, name='helper', description='Helps.'),
    ),
    _Case(
        'Memory',
        lambda: Memory(_MEMORY_STORE, None, 'main', 'tenant'),  # pyright: ignore[reportCallIssue]
        lambda: Memory(_MEMORY_STORE, store_resolver=None, agent_name='main', namespace='tenant'),
    ),
    _Case(
        'ToolOutputLimits',
        lambda: ToolOutputLimits((), {}, 'all'),  # pyright: ignore[reportCallIssue]
        lambda: ToolOutputLimits(bands=(), per_tool={}, tool_filter='all'),
    ),
    _Case(
        'ClearToolResults',
        lambda: ClearToolResults(None, 1_000, 5),  # pyright: ignore[reportCallIssue]
        lambda: ClearToolResults(max_messages=None, max_tokens=1_000, keep_pairs=5),
    ),
    _Case(
        'WarnNearLimits',
        lambda: WarnNearLimits(10, 1_000, 2_000),  # pyright: ignore[reportCallIssue]
        lambda: WarnNearLimits(max_iterations=10, max_context_tokens=1_000, max_total_tokens=2_000),
    ),
    _Case(
        'DeduplicateFileReads',
        lambda: DeduplicateFileReads(_file_key, '[superseded]', None, 1_000),  # pyright: ignore[reportCallIssue]
        lambda: DeduplicateFileReads(
            file_key=_file_key, placeholder='[superseded]', max_messages=None, max_tokens=1_000
        ),
    ),
    _Case(
        'ClampOversizedMessages',
        lambda: ClampOversizedMessages(1_000, None),  # pyright: ignore[reportCallIssue]
        lambda: ClampOversizedMessages(max_part_tokens=1_000, max_part_chars=None),
    ),
    _Case(
        'SummarizingCompaction',
        lambda: SummarizingCompaction('test', None, 1_000, 15),  # pyright: ignore[reportCallIssue]
        lambda: SummarizingCompaction('test', max_messages=None, max_tokens=1_000, keep_messages=15),
    ),
    _Case(
        'SlidingWindowCompaction',
        lambda: SlidingWindowCompaction(None, 1_000, 40),  # pyright: ignore[reportCallIssue]
        lambda: SlidingWindowCompaction(max_messages=None, max_tokens=1_000, keep_messages=40),
    ),
    _Case(
        'TieredCompaction',
        lambda: TieredCompaction(_TIERS, 100, len),  # pyright: ignore[reportCallIssue]
        lambda: TieredCompaction(_TIERS, target_tokens=100, tokenizer=len),
    ),
    _Case(
        'ReportContextUsage',
        lambda: ReportContextUsage(100_000),  # pyright: ignore[reportCallIssue]
        lambda: ReportContextUsage(context_window=100_000),
    ),
    _Case(
        'Planning',
        lambda: Planning('Plan first.'),  # pyright: ignore[reportCallIssue]
        lambda: Planning(guidance='Plan first.'),
    ),
    _Case(
        'StepPersistence',
        lambda: StepPersistence(_STEP_STORE, 'researcher'),  # pyright: ignore[reportCallIssue]
        lambda: StepPersistence(_STEP_STORE, agent_name='researcher'),
    ),
    _Case(
        'ExaSearch',
        lambda: ExaSearch(3, 1_000),  # pyright: ignore[reportCallIssue]
        lambda: ExaSearch(max_results=3, max_text_chars=1_000),
    ),
    _Case(
        'SpendLimits',
        lambda: SpendLimits((), _SPEND_STORE),  # pyright: ignore[reportCallIssue]
        lambda: SpendLimits[None]((), store=_SPEND_STORE),
    ),
    _Case(
        'CodeMode',
        lambda: CodeMode('all', 5),  # pyright: ignore[reportCallIssue]
        lambda: CodeMode('all', max_retries=5),
    ),
    _Case(
        'ToolGuardrail',
        lambda: ToolGuardrail(_allow_call, None, ['search']),  # pyright: ignore[reportCallIssue]
        lambda: ToolGuardrail(_allow_call, result_guard=None, tools=['search']),
    ),
    _Case(
        'InputGuardrail',
        lambda: InputGuardrail(_allow_prompt, True),  # pyright: ignore[reportCallIssue]
        lambda: InputGuardrail(_allow_prompt, parallel=True),
    ),
    _Case(
        'Macroscope',
        lambda: Macroscope('main', 'macroscope'),  # pyright: ignore[reportCallIssue]
        lambda: Macroscope(base='main', command='macroscope'),
    ),
    _Case(
        'Coder',
        lambda: Coder('elsewhere'),  # pyright: ignore[reportCallIssue]
        lambda: Coder(working_dir='elsewhere'),
    ),
    _Case(
        'WarnOnCacheBusts',
        lambda: WarnOnCacheBusts(0.25),  # pyright: ignore[reportCallIssue]
        lambda: WarnOnCacheBusts(min_missed_ratio=0.25),
    ),
)


@pytest.mark.parametrize('case', [pytest.param(case, id=case.name) for case in CASES])
def test_a_positional_call_raises(case: _Case) -> None:
    with pytest.raises(TypeError, match='positional argument'):
        case.positional()


@pytest.mark.parametrize('keyword', [pytest.param(case.keyword, id=case.name) for case in CASES])
def test_a_keyword_call_does_not_warn(keyword: Callable[[], object]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        keyword()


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

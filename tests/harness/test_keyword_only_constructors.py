"""Harness capability constructors take only their subject positionally.

Every other argument is keyword-only, so 1.0 doesn't freeze the field order (#12986). Until then a call that still
passes them positionally, in the order the constructor used to take them, builds the same capability with a
`HarnessDeprecationWarning`, as long as each of those fields still exists. An argument in the slot of a removed
trigger field (such as `max_messages`) raises a `TypeError` pointing at `CompactionThreshold` instead.
"""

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
_TIERS = [SlidingWindowCompaction()]


def _file_key(call: ToolCallPart) -> str | None:
    raise NotImplementedError


def _allow_call(call: ToolCallInfo) -> bool:
    raise NotImplementedError


def _allow_prompt(prompt: str) -> bool:
    raise NotImplementedError


def _usage(usage: object) -> None:
    raise NotImplementedError


@dataclasses.dataclass(frozen=True)
class _Case:
    name: str
    positional: Callable[[], object]
    keyword: Callable[[], object]
    names: tuple[str, ...]


# Each case: the old positional call, the same call by keyword (with only the subject positional), and the
# arguments the old call passes positionally that are now keyword-only.
CASES: tuple[_Case, ...] = (
    _Case(
        'FileSystem',
        lambda: FileSystem('.', None, ['*.py']),  # pyright: ignore[reportCallIssue]
        lambda: FileSystem('.', cwd=None, allowed_patterns=['*.py']),
        ('cwd', 'allowed_patterns'),
    ),
    _Case(
        'Shell',
        lambda: Shell(None, ['ls']),  # pyright: ignore[reportCallIssue]
        lambda: Shell(cwd=None, allowed_commands=['ls']),
        ('cwd', 'allowed_commands'),
    ),
    _Case(
        'RepoContext',
        lambda: RepoContext(None, None, ['AGENTS.md']),  # pyright: ignore[reportCallIssue]
        lambda: RepoContext(workspace_dir=None, home_dir=None, filenames=['AGENTS.md']),
        ('workspace_dir', 'home_dir', 'filenames'),
    ),
    _Case(
        'SubAgents',
        lambda: SubAgents((), {}, ()),  # pyright: ignore[reportCallIssue]
        lambda: SubAgents[None]((), models={}, agent_folders=()),
        ('models', 'agent_folders'),
    ),
    _Case(
        'SubAgent',
        lambda: SubAgent(_AGENT, 'helper', 'Helps.'),  # pyright: ignore[reportCallIssue]
        lambda: SubAgent(_AGENT, name='helper', description='Helps.'),
        ('name', 'description'),
    ),
    _Case(
        'Memory',
        lambda: Memory(_MEMORY_STORE, None, 'main', 'tenant'),  # pyright: ignore[reportCallIssue]
        lambda: Memory(_MEMORY_STORE, store_resolver=None, agent_name='main', namespace='tenant'),
        ('store_resolver', 'agent_name', 'namespace'),
    ),
    _Case(
        'ToolOutputLimits',
        lambda: ToolOutputLimits((), {}, 'all'),  # pyright: ignore[reportCallIssue]
        lambda: ToolOutputLimits(bands=(), per_tool={}, tool_filter='all'),
        ('bands', 'per_tool', 'tool_filter'),
    ),
    _Case(
        'WarnNearLimits',
        lambda: WarnNearLimits(10, 1_000, 2_000),  # pyright: ignore[reportCallIssue]
        lambda: WarnNearLimits(max_iterations=10, max_context_tokens=1_000, max_total_tokens=2_000),
        ('max_iterations', 'max_context_tokens', 'max_total_tokens'),
    ),
    _Case(
        'DeduplicateFileReads',
        lambda: DeduplicateFileReads(_file_key, '[superseded]'),  # pyright: ignore[reportCallIssue]
        lambda: DeduplicateFileReads(file_key=_file_key, placeholder='[superseded]'),
        ('file_key', 'placeholder'),
    ),
    _Case(
        'ClampOversizedMessages',
        lambda: ClampOversizedMessages(1_000, None),  # pyright: ignore[reportCallIssue]
        lambda: ClampOversizedMessages(max_part_tokens=1_000, max_part_chars=None),
        ('max_part_tokens', 'max_part_chars'),
    ),
    _Case(
        'TieredCompaction',
        lambda: TieredCompaction(_TIERS, 100, len),  # pyright: ignore[reportCallIssue]
        lambda: TieredCompaction(_TIERS, target_tokens=100, tokenizer=len),
        ('target_tokens', 'tokenizer'),
    ),
    _Case(
        'ReportContextUsage',
        lambda: ReportContextUsage(None, 100_000),  # pyright: ignore[reportCallIssue]
        lambda: ReportContextUsage(on_usage=None, context_window=100_000),
        ('on_usage', 'context_window'),
    ),
    _Case(
        'Planning',
        lambda: Planning('Plan first.', None),  # pyright: ignore[reportCallIssue]
        lambda: Planning(guidance='Plan first.', cache_ttl=None),
        ('guidance', 'cache_ttl'),
    ),
    _Case(
        'StepPersistence',
        lambda: StepPersistence(_STEP_STORE, 'researcher'),  # pyright: ignore[reportCallIssue]
        lambda: StepPersistence(_STEP_STORE, agent_name='researcher'),
        ('agent_name',),
    ),
    _Case(
        'ExaSearch',
        lambda: ExaSearch(3, 1_000),  # pyright: ignore[reportCallIssue]
        lambda: ExaSearch(max_results=3, max_text_chars=1_000),
        ('max_results', 'max_text_chars'),
    ),
    _Case(
        'SpendLimits',
        lambda: SpendLimits((), _SPEND_STORE),  # pyright: ignore[reportCallIssue]
        lambda: SpendLimits[None]((), store=_SPEND_STORE),
        ('store',),
    ),
    _Case(
        'CodeMode',
        lambda: CodeMode('all', 5),  # pyright: ignore[reportCallIssue]
        lambda: CodeMode('all', max_retries=5),
        ('max_retries',),
    ),
    _Case(
        'ToolGuardrail',
        lambda: ToolGuardrail(_allow_call, None, ['search']),  # pyright: ignore[reportCallIssue]
        lambda: ToolGuardrail(_allow_call, result_guard=None, tools=['search']),
        ('result_guard', 'tools'),
    ),
    _Case(
        'InputGuardrail',
        lambda: InputGuardrail(_allow_prompt, True),  # pyright: ignore[reportCallIssue]
        lambda: InputGuardrail(_allow_prompt, parallel=True),
        ('parallel',),
    ),
    _Case(
        'Macroscope',
        lambda: Macroscope('main', 'macroscope'),  # pyright: ignore[reportCallIssue]
        lambda: Macroscope(base='main', command='macroscope'),
        ('base', 'command'),
    ),
)


def _init_values(instance: object) -> dict[str, object]:
    assert dataclasses.is_dataclass(instance) and not isinstance(instance, type)
    return {f.name: getattr(instance, f.name) for f in dataclasses.fields(instance) if f.init}


@pytest.mark.parametrize('case', [pytest.param(case, id=case.name) for case in CASES])
def test_a_positional_call_warns_and_builds_the_keyword_call(case: _Case) -> None:
    with pytest.warns(HarnessDeprecationWarning) as caught:
        built = case.positional()
    listed = ', '.join(f'`{name}`' for name in case.names)
    owner = type(built).__name__
    pronoun = 'it' if len(case.names) == 1 else 'them'
    assert [(str(w.message), w.filename) for w in caught] == [
        (
            f'Passing {listed} positionally to `{owner}` is deprecated; pass {pronoun} by keyword. '
            'Positional arguments will stop working in 1.0.',
            __file__,
        )
    ]
    assert _init_values(built) == _init_values(case.keyword())


@pytest.mark.parametrize('keyword', [pytest.param(case.keyword, id=case.name) for case in CASES])
def test_a_keyword_call_does_not_warn(keyword: Callable[[], object]) -> None:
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


@pytest.mark.parametrize(
    'construct',
    [
        pytest.param(lambda: ClearToolResults(None), id='ClearToolResults'),  # pyright: ignore[reportCallIssue]
        pytest.param(lambda: SlidingWindowCompaction(None), id='SlidingWindowCompaction'),  # pyright: ignore[reportCallIssue]
        pytest.param(lambda: SummarizingCompaction('test', None), id='SummarizingCompaction'),  # pyright: ignore[reportCallIssue]
    ],
)
def test_a_positional_argument_in_a_removed_slot_raises(construct: Callable[[], object]) -> None:
    """A positional argument in the slot of a removed trigger field raises instead of landing in the next field."""
    with pytest.raises(TypeError, match='positional argument for `max_messages`, which it no longer takes'):
        construct()


@pytest.mark.parametrize(
    'construct, message',
    [
        # `Shell` records its arguments in `__new__`, which checks them first.
        pytest.param(lambda: Shell(None, cwd='.'), "Shell\\(\\) got multiple values for argument 'cwd'", id='Shell'),  # pyright: ignore[reportCallIssue]
        # `CodeMode` doesn't, so its `__init__` shim checks a positional it moved to keyword-only.
        pytest.param(
            lambda: CodeMode(None, 1, max_retries=1),  # pyright: ignore[reportCallIssue]
            "CodeMode\\(\\) got multiple values for argument 'max_retries'",
            id='CodeMode',
        ),
    ],
)
def test_a_positional_and_keyword_value_for_one_argument_raises(construct: Callable[[], object], message: str) -> None:
    with pytest.raises(TypeError, match=message):
        construct()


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
    capability = ClearToolResults(keep_pairs=10)
    assert dataclasses.replace(capability, keep_pairs=5).keep_pairs == 5
    assert pickle.loads(pickle.dumps(capability)) == capability


def test_spec_loading_passes_the_subject_positionally_and_the_rest_by_keyword() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert FileSystem.from_spec('.') == FileSystem('.')
        assert ClearToolResults.from_spec(keep_pairs=4) == ClearToolResults(keep_pairs=4)
        Agent.from_spec(
            {'model': 'test', 'capabilities': [{'FileSystem': '.'}, {'ClearToolResults': {'keep_pairs': 4}}]},
            custom_capability_types=[FileSystem, ClearToolResults],
        )


def test_a_subclass_without_new_positional_fields_keeps_the_positional_shim() -> None:
    @dataclasses.dataclass
    class SubShell(Shell[None]):
        pass

    @dataclasses.dataclass
    class TaggedShell(Shell[None]):
        _: dataclasses.KW_ONLY
        tag: str = 'default'

    class PlainSubShell(Shell[None]):
        pass

    # Signature stays keyword-only both before and after lazy wrapping.
    assert [name for name, p in inspect.signature(SubShell).parameters.items() if p.kind is not p.KEYWORD_ONLY] == []
    assert 'tag' in inspect.signature(TaggedShell).parameters

    with pytest.warns(HarnessDeprecationWarning) as caught:
        sub = SubShell(None, ['ls'])  # pyright: ignore[reportCallIssue]
    assert [(str(w.message), w.filename) for w in caught] == [
        (
            'Passing `cwd`, `allowed_commands` positionally to `SubShell` is deprecated; pass them by keyword. '
            'Positional arguments will stop working in 1.0.',
            __file__,
        )
    ]
    assert sub == SubShell(cwd=None, allowed_commands=['ls'])
    assert [name for name, p in inspect.signature(SubShell).parameters.items() if p.kind is not p.KEYWORD_ONLY] == []

    with pytest.warns(HarnessDeprecationWarning) as caught:
        tagged = TaggedShell(None, ['ls'], tag='x')  # pyright: ignore[reportCallIssue]
    assert [(str(w.message), w.filename) for w in caught] == [
        (
            'Passing `cwd`, `allowed_commands` positionally to `TaggedShell` is deprecated; pass them by keyword. '
            'Positional arguments will stop working in 1.0.',
            __file__,
        )
    ]
    assert tagged == TaggedShell(cwd=None, allowed_commands=['ls'], tag='x')

    with pytest.warns(HarnessDeprecationWarning) as caught:
        plain = PlainSubShell(None, ['ls'])  # pyright: ignore[reportCallIssue]
    assert [(str(w.message), w.filename) for w in caught] == [
        (
            'Passing `cwd`, `allowed_commands` positionally to `PlainSubShell` is deprecated; pass them by keyword. '
            'Positional arguments will stop working in 1.0.',
            __file__,
        )
    ]
    assert plain == PlainSubShell(cwd=None, allowed_commands=['ls'])


def test_construction_warnings_report_the_caller_for_direct_and_subclass_calls() -> None:
    @dataclasses.dataclass
    class SubShell(Shell[None]):
        pass

    @dataclasses.dataclass
    class ExtraShell(Shell[None]):
        tag: str = 'default'

    @dataclasses.dataclass
    class ExtraCodeMode(CodeMode[None]):
        mount_mode: str | None = None

    class VarArgsShell(Shell[None]):
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            super().__init__()

    # A subclass with its own positional field keeps its signature and does not hijack its own field.
    assert [name for name, p in inspect.signature(ExtraShell).parameters.items() if p.kind is not p.KEYWORD_ONLY] == [
        'tag'
    ]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert ExtraShell('custom').tag == 'custom'
        assert isinstance(VarArgsShell('ignored'), VarArgsShell)

    def legacy_os(name: object, args: object, kwargs: object) -> object:
        raise NotImplementedError

    # Every lambda sits on its own line, so checking `w.lineno == build.__code__.co_firstlineno`
    # catches an off-by-one `stacklevel` in either direction (into `_warn.py` or up to `build()`).
    calls: tuple[Callable[[], object], ...] = (
        lambda: Shell(cwd='.'),
        lambda: SubShell(cwd='.'),
        lambda: ExtraShell(cwd='.'),
        lambda: CodeMode(os_access=legacy_os),
        lambda: ExtraCodeMode(os_access=legacy_os),
        lambda: CodeMode(monty_sandbox_url='http://example.test'),
        lambda: ExtraCodeMode(monty_sandbox_url='http://example.test'),
        lambda: CodeMode(resource_limits={'max_duration_secs': 1}),
        lambda: ExtraCodeMode(resource_limits={'max_duration_secs': 1}),
        lambda: SummarizingCompaction(summary_prompt='missing placeholder'),
        lambda: SubAgents([SubAgent(_AGENT, name='helper')], inherit_tools=True),
    )
    for build in calls:
        with pytest.warns(HarnessDeprecationWarning) as caught:
            build()
        assert [(w.filename, w.lineno) for w in caught] == [(__file__, build.__code__.co_firstlineno)]

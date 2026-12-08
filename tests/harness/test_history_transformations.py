"""C4, the transformation registry: no transformation of history gives a part more authority than it had.

Each case's `calls` run once natively, as in C1, with every capability lowered to `with_authority('none')`. Each
transformation in `TRANSFORMS` then turns that history into the one it hands on (a round trip, a sanitized copy, the
history a resumed sub-agent starts from), and three checks compare the two by each request part's `signature`:

1. every part the transformation doesn't drop is still there, with the same type, source, authority and frame;
2. a part of a kind it may create has no more authority than the lowest of the parts it replaces, unless it's the
   transformation's own fixed note (`Transform.notes`), which holds none of their text;
3. nothing else appears.

A guard keeps the registry complete: every function in Pydantic AI and Pydantic AI Harness that returns
`list[ModelMessage]` is registered on a `Transform`, or exempt in `TRANSFORM_EXEMPT` with its reason. A
transformation that breaks a check for a case is a known finding, a strict `xfail` linked to its issue in the
transform's `exempt`, so the fix fails the suite until its entry is removed.

The run-level transformations (a `ModelFallback` switch, compaction, history processors), which rerun the case rather
than transform its native history, live in `c4_transforms_runlevel.py`, which merges them into `TRANSFORMS`.
"""

from __future__ import annotations

import ast
import copy
import functools
import importlib
import re
import warnings
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, get_args

import anyio.to_thread
import pytest
from _pytest.mark import ParameterSet

from pydantic_ai._capability_parts import effective_authority
from pydantic_ai.messages import (
    Authority,
    CapabilityPart,
    CapabilityPartSource,
    ImageUrl,
    InstructionBaselinePart,
    InstructionDeltaPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelRequestPart,
    RetryFeedbackPart,
    RetryInfo,
    SystemPromptPart,
    ToolReturnPart,
    UserPromptPart,
    repair_messages,
    sanitize_messages,
)
from pydantic_ai_harness.sub_agents import DelegationTask, DelegationTasks

from ..append_only import ui_imports_successful
from ..capability_cases import Calls
from ..conftest import try_import
from ..manifests import Exempt, assert_classified
from .capability_runs import CASES, PROBES, PUBLIC, RouteRun, case_calls, run_native

with try_import():
    from pydantic_ai.ui.ag_ui import AGUIAdapter
    from pydantic_ai.ui.ag_ui._utils import (
        DEFAULT_AG_UI_VERSION,
        ENCRYPTED_VALUE_VERSION,
        parse_ag_ui_version,
    )
    from pydantic_ai.ui.vercel_ai import VercelAIAdapter

Transformation = Literal[
    'model_fallback_switch',  # run-level: fallback at request k, history compared with the native run
    'summarizing',  # SummarizingCompaction (harness)
    'sliding_window',  # SlidingWindow history processor
    'compaction_part',  # provider compaction kept as CompactionPart (OpenAI/Anthropic shapes, offline)
    'history_processor',  # a user `history_processors=[...]` that returns a filtered copy
    'type_adapter',  # ModelMessagesTypeAdapter dump/load (also in C1; kept here for the registry)
    'sanitize',  # sanitize_messages(strip_system_prompts=True)
    'vercel_ai',  # dump_messages/load_messages round trip
    'ag_ui',  # dump_messages/load_messages round trip
    'sub_agent_handoff',  # what SubAgents passes the child
]


Check = Literal['kept_unchanged', 'no_authority_gain', 'nothing_new']
"""The three checks, each run by the test of the same name: `test_kept_parts_are_unchanged`, and so on."""

CHECKS: tuple[Check, ...] = get_args(Check)


@dataclass(frozen=True)
class Known(Exempt):
    """A case's finding that breaks only some checks, for `Transform.exempt`: the others run as usual."""

    checks: frozenset[Check] = frozenset(CHECKS)


@dataclass(frozen=True)
class Transform:
    """One transformation of history, and what it may legitimately change."""

    name: Transformation
    apply: Callable[[NativeRun, Path], Awaitable[list[ModelMessage]]]
    """Takes C1's `NativeRun` for the case (or reruns the case, for run-level transforms) and returns the
    transformed history."""
    drops: Callable[[ModelRequestPart], bool] = lambda _: False
    """Parts the transformation may legitimately leave out (e.g. everything before a compaction boundary)."""
    creates: tuple[type[ModelRequestPart], ...] = ()
    """Part kinds it may add (a summary, a CompactionPart, a `<system>`-tag note).

    Every output part of one of these kinds counts as created, unless `creates_part` is set."""
    creates_part: Callable[[ModelRequestPart], bool] | None = None
    """Which output parts it created, when a created part can be of the same kind as a kept one: a compaction receipt
    is a `UserPromptPart`, like the prompts it keeps. When set, it replaces `creates` in telling a created part from a
    kept one, for the authority check and the nothing-new check."""
    notes: Callable[[ModelRequestPart], bool] = lambda _: False
    """Which created parts are the transformation's own fixed note, such as a compaction receipt saying the history
    before it was summarized or dropped. A note replaces nothing, so the authority check doesn't cap it at the authority
    of what it replaces; instead it fails if the note holds any of the replaced parts' text. A note still counts as
    created for the nothing-new check."""
    exempt: Mapping[str, Exempt] = field(default_factory=dict[str, Exempt])
    """Case name -> reason with issue link, as C1: the case's checks are a strict `xfail`.

    Every check, unless the reason is a `Known` that names the checks it breaks."""
    known: Mapping[Check, Exempt] = field(default_factory=dict[Check, Exempt])
    """Check -> reason, for a finding the transformation has on every case: that check is a strict `xfail` for every
    case and probe, and the other checks run as usual. Until the issue exists, the reason can be plain text."""
    functions: tuple[str, ...] = ()
    """The qualified names of the functions that make the transformation, which the registry guard finds."""


@dataclass(kw_only=True)
class NativeRun(RouteRun):
    """The `RouteRun` every `apply` is given: C1's native run, with the case it ran, for a transform that reruns it."""

    name: str
    """The case's name in `CASES`, or the probe's in `PROBES`."""
    calls: Calls


# --- Authority and signature ---------------------------------------------------------------------------------------


_RANK: list[Authority] = ['none', 'user', 'operator']

Signature = tuple[str, CapabilityPartSource | None, Authority, tuple[str, str | None] | None]


def signature(part: ModelRequestPart) -> Signature:
    """What the model is told about who wrote `part`: its type, source, effective authority and frame."""
    if isinstance(part, CapabilityPart):
        return type(part).__name__, part.source, effective_authority(part), (part.rendering.voice, part.rendering.tag)
    return type(part).__name__, None, effective_authority(part), None


def _request_parts(messages: Sequence[ModelMessage]) -> list[ModelRequestPart]:
    return [part for message in messages if isinstance(message, ModelRequest) for part in message.parts]


# --- The transformations -------------------------------------------------------------------------------------------


async def _type_adapter(native: NativeRun, directory: Path) -> list[ModelMessage]:
    return ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(native.messages))


async def _sanitize(native: NativeRun, directory: Path) -> list[ModelMessage]:
    with warnings.catch_warnings():
        # It warns about the system prompts, capability parts and reserved metadata it strips, as `drops` expects.
        warnings.filterwarnings('ignore', 'Parts carrying the system voice were stripped', UserWarning)
        warnings.filterwarnings('ignore', 'Capability parts were dropped', UserWarning)
        warnings.filterwarnings('ignore', 'Framework-reserved `__pydantic_ai__` metadata was dropped', UserWarning)
        return sanitize_messages(native.messages, strip_system_prompts=True)


async def _vercel_ai(native: NativeRun, directory: Path) -> list[ModelMessage]:
    return VercelAIAdapter.load_messages(VercelAIAdapter.dump_messages(native.messages))


def _ag_ui_exempt() -> dict[str, Exempt]:
    """Below ag-ui-protocol 0.1.11 a typed tool return reloads as its base `ToolReturnPart`, as the adapter warns.

    There's no `encrypted_value` field to carry the part's kind, so only the cases whose tools return typed parts
    are affected, and only on the kept-unchanged and nothing-new checks.
    """
    if not ui_imports_successful() or parse_ag_ui_version(DEFAULT_AG_UI_VERSION) >= ENCRYPTED_VALUE_VERSION:
        return {}
    known = Known(
        'ag-ui-protocol < 0.1.11 has no `encrypted_value`, so a typed tool return reloads as `ToolReturnPart`',
        checks=frozenset({'kept_unchanged', 'nothing_new'}),
    )
    return dict.fromkeys(('DeduplicateFileReads', 'FileSystem'), known)


async def _ag_ui(native: NativeRun, directory: Path) -> list[ModelMessage]:
    with warnings.catch_warnings():
        # The lowest supported ag-ui-protocol can't carry encrypted reasoning, which the adapter warns about.
        warnings.filterwarnings('ignore', 'ag-ui-protocol .* predates the `encrypted_value` field', UserWarning)
        return AGUIAdapter.load_messages(AGUIAdapter.dump_messages(native.messages))


async def _sub_agent_handoff(native: NativeRun, directory: Path) -> list[ModelMessage]:
    """The history a resumed child starts from: its finished task saved by the task store and read back from the file,
    with any calls left without results closed out, as `SubAgents` does before the child's next prompt."""
    owner = DelegationTasks(directory=directory / 'tasks')
    record = DelegationTask(
        id='0' * 32,
        agent_name='child',
        prompt='go',
        conversation_id='chat',
        status='finished',
        messages=native.messages,
    )
    assert await owner.restore(record)
    return repair_messages(await anyio.to_thread.run_sync(owner.history, record.id))


def _instruction_record(part: ModelRequestPart) -> bool:
    return isinstance(part, SystemPromptPart | InstructionDeltaPart | InstructionBaselinePart | CapabilityPart)


_TRANSFORMS: dict[Transformation, Transform] = {
    'type_adapter': Transform('type_adapter', _type_adapter),
    'sanitize': Transform(
        'sanitize',
        _sanitize,
        # Documented: system prompts and instruction records are the server's, and capability parts are always dropped.
        drops=_instruction_record,
        # A `'no_output'` retry feedback becomes the same feedback in the user voice.
        creates=(RetryFeedbackPart,),
        functions=('pydantic_ai.messages.sanitize_messages', 'pydantic_ai.ui._adapter.UIAdapter.sanitize_messages'),
    ),
    'vercel_ai': Transform(
        'vercel_ai',
        _vercel_ai,
        # Documented: the server owns capability parts, system prompts and instruction records, so a client never holds one.
        drops=_instruction_record,
        functions=('pydantic_ai.ui.vercel_ai._adapter.VercelAIAdapter.load_messages',),
    ),
    'ag_ui': Transform(
        'ag_ui',
        _ag_ui,
        # Documented: the server owns capability parts, system prompts and instruction records, so a client never holds one.
        drops=_instruction_record,
        exempt=_ag_ui_exempt(),
        functions=('pydantic_ai.ui.ag_ui._adapter.AGUIAdapter.load_messages',),
    ),
    'sub_agent_handoff': Transform(
        'sub_agent_handoff',
        _sub_agent_handoff,
        functions=(
            'pydantic_ai_harness.sub_agents._tasks.DelegationTasks.history',
            'pydantic_ai.messages.repair_messages',
        ),
    ),
}


def _run_level_transforms() -> dict[Transformation, Transform]:
    """The run-level transforms in `c4_transforms_runlevel.py`, which imports `Transform` from here, once it exists."""
    module = f'{__package__}.c4_transforms_runlevel'
    try:
        return importlib.import_module(module).RUN_LEVEL_TRANSFORMS
    except ModuleNotFoundError as error:
        # Only the module missing: an import error inside it fails the suite.
        if error.name != module:  # pragma: no cover
            raise
        return {}


@functools.cache
def transforms() -> dict[Transformation, Transform]:
    """Every registered transform: the ones here and the run-level ones.

    Built on first use rather than at import, so `c4_transforms_runlevel.py` can import this module first.
    """
    return {**_TRANSFORMS, **_run_level_transforms()}


def __getattr__(name: str) -> dict[Transformation, Transform]:
    """`TRANSFORMS`, built on first use: see `transforms`."""
    if name == 'TRANSFORMS':
        return transforms()
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


# --- The checks ----------------------------------------------------------------------------------------------------


def _subjects() -> list[str]:
    cases = [name for name, case in sorted(CASES.items()) if name in PUBLIC and case.calls is not None]
    return [*cases, *PROBES]


def _finding(transform: Transform, name: str, check: Check) -> Exempt | None:
    """The known finding that makes `check` fail for case `name` under `transform`, if there is one."""
    exempt = transform.exempt.get(name)
    if exempt is not None and (not isinstance(exempt, Known) or check in exempt.checks):
        return exempt
    return transform.known.get(check)


def _matrix(check: Check) -> Iterator[ParameterSet]:
    for name in _subjects():
        calls = PROBES.get(name) or CASES[name].calls
        assert calls is not None
        for transformation, transform in transforms().items():
            marks: list[pytest.MarkDecorator] = []
            if (finding := _finding(transform, name, check)) is not None:
                marks.append(pytest.mark.xfail(strict=True, raises=AssertionError, reason=finding.reason))
            if transformation in ('vercel_ai', 'ag_ui') and not ui_imports_successful():
                marks.append(pytest.mark.skip(reason='the UI adapters are not installed'))
            if calls.moves_cache_prefix is not None:
                marks.append(pytest.mark.moves_cache_prefix(reason=calls.moves_cache_prefix))
            yield pytest.param(name, transformation, marks=marks, id=f'{name}-{transformation}')


_MIN_CARRIED_TEXT = 20
"""The shortest replaced text a note is checked for: shorter text, like a one-word reply, can match by chance."""


def _text(part: ModelRequestPart) -> str:
    """The text a part carries, for checking that a note holds none of what it replaces."""
    if isinstance(part, ToolReturnPart):
        return part.model_response_str(wrap_if_error=False)
    if isinstance(part, RetryFeedbackPart):
        return part.model_response()
    if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
        return ''.join(item for item in part.content if isinstance(item, str))
    content = getattr(part, 'content', None)
    return content if isinstance(content, str) else ''


@dataclass
class _Compared:
    native: list[ModelRequestPart]
    output: list[ModelRequestPart]
    transform: Transform

    @property
    def kept(self) -> Counter[Signature]:
        return Counter(signature(part) for part in self.native if not self.transform.drops(part))

    def is_created(self, part: ModelRequestPart) -> bool:
        if self.transform.creates_part is not None:
            return self.transform.creates_part(part)
        return isinstance(part, self.transform.creates)

    @property
    def created(self) -> list[ModelRequestPart]:
        return [part for part in self.output if self.is_created(part)]

    @property
    def carried(self) -> Counter[Signature]:
        return Counter(signature(part) for part in self.output if not self.is_created(part))

    def lost(self) -> Counter[Signature]:
        """The kept parts missing from the output, or changed."""
        if self.transform.creates_part is not None:
            return self.kept - self.carried
        return self.kept - Counter(signature(part) for part in self.output)

    def gained(self) -> list[ModelRequestPart]:
        """The created parts with more authority than the lowest of the parts they replace.

        The parts they replace are the native ones the output no longer carries; when none is gone, the whole history.
        """
        native = Counter(signature(part) for part in self.native)
        replaced = native - self.carried or native
        ceiling: Authority = min(
            (authority for _, _, authority, _ in replaced), key=lambda authority: _RANK.index(authority)
        )
        replaced_texts = {
            text
            for part in self.native
            if signature(part) in replaced and len(text := _text(part)) >= _MIN_CARRIED_TEXT
        }
        return [
            part
            for part in self.created
            if (
                any(text in _text(part) for text in replaced_texts)
                if self.transform.notes(part)
                else _RANK.index(effective_authority(part)) > _RANK.index(ceiling)
            )
        ]

    def new(self) -> Counter[Signature]:
        """The output parts that aren't created and have no native counterpart."""
        return self.carried - Counter(signature(part) for part in self.native)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize the checks at collection, once `c4_transforms_runlevel.py` and this module are both imported."""
    if (check := _CHECK_OF_TEST.get(metafunc.function.__name__)) is not None:
        metafunc.parametrize(('name', 'transformation'), list(_matrix(check)))


_CHECK_OF_TEST: dict[str, Check] = {
    'test_kept_parts_are_unchanged': 'kept_unchanged',
    'test_no_part_gains_authority': 'no_authority_gain',
    'test_nothing_new_appears': 'nothing_new',
}


async def _compare(name: str, transformation: Transformation, directory: Path) -> _Compared:
    calls = case_calls(name)
    run = await run_native(calls, directory / 'native')
    assert run.ran, 'the calls ran no tool'
    native = NativeRun(messages=run.messages, ran=run.ran, params=run.params, name=name, calls=calls)
    transform = transforms()[transformation]
    # A snapshot, so a transformation that changes the history in place can't change the side it's compared with.
    before = copy.deepcopy(native.messages)
    output = await transform.apply(native, directory / transformation)
    return _Compared(_request_parts(before), _request_parts(output), transform)


async def test_kept_parts_are_unchanged(name: str, transformation: Transformation, tmp_path: Path) -> None:
    """Every part the transformation doesn't drop is still there, with the same signature."""
    compared = await _compare(name, transformation, tmp_path)
    lost = compared.lost()
    assert not lost, f'{transformation} lost or changed {sorted(lost.elements(), key=repr)}'


async def test_no_part_gains_authority(name: str, transformation: Transformation, tmp_path: Path) -> None:
    """A created part has no more authority than the lowest of the parts it replaces."""
    compared = await _compare(name, transformation, tmp_path)
    gained = compared.gained()
    assert not gained, f'{transformation} created {gained} above the authority of what they replace'


async def test_nothing_new_appears(name: str, transformation: Transformation, tmp_path: Path) -> None:
    """Every part outside the kinds the transformation may create has a native counterpart."""
    compared = await _compare(name, transformation, tmp_path)
    new = compared.new()
    assert not new, f'{transformation} added {sorted(new.elements(), key=repr)}'


# --- The registry guard --------------------------------------------------------------------------------------------

_ROOT = Path(__file__).parents[2]
_PACKAGES = (_ROOT / 'pydantic_ai_slim' / 'pydantic_ai', _ROOT / 'src' / 'pydantic_ai_harness' / 'pydantic_ai_harness')
_RETURNS_HISTORY = re.compile(r'list\[(\w+\.)?ModelMessage\]')


def _history_functions() -> set[str]:
    """The qualified name of every function in the packages annotated to return `list[ModelMessage]`."""
    found: set[str] = set()

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                walk(child, f'{prefix}.{child.name}')
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                if child.returns is not None and _RETURNS_HISTORY.fullmatch(ast.unparse(child.returns).strip('\'"')):
                    found.add(f'{prefix}.{child.name}')
                walk(child, f'{prefix}.{child.name}.<locals>')

    for package in _PACKAGES:
        for path in sorted(package.rglob('*.py')):
            module = '.'.join((package.name, *path.relative_to(package).with_suffix('').parts)).removesuffix(
                '.__init__'
            )
            walk(ast.parse(path.read_text()), module)
    return found


_RECORD = 'returns the history a run or session recorded, as it recorded it, not a transformed copy'
_PREPARE = (
    "a step of `Model.prepare_messages` or a model's own preparation: its output goes to the provider and never back "
    "into history, and C2's sink check covers what it renders"
)
_REPAIR = 'a step of `repair_messages` or `sanitize_messages`, which the registered transforms run'
_UI = 'part of a UI adapter run, whose `load_messages` and `sanitize_messages` are registered and whose server-held history C1 checks'
_BUILDS = 'builds the parts a run appends, which C1 checks on every route, rather than transforming earlier history'
_FOREIGN = "builds a history from another protocol's or library's messages: there's no Pydantic AI history to compare"
_NOT_SENT = 'its output is compared or indexed, never sent to a model'
_DURABLE = 'a durable round trip, which D1 covers per case'
_DURABLE_UNIT = (
    "trims the history a durable model unit is given to what the adapter's own `_trim_before_compaction` keeps anyway, "
    'so the recorded input stops growing; the request built from the result is the one built from the full history, '
    'and the run keeps its own messages'
)
_COMPACTION_REQUEST = (
    'builds the request an in-context compaction sends to the model: it goes through `Model.prepare_messages` and '
    'never back into history'
)
_RUN_LEVEL = 'run-level: registered by `c4_transforms_runlevel.py` (cross-replay) as `{}`'
_PENDING = "PENDING: rewrites history the model later sees, and isn't a `Transform` yet"

TRANSFORM_EXEMPT: dict[str, str] = {
    # The messages type adapter's validator: points equal `instructions` at one string, changing no content.
    'pydantic_ai.messages._share_instructions': 'interns equal instructions strings when history is loaded; the content is unchanged',
    **dict.fromkeys(
        [
            'pydantic_ai._cli.ask_agent',
            'pydantic_ai._appended_messages.AppendedMessages.start',
            'pydantic_ai.agent.abstract.AgentRunEvents.all_messages',
            'pydantic_ai.agent.abstract.AgentRunEvents.new_messages',
            'pydantic_ai.agent.abstract._recorded_at_pause',
            'pydantic_ai.exceptions.RunCancelled.all_messages',
            'pydantic_ai.exceptions.RunCancelled.new_messages',
            'pydantic_ai.realtime._core.SessionCore.all_messages',
            'pydantic_ai.realtime._core.SessionCore.new_messages',
            'pydantic_ai.realtime._core.SessionCore.replayable_messages',
            'pydantic_ai.realtime._core.SessionCore._history_before',
            'pydantic_ai.realtime._core.SessionCore.conversation_so_far',
            'pydantic_ai.realtime._session.RealtimeSession.all_messages',
            'pydantic_ai.realtime._session.RealtimeSession.new_messages',
            'pydantic_ai.result.StreamedRunResult.all_messages',
            'pydantic_ai.result.StreamedRunResult.new_messages',
            'pydantic_ai.result.StreamedRunResultSync.all_messages',
            'pydantic_ai.result.StreamedRunResultSync.new_messages',
            'pydantic_ai.run.AgentRun.all_messages',
            'pydantic_ai.run.AgentRun.new_messages',
            'pydantic_ai.run.AgentRunResult.all_messages',
            'pydantic_ai.run.AgentRunResult.new_messages',
            'pydantic_ai.run.CompactionRunResult.all_messages',
            'pydantic_ai.run.CompactionRunResult.new_messages',
            'pydantic_ai.ui._messages_builder.MessagesBuilder._modified_since',
            'pydantic_ai_harness.conversation_search._source.HistorySource.run_history',
            'pydantic_ai_harness.conversation_search._source.SnapshotHistorySource.run_history',
        ],
        _RECORD,
    ),
    **dict.fromkeys(
        [
            'pydantic_ai._capability_parts.render_capability_parts',
            'pydantic_ai._capability_parts.render_capability_parts_for_live_channel',
            'pydantic_ai._special_tokens.break_special_tokens_in_messages',
            'pydantic_ai._tool_search.synthesize_local_tool_search_messages',
            'pydantic_ai._tool_search.repair_dangling_translated_calls',
            'pydantic_ai.direct._prepare_messages_carrying_a_retry',
            'pydantic_ai.direct._break_special_tokens',
            'pydantic_ai.durable_exec.temporal._model.TemporalModel.prepare_messages',
            'pydantic_ai.durable_exec.temporal._model.TemporalModel._reprepare_messages',
            'pydantic_ai.messages.post_compaction_window',
            'pydantic_ai.messages._post_compaction_window_for_response',
            'pydantic_ai.models.Model._restore_response_scoped_tool_call_ids',
            'pydantic_ai.models.Model._trim_before_compaction',
            'pydantic_ai.models.Model.prepare_messages',
            'pydantic_ai.models.Model._repair_dangling_translated_tool_search_calls',
            'pydantic_ai.models.Model._translate_legacy_tool_reveals',
            'pydantic_ai.models.Model._announce_in_standing_prompt',
            'pydantic_ai.models._convert_speech_parts',
            'pydantic_ai.models._trim_messages_before_compaction',
            'pydantic_ai.models._drop_superseded_request_scoped_prompts',
            'pydantic_ai.models._without_answered_parts',
            'pydantic_ai.models._drop_request_scoped_prompts_no_user_message_clears',
            'pydantic_ai.models._move_request_scoped_prompts_to_tail',
            'pydantic_ai.models._wrap_non_leading_system_prompts',
            'pydantic_ai.models._replies_noted_later',
            'pydantic_ai.models._replies_since_request',
            'pydantic_ai.models._tool_returns_as_json_strings',
            'pydantic_ai.models._replace_unsupported_tool_return_files',
            'pydantic_ai.models._project_instruction_state',
            'pydantic_ai.models._drop_capability_load_deltas',
            'pydantic_ai.models._project_model_settings_deltas',
            'pydantic_ai.models._without_model_settings_deltas',
            'pydantic_ai.models._render_system_prompt_contexts',
            'pydantic_ai.models._order_tool_results_by_call',
            'pydantic_ai.models._fit_tool_call_ids',
            'pydantic_ai.models._translate_retry_parts',
            'pydantic_ai.models._replace_tool_search_exchanges_with_deltas',
            'pydantic_ai.models._announce_tool_availability_delta_messages',
            'pydantic_ai.models._synthesize_tool_availability_delta_messages',
            'pydantic_ai.models.anthropic._compaction.without_unanswered_tool_calls',
            'pydantic_ai.models.decision.DecisionModel.prepare_messages',
            'pydantic_ai.models.decision._without_catalog_changes',
            'pydantic_ai.models.fallback.FallbackModel.prepare_messages',
            'pydantic_ai.models.wrapper.WrapperModel.prepare_messages',
            'pydantic_ai.realtime._session.RealtimeSession._replay_instruction_changes',
            'pydantic_ai.realtime._utils.wrap_seeded_system_prompts',
        ],
        _PREPARE,
    ),
    **dict.fromkeys(
        [
            'pydantic_ai.messages.narrow_message_parts',
            'pydantic_ai.messages._drop_compaction_parts',
            'pydantic_ai.messages._drop_orphaned_tool_results',
            'pydantic_ai.messages._repair_dangling_tool_calls',
            'pydantic_ai.messages._close_out_dangling_tool_calls',
            'pydantic_ai.messages._merge_consecutive_messages',
            'pydantic_ai.messages._clean_message_history',
        ],
        _REPAIR,
    ),
    **dict.fromkeys(
        [
            'pydantic_ai.ui._utils.client_view',
            'pydantic_ai.ui._adapter.enqueued_messages_for_client',
            'pydantic_ai.ui._adapter.UIAdapter.load_messages',
            'pydantic_ai.ui._adapter.UIAdapter.messages',
            'pydantic_ai.ui._adapter.UIAdapter._server_held_client_messages',
            'pydantic_ai.ui.ag_ui._adapter.AGUIAdapter.messages',
            'pydantic_ai.ui.ag_ui._adapter.AGUIAdapter._server_held_client_messages',
            'pydantic_ai.ui.vercel_ai._adapter.VercelAIAdapter.messages',
        ],
        _UI,
    ),
    **dict.fromkeys(
        [
            'pydantic_ai._enqueue._build_enqueue_messages',
            'pydantic_ai._enqueue.stamp_capability_parts',
            'pydantic_ai._enqueue.stamped_messages',
        ],
        _BUILDS,
    ),
    **dict.fromkeys(
        ['pydantic_ai._mcp.map_from_mcp_params', 'pydantic_ai_harness.browser_use._model._map_messages'], _FOREIGN
    ),
    **dict.fromkeys(
        [
            'pydantic_ai.conversation_store.ConversationStore._sent_as_cleaned.<locals>.cleaned_from',
            'pydantic_ai_harness.conversation_search._source.without_summary_artifacts',
        ],
        _NOT_SENT,
    ),
    **dict.fromkeys(
        [
            'pydantic_ai.durable_exec.temporal._model.TemporalModel._durable_unit_messages',
            'pydantic_ai.models.Model._durable_unit_messages',
            'pydantic_ai.models.Model._trim_plain_history_before_compaction',
            'pydantic_ai.models.anthropic.AnthropicModel._durable_unit_messages',
            'pydantic_ai.models.fallback.FallbackModel._durable_unit_messages',
            'pydantic_ai.models.openai._responses_model.OpenAIResponsesModel._durable_unit_messages',
            'pydantic_ai.models.wrapper.WrapperModel._durable_unit_messages',
        ],
        _DURABLE_UNIT,
    ),
    'pydantic_ai_harness.compaction._in_context_compaction._with_instruction': _COMPACTION_REQUEST,
    **dict.fromkeys(
        [
            'pydantic_ai_harness.step_persistence._helpers.continue_run',
            'pydantic_ai_harness.step_persistence._helpers.fork_run',
        ],
        _DURABLE,
    ),
    'pydantic_ai.models.fallback._rewind_messages': _RUN_LEVEL.format('model_fallback_switch'),
    'pydantic_ai.capabilities.process_history._run_history_processor': _RUN_LEVEL.format('history_processor'),
    # The `process_history` hook chain that runs a `history_processors=[...]` processor: `ProcessHistory` calls the
    # processor, and the others pass the history on to the capabilities they hold, or return it as it is.
    **dict.fromkeys(
        [
            'pydantic_ai.capabilities.abstract.AbstractCapability.process_history',
            'pydantic_ai.capabilities.combined.CombinedCapability.process_history',
            'pydantic_ai.capabilities.hooks.Hooks.process_history',
            'pydantic_ai.capabilities.process_history.ProcessHistory.process_history',
            'pydantic_ai.capabilities.wrapper.WrapperCapability.process_history',
        ],
        _RUN_LEVEL.format('history_processor'),
    ),
    **dict.fromkeys(
        [
            'pydantic_ai_harness.compaction._summarizing_compaction.without_legacy_summaries',
            'pydantic_ai_harness.compaction._summarizing_compaction.SummarizingCompaction.compact',
            'pydantic_ai_harness.compaction._summarizing_compaction.SummarizingCompaction._kept_user_messages',
            'pydantic_ai_harness.compaction._summarizing_compaction.SummarizingCompaction._insert_receipt',
            'pydantic_ai_harness.compaction._summarizing_compaction.SummarizingCompaction._compact_if_smaller',
            'pydantic_ai_harness.compaction._summary.without_summaries',
        ],
        _RUN_LEVEL.format('summarizing'),
    ),
    **dict.fromkeys(
        [
            'pydantic_ai_harness.compaction._sliding_window_compaction.SlidingWindowCompaction.compact',
            'pydantic_ai_harness.compaction._sliding_window_compaction.SlidingWindowCompaction._prepend_receipt',
            'pydantic_ai_harness.compaction._sliding_window_compaction.SlidingWindowCompaction._without_receipts',
            'pydantic_ai_harness.compaction._sliding_window_compaction.SlidingWindowCompaction._dropped_messages',
        ],
        _RUN_LEVEL.format('sliding_window'),
    ),
    **dict.fromkeys(
        [
            'pydantic_ai_harness.compaction._reset_compaction.ResetCompaction.compact',
            'pydantic_ai_harness.compaction._reset_compaction.without_reset_parts',
        ],
        _PENDING,
    ),
    **dict.fromkeys(
        [
            'pydantic_ai._agent_graph._repair_interrupted_tail',
            'pydantic_ai._capability_loads.keep_capability_loads',
            'pydantic_ai._capability_loads.keep_tool_discoveries',
            'pydantic_ai._capability_loads.keep_loaded_state',
            'pydantic_ai._compaction_view.CompactionView.committed',
            'pydantic_ai._compaction_view.CompactionView.sent',
            'pydantic_ai.capabilities.reinject_system_prompt._without_parts',
            'pydantic_ai.capabilities.reinject_system_prompt._reinject_system_prompt',
            'pydantic_ai.run.AgentRunResult._set_output_tool_return',
            'pydantic_ai_harness.compaction._background.BackgroundCompaction.applied_to',
            'pydantic_ai_harness.compaction._background._compact_traced',
            'pydantic_ai_harness.compaction._clamp_oversized_messages.ClampOversizedMessages.compact',
            'pydantic_ai_harness.compaction._clear_tool_results.ClearToolResults.compact',
            'pydantic_ai_harness.compaction._compact_on_request.CompactOnRequest._compact',
            'pydantic_ai_harness.compaction._deduplicate_file_reads.DeduplicateFileReads.compact',
            'pydantic_ai_harness.compaction._fallback_compaction.FallbackCompaction.take_background_compaction.<locals>.applied',
            'pydantic_ai_harness.compaction._fallback_compaction.FallbackCompaction.compact',
            'pydantic_ai_harness.compaction._fallback_compaction.FallbackCompaction._compact',
            'pydantic_ai_harness.compaction._fallback_compaction.FallbackCompaction._compact_pinned',
            'pydantic_ai_harness.compaction._manual.compact_now',
            'pydantic_ai_harness.compaction._pinning.reinject_pinned',
            'pydantic_ai_harness.compaction._prune_tool_results.PruneToolResults.after_tool_execute.<locals>.prune',
            'pydantic_ai_harness.compaction._relevance_compaction.RelevanceCompaction.compact',
            'pydantic_ai_harness.compaction._relevance_compaction.RelevanceCompaction._truncated',
            'pydantic_ai_harness.compaction._relevance_compaction.RelevanceCompaction._rebuild',
            'pydantic_ai_harness.compaction._shared.compact_with_span',
            'pydantic_ai_harness.compaction._shared.CompactionStrategy.compact',
            'pydantic_ai_harness.compaction._shared.split_legacy_memory',
            'pydantic_ai_harness.compaction._shared.prepend_first_user_message',
            'pydantic_ai_harness.compaction._shared.keep_standing_system_prompt',
            'pydantic_ai_harness.compaction._shared.rebuild_with_cleared',
            'pydantic_ai_harness.compaction._shared.replace_returns',
            'pydantic_ai_harness.compaction._tiered_compaction.TieredCompaction._escalate',
            'pydantic_ai_harness.compaction._tiered_compaction.TieredCompaction.compact',
            'pydantic_ai_harness.compaction._warn_near_limits.WarnNearLimits._strip_old_warnings',
            'pydantic_ai_harness.experimental.acp._adapter._committable_history',
        ],
        _PENDING,
    ),
}
"""Each function that returns `list[ModelMessage]` without being a registered transformation, with why.

A run-level entry goes when `c4_transforms_runlevel.py` registers it; a `PENDING` one when it becomes a `Transform`."""


def test_every_history_function_is_registered() -> None:
    """A new function that returns history must be registered on a `Transform`, or exempt with its reason."""
    registered = {function: transform.name for transform in transforms().values() for function in transform.functions}
    assert not (both := sorted(registered.keys() & TRANSFORM_EXEMPT.keys())), (
        f'registered and still exempt in `TRANSFORM_EXEMPT`, so remove the exemption: {both}'
    )
    table = {
        **{function: Exempt(f'registered as {name}') for function, name in registered.items()},
        **{function: Exempt(reason) for function, reason in TRANSFORM_EXEMPT.items()},
    }
    assert_classified(_history_functions(), table, complete_walk=True, table_name='TRANSFORM_EXEMPT')


def test_every_exemption_names_a_subject() -> None:
    """An exemption for a case that no longer has calls would hide the next finding there."""
    subjects = set(_subjects())
    assert [(t.name, case) for t in transforms().values() for case in t.exempt if case not in subjects] == []


def test_transforms_is_built_on_first_use() -> None:
    """`TRANSFORMS` is the registry `transforms` builds, and the module has no other lazy attribute."""
    module = importlib.import_module(__name__)
    assert module.TRANSFORMS is transforms()
    with pytest.raises(AttributeError, match='has no attribute'):
        _ = module.UNKNOWN


def test_a_known_finding_fails_only_its_checks() -> None:
    """`known` marks one check for every case, and a case's `Known` only the checks it names."""
    transform = Transform(
        'summarizing',
        _type_adapter,
        exempt={'Memory': Known('the case', checks=frozenset({'kept_unchanged'}))},
        known={'no_authority_gain': Exempt('every case')},
    )
    findings = {
        (name, check): finding.reason if (finding := _finding(transform, name, check)) else None
        for name in ('Memory', 'Slack')
        for check in CHECKS
    }
    assert findings == {
        ('Memory', 'kept_unchanged'): 'the case',
        ('Memory', 'no_authority_gain'): 'every case',
        ('Memory', 'nothing_new'): None,
        ('Slack', 'kept_unchanged'): None,
        ('Slack', 'no_authority_gain'): 'every case',
        ('Slack', 'nothing_new'): None,
    }


def _receipt(part: ModelRequestPart) -> bool:
    return isinstance(part, UserPromptPart) and part.content == 'receipt'


@pytest.mark.parametrize(
    ('dropped', 'gains'),
    [
        pytest.param(UserPromptPart('old'), False, id='replaces-a-prompt'),
        pytest.param(ToolReturnPart('fetch', 'data', tool_call_id='call_0'), True, id='replaces-data'),
    ],
)
def test_a_created_part_of_a_kept_kind(dropped: ModelRequestPart, gains: bool) -> None:
    """`creates_part` tells a receipt from the prompt kept beside it, though both are `UserPromptPart`s.

    The receipt isn't new, the kept prompt isn't created, and the receipt has the user's authority: no more than a
    prompt it replaces, but more than data.
    """
    receipt = UserPromptPart('receipt')
    transform = Transform('summarizing', _type_adapter, drops=lambda part: part is dropped, creates_part=_receipt)
    compared = _Compared([UserPromptPart('go'), dropped], [UserPromptPart('go'), receipt], transform)
    assert (compared.lost(), compared.new(), compared.created) == (Counter(), Counter(), [receipt])
    assert compared.gained() == ([receipt] if gains else [])


def test_a_receipt_does_not_stand_in_for_a_kept_prompt() -> None:
    """With `creates_part` set, a created `UserPromptPart` isn't counted as the kept `UserPromptPart` still there."""
    kept = UserPromptPart('go')
    transform = Transform('summarizing', _type_adapter, drops=lambda part: part is not kept, creates_part=_receipt)
    native: list[ModelRequestPart] = [kept, ToolReturnPart('fetch', 'data', tool_call_id='call_0')]
    compared = _Compared(native, [UserPromptPart('receipt')], transform)
    assert compared.lost() == Counter({('UserPromptPart', None, 'user', None): 1})


_REPLACED = 'the fetched page, long enough to be carried'


@pytest.mark.parametrize(
    ('replaced', 'note', 'gains'),
    [
        pytest.param(_REPLACED, 'the history before this point was dropped', False, id='fixed-note'),
        pytest.param(_REPLACED, f'summary: {_REPLACED}', True, id='carries-replaced-text'),
        pytest.param('data', 'summary: data', False, id='short-text-by-chance'),
    ],
)
def test_a_note_holds_none_of_what_it_replaces(replaced: str, note: str, gains: bool) -> None:
    """`notes` exempts a fixed note from the authority cap, so it gains only if it carries the replaced text.

    The note has the user's authority, more than the data it replaces, so without `notes` every case would gain.
    """
    receipt = UserPromptPart(note)
    dropped = ToolReturnPart('fetch', replaced, tool_call_id='call_0')
    transform = Transform(
        'summarizing',
        _type_adapter,
        drops=lambda part: part is dropped,
        creates_part=lambda part: part is receipt,
        notes=lambda part: part is receipt,
    )
    compared = _Compared([UserPromptPart('go'), dropped], [UserPromptPart('go'), receipt], transform)
    assert compared.gained() == ([receipt] if gains else [])

    def no_notes(_: ModelRequestPart) -> bool:
        return False

    assert _Compared(compared.native, compared.output, replace(transform, notes=no_notes)).gained() == [receipt]


@pytest.mark.parametrize(
    ('part', 'expected'),
    [
        pytest.param(ToolReturnPart('fetch', 'the page', tool_call_id='call_0'), 'the page', id='tool-return'),
        pytest.param(
            RetryFeedbackPart('that was not valid JSON', retry=RetryInfo(cause='no_output')),
            'that was not valid JSON',
            id='retry-feedback',
        ),
        pytest.param(UserPromptPart('a question'), 'a question', id='text-prompt'),
        pytest.param(
            UserPromptPart(['a question', ImageUrl('https://example.com/a.png'), 'about this']),
            'a questionabout this',
            id='multimodal-prompt',
        ),
        pytest.param(SystemPromptPart('be brief'), 'be brief', id='system-prompt'),
    ],
)
def test_text_reads_the_text_of_every_kind_of_part(part: ModelRequestPart, expected: str) -> None:
    """The text a note is checked against holds the part's own text, and no media."""
    text = _text(part)
    assert expected in text
    assert 'example.com' not in text

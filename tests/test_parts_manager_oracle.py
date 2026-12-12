"""Behavioral oracle for `ModelResponsePartsManager` (`pydantic_ai._parts_manager`).

This module implements an independent reference model, Hypothesis history grammar,
production driver, checker, calibration suite, and boundary reach checks for
`ModelResponsePartsManager` (and its `StreamRestorer` integration).

Laws enforced:
- `PM-001`: Event-stream reconstruction & `apply_event` replay parity.
- `PM-002`: Vendor-id routing, slot-index stability, and error atomicity.
- `PM-003`: Tool-call delta buffering, promotion (`ToolCallPart` subclasses, `tool_kind`),
  `ui_visibility` stamping, and `tool_call_id` lifecycle.
- `PM-004`: Chunked string buffering, `provider_details={}` normalization, snapshot isolation,
  `__eq__`/`__repr__` materialization, and `StreamRestorer` special-token restoration.

Limits:
- `PM-001` excludes histories where an overtaken incomplete `ToolCallPartDelta` emits an
  out-of-order `PartStartEvent` (recorded separately if encountered) and excludes
  `tool_name_delta` updates after `PartStartEvent` that change resolved `tool_kind` or
  `ui_visibility` (which `apply_event` does not re-stamp).
- `PM-002` constrains `thinking_tags` to keyed text deltas (`vendor_part_id is not None`) and
  excludes reentrant self-mutating `provider_details` callbacks.
- `PM-003` excludes incremental `tool_name_delta` growth out of a non-`output` `tool_kind`
  prefix collision and Temporal sandbox class redefinition.
- `PM-004` with `StreamRestorer` active excludes `handle_part`/`handle_tool_call_part`
  overwriting a slot whose text or string args have already started streaming, and excludes
  malformed JSON escape sequences inside string args.
"""

from __future__ import annotations as _annotations

import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, TypeAlias, assert_never

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from pydantic import JsonValue

from pydantic_ai._deferred_capabilities import LoadCapabilityCallPart
from pydantic_ai._parts_manager import ManagedPart, ModelResponsePartsManager, VendorId
from pydantic_ai._special_tokens import StreamRestorer, restore_special_tokens_in_parts
from pydantic_ai._tool_search import ToolSearchCallPart
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import (
    BinaryContent,
    Citation,
    CompactionPart,
    FilePart,
    ModelResponsePart,
    ModelResponseStreamEvent,
    NativeToolCallPart,
    NativeToolReturnPart,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolPartKind,
    ToolUIVisibility,
    WebCitationSource,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition

from ._oracles import Law, Oracle, ReachTracker, Trace, assert_reach, calibrate, check_law

# Hypothesis checks global `random` state around draws; under xdist another worker thread
# touching `random` can trigger a false-positive deprecation warning (`filterwarnings = error`).
pytestmark = pytest.mark.filterwarnings(
    'ignore:Do not use the `random` module inside strategies:hypothesis.errors.HypothesisDeprecationWarning'
)

_long_run_examples = os.environ.get('PARTS_MANAGER_ORACLE_EXAMPLES')
ORACLE_SETTINGS = settings(
    max_examples=int(_long_run_examples) if _long_run_examples else 50,
    derandomize=_long_run_examples is None,
    database=None,
    deadline=None,
    print_blob=_long_run_examples is not None,
    suppress_health_check=[HealthCheck.too_slow],
)

# ---------------------------------------------------------------------------
# Laws (ORC-001)
# ---------------------------------------------------------------------------

LAW_EVENT_REPLAY = Law(
    id='PM-001',
    statement=(
        'Replaying emitted PartStartEvent and PartDeltaEvent events independently and via '
        'ModelResponsePartsManager.apply_event reconstructs the exact get_parts() state.'
    ),
    authority=(
        'ModelResponsePartsManager.apply_event docstring (_parts_manager.py); '
        'StreamedResponse / CompletedStreamedResponse contracts (models/__init__.py); '
        'PartStartEvent / PartDeltaEvent docstrings (messages.py).'
    ),
    limits=(
        'Assumes PartStartEvents arrive in ascending stream index order and excludes post-start '
        'tool_name_delta transitions that change resolved tool_kind or ui_visibility.'
    ),
)

LAW_ROUTING_AND_ATOMICITY = Law(
    id='PM-002',
    statement=(
        'Keyed deltas route to their existing slot index across interleaved part types; unkeyed '
        'deltas reuse only an immediately preceding compatible slot (and for tool calls only when '
        'tool_name is None); get_part/get_part_by_vendor_id reflect each slot; and errors leave '
        'existing parts and buffered state unchanged.'
    ),
    authority=(
        'ModelResponsePartsManager method docstrings (handle_text_delta, handle_thinking_delta, '
        'handle_tool_call_delta, handle_tool_call_part, handle_part, get_part, get_part_by_vendor_id) '
        'in _parts_manager.py and atomicity tests in tests/test_parts_manager.py.'
    ),
    limits=(
        'thinking_tags is constrained to keyed text deltas (vendor_part_id is not None); '
        'excludes reentrant self-mutating provider_details callbacks.'
    ),
)

LAW_TOOL_CALL_PROMOTION = Law(
    id='PM-003',
    statement=(
        'Incomplete tool-call deltas stay buffered as ToolCallPartDelta (omitted from get_parts(), '
        'visible via get_part/get_part_by_vendor_id, emitting no events) until tool_name arrives; '
        'ToolCallParts receive ui_visibility stamping and tool_kind promotion from the first '
        'PartStartEvent; and missing tool_call_ids generate persistent non-empty string ids stamped '
        'onto subsequent PartDeltaEvents.'
    ),
    authority=(
        'ModelResponsePartsManager, tool_def_ui_visibility, tool_part_kinds, output_tool_part_kinds, '
        'and stamp_and_type_call_part docstrings (_parts_manager.py); ToolCallPart.narrow_type (messages.py).'
    ),
    limits=(
        'Excludes incremental tool_name_delta growth out of a non-output tool_kind prefix collision '
        'and Temporal sandbox class redefinition.'
    ),
)

LAW_BUFFERING_AND_RESTORATION = Law(
    id='PM-004',
    statement=(
        'String buffering matches unbuffered part construction, __eq__, and __repr__; '
        'provider_details={} normalizes to None on subsequent content-only deltas; earlier snapshots '
        'remain isolated across buffered updates; and StreamRestorer stream output matches '
        'get_part/get_parts at every step and restore_special_tokens_in_parts at stream end.'
    ),
    authority=(
        '_parts_manager.py (_buffer_string_delta, _materialized_parts, get_parts, get_part, __eq__, __repr__); '
        '_special_tokens.py (StreamRestorer, restore_special_tokens_in_stream, restore_special_tokens_in_parts); '
        'tests/test_parts_manager.py.'
    ),
    limits=(
        'With StreamRestorer active, excludes handle_part/handle_tool_call_part overwriting a slot '
        'whose text or string args have already started streaming, excludes empty provider_details={} '
        'when a synthetic flush delta applies, and excludes malformed JSON escapes.'
    ),
)

LAWS: tuple[Law, ...] = (
    LAW_EVENT_REPLAY,
    LAW_ROUTING_AND_ATOMICITY,
    LAW_TOOL_CALL_PROMOTION,
    LAW_BUFFERING_AND_RESTORATION,
)

# ---------------------------------------------------------------------------
# Plan grammar (ORC-003, ORC-004)
# ---------------------------------------------------------------------------

DetailsTuple: TypeAlias = tuple[tuple[str, JsonValue], ...]
CitationSpec: TypeAlias = tuple[str, str | None]
ArgsInput: TypeAlias = str | DetailsTuple | None


@dataclass(frozen=True, kw_only=True)
class ToolSpec:
    """Declarative tool definition for `ModelRequestParameters`."""

    name: str
    role: Literal['function', 'output'] = 'function'
    kind: Literal['function', 'output', 'external', 'unapproved'] = 'function'
    tool_kind: ToolPartKind | None = None
    ui_visibility: ToolUIVisibility | None = None


@dataclass(frozen=True, kw_only=True)
class TextDeltaStep:
    vendor_part_id: VendorId | None
    content: str
    id: str | None = None
    provider_name: str | None = None
    provider_details: DetailsTuple | None = None
    citations: tuple[CitationSpec, ...] | None = None
    thinking_tags: tuple[str, str] | None = None
    ignore_leading_whitespace: bool = False


@dataclass(frozen=True, kw_only=True)
class ThinkingDeltaStep:
    vendor_part_id: VendorId | None
    content: str | None = None
    id: str | None = None
    signature: str | None = None
    provider_name: str | None = None
    provider_details: DetailsTuple | None = None
    callback_mode: Literal['none', 'increment', 'failing'] = 'none'


@dataclass(frozen=True, kw_only=True)
class ToolCallDeltaStep:
    vendor_part_id: VendorId | None
    tool_name: str | None = None
    args: ArgsInput = None
    tool_call_id: str | None = None
    provider_name: str | None = None
    provider_details: DetailsTuple | None = None
    use_events_wrapper: bool = False


@dataclass(frozen=True, kw_only=True)
class ToolCallPartStep:
    vendor_part_id: VendorId | None
    tool_name: str
    args: ArgsInput = None
    tool_call_id: str | None = None
    id: str | None = None
    provider_name: str | None = None
    provider_details: DetailsTuple | None = None


@dataclass(frozen=True, kw_only=True)
class DirectPartStep:
    vendor_part_id: VendorId | None
    kind: Literal['text', 'thinking', 'tool-call', 'builtin-tool-call', 'builtin-tool-return', 'file', 'compaction']
    text_or_name: str
    args: ArgsInput = None
    tool_call_id: str = 'native_call_1'
    provider_name: str | None = None
    provider_details: DetailsTuple | None = None


Step: TypeAlias = TextDeltaStep | ThinkingDeltaStep | ToolCallDeltaStep | ToolCallPartStep | DirectPartStep


@dataclass(frozen=True, kw_only=True)
class Plan:
    """Complete deterministic input history for `ModelResponsePartsManager`."""

    tools: tuple[ToolSpec, ...] = ()
    enable_restorer: bool = False
    steps: tuple[Step, ...] = ()


def _to_dict(items: DetailsTuple | None) -> dict[str, JsonValue] | None:
    if items is None:
        return None
    return {k: v for k, v in items}


def _to_args(args: ArgsInput) -> str | dict[str, JsonValue] | None:
    if isinstance(args, tuple):
        return _to_dict(args)
    return args


def _to_citations(specs: tuple[CitationSpec, ...] | None) -> list[Citation] | None:
    if specs is None:
        return None
    return [Citation(sources=[WebCitationSource(url=url, title=title)]) for url, title in specs]


def _build_parameters(tools: tuple[ToolSpec, ...]) -> ModelRequestParameters:
    fn_tools: list[ToolDefinition] = []
    out_tools: list[ToolDefinition] = []
    for spec in tools:
        td = ToolDefinition(
            name=spec.name,
            kind=spec.kind,
            tool_kind=spec.tool_kind,
            ui_visibility=spec.ui_visibility,
        )
        if spec.role == 'output':
            out_tools.append(td)
        else:
            fn_tools.append(td)
    return ModelRequestParameters(function_tools=fn_tools, output_tools=out_tools)


# ---------------------------------------------------------------------------
# Independent Reference Model (ORC-002)
#
# Predicts expected parts, events, routing, error atomicity, tool promotion,
# and special-token restoration without calling `_parts_manager.py` helpers,
# `messages.*Delta.apply`, or `_special_tokens.StreamRestorer`.
# ---------------------------------------------------------------------------

_ZERO_WIDTH_CHARS: frozenset[str] = frozenset('\u200b\u200c\u200d\u2060\ufeff')

# Fixed chat-template special tokens mirrored from the specification in `_special_tokens.py`.
_FIXED_TOKEN_TAILS: dict[str, tuple[str, ...]] = {
    '<': (
        'start_of_turn>',
        'end_of_turn>',
        'seed:bos>',
        'seed:eos>',
        '[begin\u2581of\u2581sentence]>',
        '[end\u2581of\u2581sentence]>',
        'reserved_102>',
        'reserved_103>',
        'reserved_106>',
        'reserved_107>',
        'extra_id_0>',
        'extra_id_1>',
        'SPECIAL_10>',
        'SPECIAL_11>',
        'SPECIAL_12>',
    ),
    '[': (
        '|system|]',
        '|tool|]',
        '|assistant|]',
        '|user|]',
        '|endofturn|]',
        'INST]',
        '/INST]',
        'SYSTEM_PROMPT]',
        '/SYSTEM_PROMPT]',
        'AVAILABLE_TOOLS]',
        '/AVAILABLE_TOOLS]',
        'TOOL_RESULTS]',
        '/TOOL_RESULTS]',
        'TOOL_CALLS]',
        'e~[',
    ),
    ']': ('~b]', '~!b['),
}
_NAMED_ANGLE_TOKEN_RE = re.compile(
    r'\|[^\s<>|"\u200b-\u200d\u2060\ufeff]{1,64}\|>|'
    r'\uff5c[^\s<>｜"\u200b-\u200d\u2060\ufeff]{1,64}\uff5c>|'
    r'\|[a-z_]{1,32}>|'
    r'[a-z_]{1,32}\|>'
)


def _matches_token_tail(decoded_rest: str, opener: str) -> bool:
    if opener == '<' and _NAMED_ANGLE_TOKEN_RE.match(decoded_rest):
        return True
    return any(decoded_rest.startswith(tail) for tail in _FIXED_TOKEN_TAILS.get(opener, ()))


def _ref_restore_text(text: str) -> str:
    """Reference special-token restorer for plain strings."""
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if (
            ch in _ZERO_WIDTH_CHARS
            and i > 0
            and text[i - 1] in '<[]'
            and _matches_token_tail(text[i + 1 :], text[i - 1])
        ):
            i += 1
            continue
        out.append(ch)
        i += 1
    return ''.join(out)


def _decode_json_unit(text: str, pos: int) -> tuple[str, str]:
    if text[pos] != '\\' or pos + 1 >= len(text):
        return text[pos], text[pos]
    esc = text[pos + 1]
    if esc != 'u':
        escapes = {'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t'}
        return escapes.get(esc, esc), text[pos : pos + 2]
    raw = text[pos : pos + 6]
    return chr(int(raw[2:], 16)), raw


def _ref_restore_json_args(raw_json: str) -> str:
    """Reference special-token restorer for JSON-encoded tool argument strings."""
    out: list[str] = []
    in_string = False
    pos = 0
    units: list[tuple[str, str]] = []
    # First parse into outside-string raw slices and inside-string decoded units.
    tokens: list[tuple[bool, str, list[tuple[str, str]]]] = []
    while pos < len(raw_json):
        if not in_string:
            end = raw_json.find('"', pos)
            if end < 0:
                tokens.append((False, raw_json[pos:], []))
                break
            tokens.append((False, raw_json[pos : end + 1], []))
            in_string = True
            units = []
            pos = end + 1
        elif raw_json[pos] == '"':
            tokens.append((True, '', units))
            tokens.append((False, '"', []))
            in_string = False
            pos += 1
        else:
            unit = _decode_json_unit(raw_json, pos)
            units.append(unit)
            pos += len(unit[1])
    if in_string:
        tokens.append((True, '', units))

    for is_str, raw_seg, str_units in tokens:
        if not is_str:
            out.append(raw_seg)
            continue
        decoded_chars = [ch for ch, _ in str_units]
        for idx, (ch, raw_unit) in enumerate(str_units):
            if ch in _ZERO_WIDTH_CHARS and idx > 0 and decoded_chars[idx - 1] in '<[]':
                tail = ''.join(decoded_chars[idx + 1 :])
                if _matches_token_tail(tail, decoded_chars[idx - 1]):
                    continue
            out.append(raw_unit)
    return ''.join(out)


def _ref_restore_json_value(value: JsonValue) -> JsonValue:
    if isinstance(value, str):
        return _ref_restore_text(value)
    if isinstance(value, list):
        return [_ref_restore_json_value(item) for item in value]
    if isinstance(value, dict):
        return {_ref_restore_text(k): _ref_restore_json_value(v) for k, v in value.items()}
    return value


def _ref_restore_args(args: str | dict[str, JsonValue] | None) -> str | dict[str, JsonValue] | None:
    if isinstance(args, str):
        return _ref_restore_json_args(args)
    if isinstance(args, dict):
        return {k: _ref_restore_json_value(v) for k, v in args.items()}
    return None


@dataclass(frozen=True)
class RefAutoId:
    """Symbolic placeholder for a runtime-generated `tool_call_id`."""

    slot_token: int


ToolIdRef: TypeAlias = str | RefAutoId


@dataclass(frozen=True)
class RefText:
    content: str
    id: str | None = None
    provider_name: str | None = None
    provider_details: DetailsTuple | None = None
    citations: tuple[CitationSpec, ...] | None = None


@dataclass(frozen=True)
class RefThinking:
    content: str
    id: str | None = None
    signature: str | None = None
    provider_name: str | None = None
    provider_details: DetailsTuple | None = None


@dataclass(frozen=True)
class RefToolCall:
    tool_name: str
    args: ArgsInput
    tool_call_id: ToolIdRef
    id: str | None = None
    provider_name: str | None = None
    provider_details: DetailsTuple | None = None
    tool_kind: ToolPartKind | None = None
    ui_visibility: ToolUIVisibility | None = None
    native: bool = False
    subclass: Literal['base', 'tool-search', 'capability-load'] = 'base'


@dataclass(frozen=True)
class RefIncompleteToolCall:
    args_delta: ArgsInput = None
    tool_call_id: str | None = None
    provider_name: str | None = None
    provider_details: DetailsTuple | None = None


@dataclass(frozen=True)
class RefOtherPart:
    kind: Literal['builtin-tool-return', 'file', 'compaction']
    text_or_name: str
    args: ArgsInput
    tool_call_id: str
    provider_name: str | None = None
    provider_details: DetailsTuple | None = None


RefSlot: TypeAlias = RefText | RefThinking | RefToolCall | RefIncompleteToolCall | RefOtherPart


@dataclass(frozen=True)
class RefStartEvent:
    index: int
    part: RefSlot


@dataclass(frozen=True)
class RefTextDelta:
    content_delta: str
    provider_name: str | None = None
    provider_details: DetailsTuple | None = None
    citations_delta: tuple[CitationSpec, ...] | None = None


@dataclass(frozen=True)
class RefThinkingDelta:
    content_delta: str | None = None
    signature_delta: str | None = None
    provider_name: str | None = None
    provider_details: DetailsTuple | None = None


@dataclass(frozen=True)
class RefToolDelta:
    tool_name_delta: str | None = None
    args_delta: ArgsInput = None
    tool_call_id: ToolIdRef | None = None
    provider_name: str | None = None
    provider_details: DetailsTuple | None = None


@dataclass(frozen=True)
class RefDeltaEvent:
    index: int
    delta: RefTextDelta | RefThinkingDelta | RefToolDelta


RefEvent: TypeAlias = RefStartEvent | RefDeltaEvent


@dataclass(frozen=True)
class RefStepExpectation:
    error_type: str | None
    events: tuple[RefEvent, ...]
    slots: tuple[RefSlot, ...]
    vendor_indices: dict[VendorId, int]
    replay_safe: bool


@dataclass(frozen=True)
class RefModelOutput:
    step_expectations: tuple[RefStepExpectation, ...]
    final_slots: tuple[RefSlot, ...]
    final_restored_slots: tuple[RefSlot, ...]
    replay_safe: bool


def _merge_details(existing: DetailsTuple | None, new: DetailsTuple | None) -> DetailsTuple | None:
    merged: dict[str, JsonValue] = {}
    if existing is not None:
        merged.update(existing)
    if new is not None:
        merged.update(new)
    return tuple(merged.items()) if merged else None


def _merge_tool_details(existing: DetailsTuple | None, new: DetailsTuple | None) -> DetailsTuple | None:
    if not new:
        return existing
    merged: dict[str, JsonValue] = {}
    if existing is not None:
        merged.update(existing)
    merged.update(new)
    return tuple(merged.items())


def _resolve_provider_name(existing: str | None, incoming: str | None) -> str | None:
    if existing is None or incoming != existing:
        return incoming
    return None


def _ref_ui_visibility_map(tools: tuple[ToolSpec, ...]) -> dict[str, ToolUIVisibility]:
    vis_map: dict[str, ToolUIVisibility] = {}
    for td in tools:
        vis = td.ui_visibility
        if vis is None:
            continue
        if td.kind in ('external', 'output'):
            vis_map[td.name] = 'public'
        elif vis == 'private' and td.kind == 'unapproved':
            vis_map[td.name] = 'redacted'
        else:
            vis_map[td.name] = vis
    return vis_map


def _ref_tool_kind_map(tools: tuple[ToolSpec, ...]) -> dict[str, ToolPartKind]:
    kinds: dict[str, ToolPartKind] = {td.name: td.tool_kind for td in tools if td.role == 'function' and td.tool_kind}
    for td in tools:
        if td.role == 'output':
            kinds[td.name] = td.tool_kind or 'output'
    return kinds


def _valid_typed_dict_args(kind: str, args: ArgsInput) -> bool:
    if not isinstance(args, tuple):
        return True
    data = dict(args)
    if kind == 'capability-load':
        return isinstance(data.get('id'), str)
    # ToolSearchArgs requires `queries: list[str]` and allows extra keys (`extra='allow'`).
    val = data.get('queries')
    return isinstance(val, list) and all(isinstance(item, str) for item in val)


def _ref_stamp_and_type(
    part: RefToolCall,
    kind_map: dict[str, ToolPartKind],
    vis_map: dict[str, ToolUIVisibility],
) -> RefToolCall:
    vis = part.ui_visibility if part.ui_visibility is not None else vis_map.get(part.tool_name)
    kind = part.tool_kind if part.tool_kind is not None else kind_map.get(part.tool_name)
    if part.subclass != 'base':
        return replace(part, ui_visibility=vis, tool_kind=kind)
    subclass: Literal['base', 'tool-search', 'capability-load'] = 'base'
    if kind in ('tool-search', 'capability-load'):
        if _valid_typed_dict_args(kind, part.args):
            subclass = kind
        else:
            kind = None
    return replace(part, ui_visibility=vis, tool_kind=kind, subclass=subclass)


def _combine_args(current: ArgsInput, delta: ArgsInput) -> ArgsInput | Literal['__MISMATCH__']:
    if isinstance(delta, str):
        if isinstance(current, tuple):
            return '__MISMATCH__'
        return (current or '') + delta
    if isinstance(delta, tuple):
        if isinstance(current, str):
            return '__MISMATCH__'
        merged = dict(current) if isinstance(current, tuple) else {}
        merged.update(delta)
        return tuple(merged.items())
    return current


def _restore_ref_slot(slot: RefSlot) -> RefSlot:
    if isinstance(slot, RefText):
        return replace(slot, content=_ref_restore_text(slot.content))
    if isinstance(slot, RefToolCall) and not slot.native:
        raw_args = _to_args(slot.args)
        restored = _ref_restore_args(raw_args)
        restored_input: ArgsInput = tuple(restored.items()) if isinstance(restored, dict) else restored
        return replace(slot, args=restored_input)
    return slot


class _RefState:
    """Mutable helper inside `run_reference_model` to step through a `Plan` cleanly."""

    def __init__(self, tools: tuple[ToolSpec, ...]) -> None:
        self.slots: list[RefSlot] = []
        self.vendor_map: dict[VendorId, int] = {}
        self.kind_map = _ref_tool_kind_map(tools)
        self.vis_map = _ref_ui_visibility_map(tools)
        self.next_auto_token = 0
        self.replay_safe = True

    def _new_auto_id(self) -> RefAutoId:
        token = RefAutoId(self.next_auto_token)
        self.next_auto_token += 1
        return token

    def step(self, step: Step) -> RefStepExpectation:
        error_type: str | None = None
        events: list[RefEvent] = []
        if isinstance(step, TextDeltaStep):
            error_type, events = self._text_delta(step)
        elif isinstance(step, ThinkingDeltaStep):
            error_type, events = self._thinking_delta(step)
        elif isinstance(step, ToolCallDeltaStep):
            error_type, events = self._tool_call_delta(step)
        elif isinstance(step, ToolCallPartStep):
            events = self._tool_call_part(step)
        elif isinstance(step, DirectPartStep):
            events = self._direct_part(step)
        else:
            assert_never(step)
        return RefStepExpectation(
            error_type=error_type,
            events=tuple(events),
            slots=tuple(self.slots),
            vendor_indices=dict(self.vendor_map),
            replay_safe=self.replay_safe,
        )

    def _text_delta(self, step: TextDeltaStep) -> tuple[str | None, list[RefEvent]]:
        found_idx: int | None = None
        if step.vendor_part_id is None:
            if self.slots and isinstance(self.slots[-1], RefText):
                found_idx = len(self.slots) - 1
        else:
            idx = self.vendor_map.get(step.vendor_part_id)
            if idx is not None:
                existing = self.slots[idx]
                if step.thinking_tags and isinstance(existing, RefThinking):
                    if step.content == step.thinking_tags[1]:
                        self.vendor_map.pop(step.vendor_part_id, None)
                        return None, []
                    p_name = _resolve_provider_name(existing.provider_name, step.provider_name)
                    updated = RefThinking(
                        content=existing.content + step.content,
                        id=existing.id,
                        signature=existing.signature,
                        provider_name=p_name if p_name is not None else existing.provider_name,
                        provider_details=_merge_details(existing.provider_details, step.provider_details),
                    )
                    self.slots[idx] = updated
                    delta = RefThinkingDelta(
                        content_delta=step.content,
                        provider_name=p_name,
                        provider_details=step.provider_details,
                    )
                    return None, [RefDeltaEvent(index=idx, delta=delta)]
                if isinstance(existing, RefText):
                    found_idx = idx
                else:
                    return 'UnexpectedModelBehavior', []

        if step.thinking_tags and step.content == step.thinking_tags[0]:
            assert step.vendor_part_id is not None
            self.vendor_map.pop(step.vendor_part_id, None)
            part = RefThinking(
                content='',
                provider_name=step.provider_name,
                provider_details=step.provider_details,
            )
            new_idx = len(self.slots)
            self.slots.append(part)
            self.vendor_map[step.vendor_part_id] = new_idx
            return None, [RefStartEvent(index=new_idx, part=part)]

        if found_idx is None:
            if step.ignore_leading_whitespace and (len(step.content) == 0 or step.content.isspace()):
                return None, []
            part = RefText(
                content=step.content,
                id=step.id,
                provider_name=step.provider_name,
                provider_details=step.provider_details,
                citations=step.citations,
            )
            new_idx = len(self.slots)
            self.slots.append(part)
            if step.vendor_part_id is not None:
                self.vendor_map[step.vendor_part_id] = new_idx
            return None, [RefStartEvent(index=new_idx, part=part)]

        existing_text = self.slots[found_idx]
        assert isinstance(existing_text, RefText)
        p_name = _resolve_provider_name(existing_text.provider_name, step.provider_name)
        updated_text = RefText(
            content=existing_text.content + step.content,
            id=existing_text.id,
            provider_name=p_name or existing_text.provider_name,
            provider_details=_merge_details(existing_text.provider_details, step.provider_details),
            citations=existing_text.citations if step.citations is None else step.citations,
        )
        self.slots[found_idx] = updated_text
        delta = RefTextDelta(
            content_delta=step.content,
            provider_name=p_name,
            provider_details=step.provider_details,
            citations_delta=step.citations,
        )
        return None, [RefDeltaEvent(index=found_idx, delta=delta)]

    def _thinking_delta(self, step: ThinkingDeltaStep) -> tuple[str | None, list[RefEvent]]:
        found_idx: int | None = None
        if step.vendor_part_id is None:
            if self.slots and isinstance(self.slots[-1], RefThinking):
                found_idx = len(self.slots) - 1
        else:
            idx = self.vendor_map.get(step.vendor_part_id)
            if idx is not None:
                if not isinstance(self.slots[idx], RefThinking):
                    return 'UnexpectedModelBehavior', []
                found_idx = idx

        has_details = step.provider_details is not None or step.callback_mode != 'none'
        if found_idx is None:
            if step.content is None and step.signature is None and not has_details:
                return 'UnexpectedModelBehavior', []
            if step.callback_mode == 'failing':
                return 'RuntimeError', []
            resolved_details = (('count', 1),) if step.callback_mode == 'increment' else step.provider_details
            part = RefThinking(
                content=step.content or '',
                id=step.id,
                signature=step.signature,
                provider_name=step.provider_name,
                provider_details=resolved_details,
            )
            new_idx = len(self.slots)
            self.slots.append(part)
            if step.vendor_part_id is not None:
                self.vendor_map[step.vendor_part_id] = new_idx
            return None, [RefStartEvent(index=new_idx, part=part)]

        existing = self.slots[found_idx]
        assert isinstance(existing, RefThinking)
        if step.content is None and step.signature is None and step.provider_name is None and not has_details:
            return None, []
        if step.callback_mode == 'failing':
            return 'RuntimeError', []

        p_name = _resolve_provider_name(existing.provider_name, step.provider_name)
        if step.callback_mode == 'increment':
            existing_dict = dict(existing.provider_details or ())
            raw_count = existing_dict.get('count', 0)
            prev_count = raw_count if isinstance(raw_count, int) and not isinstance(raw_count, bool) else 0
            resolved_details: DetailsTuple | None = (('count', prev_count + 1),)
        else:
            resolved_details = step.provider_details

        updated = RefThinking(
            content=existing.content + step.content if step.content else existing.content,
            id=existing.id,
            signature=step.signature if step.signature is not None else existing.signature,
            provider_name=p_name if p_name is not None else existing.provider_name,
            provider_details=_merge_details(existing.provider_details, resolved_details),
        )
        self.slots[found_idx] = updated
        delta = RefThinkingDelta(
            content_delta=step.content,
            signature_delta=step.signature,
            provider_name=p_name,
            provider_details=resolved_details,
        )
        return None, [RefDeltaEvent(index=found_idx, delta=delta)]

    def _find_tool_call_slot(self, step: ToolCallDeltaStep) -> int | Literal['__ERROR__'] | None:
        if step.vendor_part_id is None:
            if (
                step.tool_name is None
                and self.slots
                and isinstance(self.slots[-1], RefToolCall | RefIncompleteToolCall)
            ):
                return len(self.slots) - 1
            return None
        idx = self.vendor_map.get(step.vendor_part_id)
        if idx is not None and not isinstance(self.slots[idx], RefToolCall | RefIncompleteToolCall):
            return '__ERROR__'
        return idx

    def _update_incomplete_tool_call(
        self, found_idx: int, existing: RefIncompleteToolCall, step: ToolCallDeltaStep
    ) -> tuple[str | None, list[RefEvent]]:
        combined_args = _combine_args(existing.args_delta, step.args)
        if combined_args == '__MISMATCH__':
            return 'UnexpectedModelBehavior', []
        merged_details = _merge_tool_details(existing.provider_details, step.provider_details)
        p_name = _resolve_provider_name(existing.provider_name, step.provider_name) or existing.provider_name
        call_id = step.tool_call_id or existing.tool_call_id
        if not step.tool_name:
            self.slots[found_idx] = RefIncompleteToolCall(
                args_delta=combined_args,
                tool_call_id=call_id,
                provider_name=p_name,
                provider_details=merged_details,
            )
            return None, []
        if any(not isinstance(later, RefIncompleteToolCall) for later in self.slots[found_idx + 1 :]):
            self.replay_safe = False
        promoted = RefToolCall(
            tool_name=step.tool_name,
            args=combined_args,
            tool_call_id=call_id or self._new_auto_id(),
            provider_name=p_name,
            provider_details=merged_details,
        )
        promoted = _ref_stamp_and_type(promoted, self.kind_map, self.vis_map)
        self.slots[found_idx] = promoted
        return None, [RefStartEvent(index=found_idx, part=promoted)]

    def _update_complete_tool_call(
        self, found_idx: int, existing: RefToolCall, step: ToolCallDeltaStep
    ) -> tuple[str | None, list[RefEvent]]:
        combined_args = _combine_args(existing.args, step.args)
        if combined_args == '__MISMATCH__':
            return 'UnexpectedModelBehavior', []
        p_name = _resolve_provider_name(existing.provider_name, step.provider_name)
        new_name = existing.tool_name + step.tool_name if step.tool_name else existing.tool_name
        new_call_id: ToolIdRef = step.tool_call_id if step.tool_call_id else existing.tool_call_id
        updated = RefToolCall(
            tool_name=new_name,
            args=combined_args,
            tool_call_id=new_call_id,
            id=existing.id,
            provider_name=step.provider_name if p_name else existing.provider_name,
            provider_details=_merge_tool_details(existing.provider_details, step.provider_details),
            tool_kind=existing.tool_kind,
            ui_visibility=existing.ui_visibility,
            native=existing.native,
            subclass=existing.subclass,
        )
        if not updated.native:
            if step.tool_name:
                output_kind = updated.tool_kind == 'output'
                updated = replace(updated, ui_visibility=None, tool_kind=None if output_kind else updated.tool_kind)
            restamped = _ref_stamp_and_type(updated, self.kind_map, self.vis_map)
            if (
                restamped.tool_kind != existing.tool_kind
                or restamped.ui_visibility != existing.ui_visibility
                or restamped.subclass != existing.subclass
            ):
                self.replay_safe = False
            updated = restamped
        self.slots[found_idx] = updated
        delta_call_id: ToolIdRef | None = step.tool_call_id if step.tool_call_id else updated.tool_call_id
        delta = RefToolDelta(
            tool_name_delta=step.tool_name,
            args_delta=step.args,
            tool_call_id=delta_call_id,
            provider_name=p_name,
            provider_details=step.provider_details,
        )
        return None, [RefDeltaEvent(index=found_idx, delta=delta)]

    def _tool_call_delta(self, step: ToolCallDeltaStep) -> tuple[str | None, list[RefEvent]]:
        found_idx = self._find_tool_call_slot(step)
        if found_idx == '__ERROR__':
            return 'UnexpectedModelBehavior', []
        if found_idx is None:
            new_idx = len(self.slots)
            if step.tool_name is None:
                incomplete = RefIncompleteToolCall(
                    args_delta=step.args,
                    tool_call_id=step.tool_call_id,
                    provider_name=step.provider_name,
                    provider_details=step.provider_details,
                )
                self.slots.append(incomplete)
                if step.vendor_part_id is not None:
                    self.vendor_map[step.vendor_part_id] = new_idx
                return None, []
            call = RefToolCall(
                tool_name=step.tool_name,
                args=step.args,
                tool_call_id=step.tool_call_id or self._new_auto_id(),
                provider_name=step.provider_name,
                provider_details=step.provider_details,
            )
            call = _ref_stamp_and_type(call, self.kind_map, self.vis_map)
            self.slots.append(call)
            if step.vendor_part_id is not None:
                self.vendor_map[step.vendor_part_id] = new_idx
            return None, [RefStartEvent(index=new_idx, part=call)]

        existing = self.slots[found_idx]
        if isinstance(existing, RefIncompleteToolCall):
            return self._update_incomplete_tool_call(found_idx, existing, step)
        assert isinstance(existing, RefToolCall)
        return self._update_complete_tool_call(found_idx, existing, step)

    def _tool_call_part(self, step: ToolCallPartStep) -> list[RefEvent]:
        part = RefToolCall(
            tool_name=step.tool_name,
            args=step.args,
            tool_call_id=step.tool_call_id or self._new_auto_id(),
            id=step.id,
            provider_name=step.provider_name,
            provider_details=step.provider_details,
        )
        part = _ref_stamp_and_type(part, self.kind_map, self.vis_map)
        if step.vendor_part_id is None:
            new_idx = len(self.slots)
            self.slots.append(part)
            return [RefStartEvent(index=new_idx, part=part)]
        existing_idx = self.vendor_map.get(step.vendor_part_id)
        existing = self.slots[existing_idx] if existing_idx is not None else None
        if existing_idx is not None and isinstance(existing, RefToolCall) and not existing.native:
            self.slots[existing_idx] = part
            return [RefStartEvent(index=existing_idx, part=part)]
        new_idx = len(self.slots)
        self.slots.append(part)
        self.vendor_map[step.vendor_part_id] = new_idx
        return [RefStartEvent(index=new_idx, part=part)]

    def _direct_part(self, step: DirectPartStep) -> list[RefEvent]:
        slot: RefSlot
        if step.kind == 'text':
            slot = RefText(
                content=step.text_or_name,
                provider_name=step.provider_name,
                provider_details=step.provider_details,
            )
        elif step.kind == 'thinking':
            slot = RefThinking(
                content=step.text_or_name,
                provider_name=step.provider_name,
                provider_details=step.provider_details,
            )
        elif step.kind == 'tool-call':
            slot = RefToolCall(
                tool_name=step.text_or_name,
                args=step.args,
                tool_call_id=step.tool_call_id,
                provider_name=step.provider_name,
                provider_details=step.provider_details,
            )
        elif step.kind == 'builtin-tool-call':
            slot = RefToolCall(
                tool_name=step.text_or_name,
                args=step.args,
                tool_call_id=step.tool_call_id,
                provider_name=step.provider_name,
                provider_details=step.provider_details,
                native=True,
            )
        else:
            slot = RefOtherPart(
                kind=step.kind,
                text_or_name=step.text_or_name,
                args=step.args,
                tool_call_id=step.tool_call_id,
                provider_name=step.provider_name,
                provider_details=step.provider_details,
            )

        if step.vendor_part_id is None:
            new_idx = len(self.slots)
            self.slots.append(slot)
            return [RefStartEvent(index=new_idx, part=slot)]
        existing_idx = self.vendor_map.get(step.vendor_part_id)
        existing = self.slots[existing_idx] if existing_idx is not None else None
        same_type = False
        if existing is not None:
            if isinstance(slot, RefText) and isinstance(existing, RefText):
                same_type = True
            elif isinstance(slot, RefThinking) and isinstance(existing, RefThinking):
                same_type = True
            elif isinstance(slot, RefToolCall) and isinstance(existing, RefToolCall):
                same_type = slot.native == existing.native and (
                    slot.subclass == existing.subclass or slot.subclass == 'base'
                )
            elif isinstance(slot, RefOtherPart) and isinstance(existing, RefOtherPart):
                same_type = slot.kind == existing.kind
        if existing_idx is not None and same_type:
            self.slots[existing_idx] = slot
            return [RefStartEvent(index=existing_idx, part=slot)]
        new_idx = len(self.slots)
        self.slots.append(slot)
        self.vendor_map[step.vendor_part_id] = new_idx
        return [RefStartEvent(index=new_idx, part=slot)]


def run_reference_model(plan: Plan) -> RefModelOutput:
    """Compute expected per-step and final observations directly from `plan`."""
    state = _RefState(plan.tools)
    expectations = tuple(state.step(step) for step in plan.steps)
    final_slots = tuple(state.slots)
    final_restored = tuple(_restore_ref_slot(s) for s in final_slots) if plan.enable_restorer else final_slots
    return RefModelOutput(
        step_expectations=expectations,
        final_slots=final_slots,
        final_restored_slots=final_restored,
        replay_safe=state.replay_safe,
    )


# ---------------------------------------------------------------------------
# Production Driver (ORC-003, ORC-005)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class DriverObservation:
    """Public observations captured from `ModelResponsePartsManager` (and `StreamRestorer`)."""

    kind: Literal['step', 'final']
    step_index: int = -1
    error_type: str | None = None
    emitted_events: tuple[ModelResponseStreamEvent, ...] = ()
    parts_after: tuple[ModelResponsePart, ...] = ()
    slot_parts_after: tuple[ManagedPart, ...] = ()
    vendor_parts_after: dict[VendorId, ManagedPart | None] = field(default_factory=dict[VendorId, ManagedPart | None])
    restored_stream_events: tuple[ModelResponseStreamEvent, ...] = ()
    snapshot_corrupted: bool = False
    replay_parts: tuple[ModelResponsePart, ...] = ()
    unrestored_parts: tuple[ModelResponsePart, ...] = ()
    single_shot_eq: bool = True
    single_shot_repr_eq: bool = True


def _build_direct_part(step: DirectPartStep) -> ModelResponsePart:
    details = _to_dict(step.provider_details)
    if step.kind == 'text':
        return TextPart(content=step.text_or_name, provider_name=step.provider_name, provider_details=details)
    if step.kind == 'thinking':
        return ThinkingPart(content=step.text_or_name, provider_name=step.provider_name, provider_details=details)
    if step.kind == 'tool-call':
        return ToolCallPart(
            tool_name=step.text_or_name,
            args=_to_args(step.args),
            tool_call_id=step.tool_call_id,
            provider_name=step.provider_name,
            provider_details=details,
        )
    if step.kind == 'builtin-tool-call':
        return NativeToolCallPart(
            tool_name=step.text_or_name,
            args=_to_args(step.args),
            tool_call_id=step.tool_call_id,
            provider_name=step.provider_name,
            provider_details=details,
        )
    if step.kind == 'builtin-tool-return':
        return NativeToolReturnPart(
            tool_name=step.text_or_name,
            content=step.text_or_name,
            tool_call_id=step.tool_call_id,
            provider_name=step.provider_name,
            provider_details=details,
        )
    if step.kind == 'file':
        return FilePart(
            content=BinaryContent(data=step.text_or_name.encode(), media_type='text/plain'),
            provider_name=step.provider_name,
            provider_details=details,
        )
    if step.kind == 'compaction':
        return CompactionPart(
            content=step.text_or_name,
            provider_name=step.provider_name,
            provider_details=details,
        )
    assert_never(step.kind)


def _execute_step(manager: ModelResponsePartsManager, step: Step) -> tuple[str | None, list[ModelResponseStreamEvent]]:
    try:
        if isinstance(step, TextDeltaStep):
            events = list(
                manager.handle_text_delta(
                    vendor_part_id=step.vendor_part_id,
                    content=step.content,
                    id=step.id,
                    provider_name=step.provider_name,
                    provider_details=_to_dict(step.provider_details),
                    citations=_to_citations(step.citations),
                    thinking_tags=step.thinking_tags,
                    ignore_leading_whitespace=step.ignore_leading_whitespace,
                )
            )
            return None, events
        if isinstance(step, ThinkingDeltaStep):
            details: dict[str, JsonValue] | Callable[[dict[str, JsonValue] | None], dict[str, JsonValue]] | None
            if step.callback_mode == 'increment':

                def _inc(prev: dict[str, JsonValue] | None) -> dict[str, JsonValue]:
                    raw = prev.get('count', 0) if prev is not None else 0
                    cur = raw if isinstance(raw, int) and not isinstance(raw, bool) else 0
                    return {'count': cur + 1}

                details = _inc
            elif step.callback_mode == 'failing':

                def _fail(prev: dict[str, JsonValue] | None) -> dict[str, JsonValue]:
                    raise RuntimeError('simulated callback failure')

                details = _fail
            else:
                details = _to_dict(step.provider_details)
            events = list(
                manager.handle_thinking_delta(
                    vendor_part_id=step.vendor_part_id,
                    content=step.content,
                    id=step.id,
                    signature=step.signature,
                    provider_name=step.provider_name,
                    provider_details=details,
                )
            )
            return None, events
        if isinstance(step, ToolCallDeltaStep):
            if step.use_events_wrapper:
                events = list(
                    manager.handle_tool_call_delta_events(
                        vendor_part_id=step.vendor_part_id,
                        tool_name=step.tool_name,
                        args=_to_args(step.args),
                        tool_call_id=step.tool_call_id,
                        provider_name=step.provider_name,
                        provider_details=_to_dict(step.provider_details),
                    )
                )
                return None, events
            ev = manager.handle_tool_call_delta(
                vendor_part_id=step.vendor_part_id,
                tool_name=step.tool_name,
                args=_to_args(step.args),
                tool_call_id=step.tool_call_id,
                provider_name=step.provider_name,
                provider_details=_to_dict(step.provider_details),
            )
            return None, [] if ev is None else [ev]
        if isinstance(step, ToolCallPartStep):
            ev = manager.handle_tool_call_part(
                vendor_part_id=step.vendor_part_id,
                tool_name=step.tool_name,
                args=_to_args(step.args),
                tool_call_id=step.tool_call_id,
                id=step.id,
                provider_name=step.provider_name,
                provider_details=_to_dict(step.provider_details),
            )
            return None, [ev]
        if isinstance(step, DirectPartStep):
            ev = manager.handle_part(vendor_part_id=step.vendor_part_id, part=_build_direct_part(step))
            return None, [ev]
        assert_never(step)
    except UnexpectedModelBehavior:
        return 'UnexpectedModelBehavior', []
    except RuntimeError:
        return 'RuntimeError', []


def _read_all_slots(manager: ModelResponsePartsManager) -> tuple[ManagedPart, ...]:
    slots: list[ManagedPart] = []
    idx = 0
    while True:
        try:
            slots.append(manager.get_part(idx))
            idx += 1
        except IndexError:
            return tuple(slots)


def _feed_restorer(
    restorer: StreamRestorer, raw_events: Sequence[ModelResponseStreamEvent]
) -> list[ModelResponseStreamEvent]:
    out: list[ModelResponseStreamEvent] = []
    for ev in raw_events:
        if isinstance(ev, PartStartEvent):
            out.extend(restorer.flush_text())
        out.append(restorer.restore(ev))
    return out


def _apply_snapshot_isolation_probe(
    step: Step,
    emitted: Sequence[ModelResponseStreamEvent],
    pending_snapshots: list[tuple[int, ModelResponsePart, dict[str, JsonValue]]],
    manager: ModelResponsePartsManager,
) -> bool:
    """Mutate earlier PartStartEvent.part.provider_details after a subsequent string-buffered delta on that slot."""
    corrupted = False
    is_string_delta = (
        (isinstance(step, TextDeltaStep) and bool(step.content))
        or (isinstance(step, ThinkingDeltaStep) and bool(step.content))
        or (isinstance(step, ToolCallDeltaStep) and isinstance(step.args, str) and bool(step.args))
    )
    updated_delta_slots = {ev.index for ev in emitted if isinstance(ev, PartDeltaEvent)}
    if is_string_delta and updated_delta_slots:
        for slot_idx, snap_part, expected_dict in list(pending_snapshots):
            if slot_idx not in updated_delta_slots or snap_part.provider_details is None:
                continue
            snap_part.provider_details['__oracle_probe__'] = 999
            current = manager.get_part(slot_idx)
            if not isinstance(current, ToolCallPartDelta) and current.provider_details is not None:
                if '__oracle_probe__' in current.provider_details:
                    corrupted = True
            snap_part.provider_details.clear()
            snap_part.provider_details.update(expected_dict)
    for ev in emitted:
        if isinstance(ev, PartStartEvent):
            pending_snapshots[:] = [item for item in pending_snapshots if item[0] != ev.index]
            if ev.part.provider_details is not None:
                pending_snapshots.append((ev.index, ev.part, dict(ev.part.provider_details)))
    return corrupted


def _single_shot_matches(
    manager: ModelResponsePartsManager,
    params: ModelRequestParameters,
    seen_vendor_ids: Sequence[VendorId],
) -> tuple[bool, bool]:
    shadow = ModelResponsePartsManager(model_request_parameters=params)
    slot_to_vid: dict[int, VendorId] = {}
    all_slots = _read_all_slots(manager)
    for vid in seen_vendor_ids:
        got = manager.get_part_by_vendor_id(vid)
        if got is None:
            continue
        matched = [idx for idx, slot_part in enumerate(all_slots) if slot_part == got and idx not in slot_to_vid]
        slot_to_vid[matched[0]] = vid
    if len(slot_to_vid) != len(all_slots) or any(isinstance(p, ToolCallPartDelta) for p in all_slots):
        return True, True
    for idx, slot_part in enumerate(all_slots):
        assert not isinstance(slot_part, ToolCallPartDelta)
        shadow.handle_part(vendor_part_id=slot_to_vid[idx], part=replace(slot_part))
    return manager == shadow, repr(manager) == repr(shadow)


def run_driver(plan: Plan, trace: Trace[DriverObservation]) -> None:
    """Execute `plan` against `ModelResponsePartsManager` and record public observations."""
    params = _build_parameters(plan.tools)
    manager = ModelResponsePartsManager(model_request_parameters=params)
    unrestored_manager = ModelResponsePartsManager(model_request_parameters=params) if plan.enable_restorer else None
    restorer = StreamRestorer() if plan.enable_restorer else None
    if restorer is not None:
        manager.special_token_restorer = restorer

    replay_manager = ModelResponsePartsManager(model_request_parameters=params)
    seen_vendor_ids: list[VendorId] = []
    pending_snapshots: list[tuple[int, ModelResponsePart, dict[str, JsonValue]]] = []

    for step_idx, step in enumerate(plan.steps):
        if step.vendor_part_id is not None and step.vendor_part_id not in seen_vendor_ids:
            seen_vendor_ids.append(step.vendor_part_id)

        error_type, raw_events = _execute_step(manager, step)
        if unrestored_manager is not None:
            _execute_step(unrestored_manager, step)

        step_events = _feed_restorer(restorer, raw_events) if restorer is not None else raw_events
        for ev in step_events:
            replay_manager.apply_event(ev)

        corrupted = _apply_snapshot_isolation_probe(
            step,
            raw_events,
            pending_snapshots,
            manager,
        )
        vendor_parts = {vid: manager.get_part_by_vendor_id(vid) for vid in seen_vendor_ids}
        trace.observe(
            'step',
            DriverObservation(
                kind='step',
                step_index=step_idx,
                error_type=error_type,
                emitted_events=tuple(raw_events),
                parts_after=tuple(manager.get_parts()),
                slot_parts_after=_read_all_slots(manager),
                vendor_parts_after=vendor_parts,
                restored_stream_events=tuple(step_events) if restorer is not None else (),
                snapshot_corrupted=corrupted,
                replay_parts=tuple(replay_manager.get_parts()),
            ),
        )

    flushed_events: Sequence[ModelResponseStreamEvent] = restorer.flush() if restorer is not None else ()
    for ev in flushed_events:
        replay_manager.apply_event(ev)

    final_parts = manager.get_parts()
    unrestored_parts = unrestored_manager.get_parts() if unrestored_manager is not None else final_parts
    single_shot_eq, single_shot_repr_eq = (
        (True, True) if plan.enable_restorer else _single_shot_matches(manager, params, seen_vendor_ids)
    )

    trace.observe(
        'final',
        DriverObservation(
            kind='final',
            parts_after=tuple(final_parts),
            slot_parts_after=_read_all_slots(manager),
            restored_stream_events=tuple(flushed_events),
            replay_parts=tuple(replay_manager.get_parts()),
            unrestored_parts=tuple(unrestored_parts),
            single_shot_eq=single_shot_eq,
            single_shot_repr_eq=single_shot_repr_eq,
        ),
    )


# ---------------------------------------------------------------------------
# Checker (ORC-001, ORC-003, ORC-005)
# ---------------------------------------------------------------------------


def _incomplete_tool_matches(actual: ManagedPart, ref: RefIncompleteToolCall) -> tuple[bool, str]:
    ok = (
        isinstance(actual, ToolCallPartDelta)
        and actual.args_delta == _to_args(ref.args_delta)
        and actual.tool_call_id == ref.tool_call_id
        and actual.provider_name == ref.provider_name
        and actual.provider_details == _to_dict(ref.provider_details)
    )
    return ok, f'incomplete tool delta mismatch: actual={actual!r}, ref={ref!r}'


def _tool_call_matches(actual: ManagedPart, ref: RefToolCall, resolved_ids: dict[int, str]) -> tuple[bool, str]:
    expected_cls: type[ModelResponsePart] = (
        NativeToolCallPart
        if ref.native
        else ToolSearchCallPart
        if ref.subclass == 'tool-search'
        else LoadCapabilityCallPart
        if ref.subclass == 'capability-load'
        else ToolCallPart
    )
    if isinstance(ref.tool_call_id, RefAutoId):
        known = resolved_ids.get(ref.tool_call_id.slot_token)
        actual_id = actual.tool_call_id if isinstance(actual, ToolCallPart | NativeToolCallPart) else None
        id_ok = bool(actual_id) and (known is None or actual_id == known)
        if id_ok and known is None:
            assert actual_id
            resolved_ids[ref.tool_call_id.slot_token] = actual_id
    else:
        id_ok = isinstance(actual, ToolCallPart | NativeToolCallPart) and actual.tool_call_id == ref.tool_call_id

    ok = (
        type(actual) is expected_cls
        and isinstance(actual, ToolCallPart | NativeToolCallPart)
        and id_ok
        and actual.tool_name == ref.tool_name
        and actual.args == _to_args(ref.args)
        and actual.id == ref.id
        and actual.provider_name == ref.provider_name
        and actual.provider_details == _to_dict(ref.provider_details)
        and actual.tool_kind == ref.tool_kind
        and actual.ui_visibility == ref.ui_visibility
    )
    return ok, f'tool call mismatch: actual={actual!r}, ref={ref!r}'


def _other_part_matches(actual: ManagedPart, ref: RefOtherPart) -> tuple[bool, str]:
    if ref.kind == 'builtin-tool-return':
        ok = (
            isinstance(actual, NativeToolReturnPart)
            and actual.tool_name == ref.text_or_name
            and actual.content == ref.text_or_name
            and actual.tool_call_id == ref.tool_call_id
        )
    elif ref.kind == 'file':
        ok = isinstance(actual, FilePart) and actual.content.data == ref.text_or_name.encode()
    else:
        ok = isinstance(actual, CompactionPart) and actual.content == ref.text_or_name
    ok = ok and actual.provider_name == ref.provider_name and actual.provider_details == _to_dict(ref.provider_details)
    return ok, f'other part mismatch: actual={actual!r}, ref={ref!r}'


def _slot_matches(
    actual: ManagedPart,
    ref: RefSlot,
    resolved_ids: dict[int, str],
) -> tuple[bool, str]:
    if isinstance(ref, RefIncompleteToolCall):
        return _incomplete_tool_matches(actual, ref)
    if isinstance(ref, RefText):
        expected = TextPart(
            content=ref.content,
            id=ref.id,
            provider_name=ref.provider_name,
            provider_details=_to_dict(ref.provider_details),
            citations=_to_citations(ref.citations),
        )
        return (isinstance(actual, TextPart) and actual == expected), f'{actual!r} != {expected!r}'
    if isinstance(ref, RefThinking):
        expected_thinking = ThinkingPart(
            content=ref.content,
            id=ref.id,
            signature=ref.signature,
            provider_name=ref.provider_name,
            provider_details=_to_dict(ref.provider_details),
        )
        return (
            isinstance(actual, ThinkingPart) and actual == expected_thinking
        ), f'{actual!r} != {expected_thinking!r}'
    if isinstance(ref, RefToolCall):
        return _tool_call_matches(actual, ref, resolved_ids)
    if isinstance(ref, RefOtherPart):
        return _other_part_matches(actual, ref)
    assert_never(ref)


def _independent_reduce_events(events: Sequence[ModelResponseStreamEvent]) -> list[ModelResponsePart]:
    """Pure independent event reducer matching `PartStartEvent` / `PartDeltaEvent` semantics."""
    by_index: dict[int, ModelResponsePart] = {}
    order: list[int] = []
    for ev in events:
        if isinstance(ev, PartStartEvent):
            if ev.index not in by_index:
                order.append(ev.index)
            by_index[ev.index] = replace(ev.part)
        else:
            assert isinstance(ev, PartDeltaEvent)
            cur = by_index[ev.index]
            d = ev.delta
            if isinstance(cur, TextPart) and isinstance(d, TextPartDelta):
                merged_details = {**(cur.provider_details or {}), **(d.provider_details or {})} or None
                by_index[ev.index] = replace(
                    cur,
                    content=cur.content + d.content_delta,
                    provider_name=d.provider_name or cur.provider_name,
                    provider_details=merged_details,
                    citations=cur.citations if d.citations_delta is None else d.citations_delta,
                )
            elif isinstance(cur, ThinkingPart) and isinstance(d, ThinkingPartDelta):
                resolved = (
                    d.provider_details(cur.provider_details) if callable(d.provider_details) else d.provider_details
                )
                merged_details = {**(cur.provider_details or {}), **(resolved or {})} or None
                by_index[ev.index] = replace(
                    cur,
                    content=cur.content + d.content_delta if d.content_delta else cur.content,
                    signature=d.signature_delta if d.signature_delta is not None else cur.signature,
                    provider_name=d.provider_name if d.provider_name is not None else cur.provider_name,
                    provider_details=merged_details,
                )
            else:
                assert isinstance(cur, ToolCallPart | NativeToolCallPart) and isinstance(d, ToolCallPartDelta)
                new_name = cur.tool_name + d.tool_name_delta if d.tool_name_delta else cur.tool_name
                new_args = cur.args
                if isinstance(d.args_delta, str):
                    cur_str = cur.args if isinstance(cur.args, str) else ''
                    new_args = cur_str + d.args_delta
                elif isinstance(d.args_delta, dict):
                    cur_dict = cur.args if isinstance(cur.args, dict) else {}
                    new_args = {**cur_dict, **d.args_delta}
                merged_details = (
                    {**(cur.provider_details or {}), **d.provider_details}
                    if d.provider_details
                    else cur.provider_details
                )
                by_index[ev.index] = replace(
                    cur,
                    tool_name=new_name,
                    args=new_args,
                    tool_call_id=d.tool_call_id if d.tool_call_id else cur.tool_call_id,
                    provider_name=d.provider_name if d.provider_name else cur.provider_name,
                    provider_details=merged_details,
                )
    return [by_index[idx] for idx in order]


def _law_for_slot_mismatch(ref: RefSlot, step: Step | None) -> Law:
    if isinstance(ref, RefToolCall | RefIncompleteToolCall) or isinstance(step, ToolCallDeltaStep | ToolCallPartStep):
        return LAW_TOOL_CALL_PROMOTION
    return LAW_ROUTING_AND_ATOMICITY


def _check_event_delta(
    ev: PartDeltaEvent,
    ref_ev: RefDeltaEvent,
    resolved_ids: dict[int, str],
    plan: Plan,
    step_idx: int,
) -> None:
    check_law(
        ev.index == ref_ev.index,
        LAW_ROUTING_AND_ATOMICITY,
        checkpoint=f'step[{step_idx}].event_index',
        detail=f'PartDeltaEvent index {ev.index} != expected {ref_ev.index}',
        counterexample=plan,
    )
    if isinstance(ref_ev.delta, RefTextDelta):
        check_law(
            isinstance(ev.delta, TextPartDelta),
            LAW_EVENT_REPLAY,
            checkpoint=f'step[{step_idx}].delta_type',
            detail=f'expected TextPartDelta, got {ev.delta!r}',
            counterexample=plan,
        )
        assert isinstance(ev.delta, TextPartDelta)
        expected_delta = TextPartDelta(
            content_delta=ref_ev.delta.content_delta,
            provider_name=ref_ev.delta.provider_name,
            provider_details=_to_dict(ref_ev.delta.provider_details),
            citations_delta=_to_citations(ref_ev.delta.citations_delta),
        )
        check_law(
            ev.delta == expected_delta,
            LAW_EVENT_REPLAY,
            checkpoint=f'step[{step_idx}].text_delta',
            detail=f'{ev.delta!r} != {expected_delta!r}',
            counterexample=plan,
        )
    elif isinstance(ref_ev.delta, RefThinkingDelta):
        check_law(
            isinstance(ev.delta, ThinkingPartDelta),
            LAW_EVENT_REPLAY,
            checkpoint=f'step[{step_idx}].delta_type',
            detail=f'expected ThinkingPartDelta, got {ev.delta!r}',
            counterexample=plan,
        )
        assert isinstance(ev.delta, ThinkingPartDelta)
        check_law(
            ev.delta.content_delta == ref_ev.delta.content_delta
            and ev.delta.signature_delta == ref_ev.delta.signature_delta
            and ev.delta.provider_name == ref_ev.delta.provider_name
            and (
                callable(ev.delta.provider_details)
                or ev.delta.provider_details == _to_dict(ref_ev.delta.provider_details)
            ),
            LAW_EVENT_REPLAY,
            checkpoint=f'step[{step_idx}].thinking_delta',
            detail=f'{ev.delta!r} != {ref_ev.delta!r}',
            counterexample=plan,
        )
    elif isinstance(ref_ev.delta, RefToolDelta):
        check_law(
            isinstance(ev.delta, ToolCallPartDelta),
            LAW_TOOL_CALL_PROMOTION,
            checkpoint=f'step[{step_idx}].delta_type',
            detail=f'expected ToolCallPartDelta, got {ev.delta!r}',
            counterexample=plan,
        )
        assert isinstance(ev.delta, ToolCallPartDelta)
        if isinstance(ref_ev.delta.tool_call_id, RefAutoId):
            known = resolved_ids.get(ref_ev.delta.tool_call_id.slot_token)
            check_law(
                bool(ev.delta.tool_call_id) and (known is None or ev.delta.tool_call_id == known),
                LAW_TOOL_CALL_PROMOTION,
                checkpoint=f'step[{step_idx}].delta_tool_call_id',
                detail=f'delta tool_call_id {ev.delta.tool_call_id!r} != expected {known!r}',
                counterexample=plan,
            )
            assert ev.delta.tool_call_id
            resolved_ids[ref_ev.delta.tool_call_id.slot_token] = ev.delta.tool_call_id
        else:
            check_law(
                ev.delta.tool_call_id == ref_ev.delta.tool_call_id,
                LAW_TOOL_CALL_PROMOTION,
                checkpoint=f'step[{step_idx}].delta_tool_call_id',
                detail=f'delta tool_call_id {ev.delta.tool_call_id!r} != {ref_ev.delta.tool_call_id!r}',
                counterexample=plan,
            )
        check_law(
            ev.delta.tool_name_delta == ref_ev.delta.tool_name_delta
            and ev.delta.args_delta == _to_args(ref_ev.delta.args_delta)
            and ev.delta.provider_name == ref_ev.delta.provider_name
            and ev.delta.provider_details == _to_dict(ref_ev.delta.provider_details),
            LAW_TOOL_CALL_PROMOTION,
            checkpoint=f'step[{step_idx}].tool_delta',
            detail=f'{ev.delta!r} != {ref_ev.delta!r}',
            counterexample=plan,
        )
    else:
        assert_never(ref_ev.delta)


def check_oracle(plan: Plan, expected: RefModelOutput, trace: Trace[DriverObservation]) -> None:
    """Compare all recorded `DriverObservation`s against `expected` and attribute failures."""
    resolved_ids: dict[int, str] = {}
    step_obs = trace.at('step')
    check_law(
        len(step_obs) == len(expected.step_expectations),
        LAW_EVENT_REPLAY,
        checkpoint='trace.step_count',
        detail=f'observed {len(step_obs)} steps, expected {len(expected.step_expectations)}',
        counterexample=plan,
    )

    accumulated_raw: list[ModelResponseStreamEvent] = []
    accumulated_restored: list[ModelResponseStreamEvent] = []

    for idx, (obs, ref) in enumerate(zip(step_obs, expected.step_expectations)):
        step = plan.steps[idx]
        check_law(
            obs.error_type == ref.error_type,
            LAW_ROUTING_AND_ATOMICITY,
            checkpoint=f'step[{idx}].error',
            detail=f'observed error={obs.error_type!r}, expected={ref.error_type!r}',
            counterexample=plan,
        )
        check_law(
            not obs.snapshot_corrupted,
            LAW_BUFFERING_AND_RESTORATION,
            checkpoint=f'step[{idx}].snapshot_isolation',
            detail='mutating earlier PartStartEvent.part.provider_details mutated manager state',
            counterexample=plan,
        )
        check_law(
            len(obs.emitted_events) == len(ref.events),
            LAW_TOOL_CALL_PROMOTION if isinstance(step, ToolCallDeltaStep) else LAW_ROUTING_AND_ATOMICITY,
            checkpoint=f'step[{idx}].event_count',
            detail=f'emitted {len(obs.emitted_events)} events, expected {len(ref.events)}',
            counterexample=plan,
        )
        for ev, ref_ev in zip(obs.emitted_events, ref.events):
            if isinstance(ref_ev, RefStartEvent):
                check_law(
                    isinstance(ev, PartStartEvent) and ev.index == ref_ev.index,
                    LAW_ROUTING_AND_ATOMICITY,
                    checkpoint=f'step[{idx}].part_start_index',
                    detail=f'got {ev!r}, expected PartStartEvent(index={ref_ev.index})',
                    counterexample=plan,
                )
                assert isinstance(ev, PartStartEvent)
                ok, reason = _slot_matches(ev.part, ref_ev.part, resolved_ids)
                check_law(
                    ok,
                    _law_for_slot_mismatch(ref_ev.part, step),
                    checkpoint=f'step[{idx}].part_start_payload',
                    detail=reason,
                    counterexample=plan,
                )
            else:
                check_law(
                    isinstance(ev, PartDeltaEvent),
                    LAW_EVENT_REPLAY,
                    checkpoint=f'step[{idx}].event_kind',
                    detail=f'expected PartDeltaEvent, got {ev!r}',
                    counterexample=plan,
                )
                assert isinstance(ev, PartDeltaEvent)
                _check_event_delta(ev, ref_ev, resolved_ids, plan, idx)

        accumulated_raw.extend(obs.emitted_events)
        accumulated_restored.extend(obs.restored_stream_events)

        if not plan.enable_restorer:
            check_law(
                len(obs.slot_parts_after) == len(ref.slots),
                LAW_ROUTING_AND_ATOMICITY,
                checkpoint=f'step[{idx}].slot_count',
                detail=f'got {len(obs.slot_parts_after)} slots, expected {len(ref.slots)}',
                counterexample=plan,
            )
            for s_idx, (actual_slot, ref_slot) in enumerate(zip(obs.slot_parts_after, ref.slots)):
                ok, reason = _slot_matches(actual_slot, ref_slot, resolved_ids)
                check_law(
                    ok,
                    _law_for_slot_mismatch(ref_slot, step),
                    checkpoint=f'step[{idx}].slot[{s_idx}]',
                    detail=reason,
                    counterexample=plan,
                )
            expected_complete = [s for s in obs.slot_parts_after if not isinstance(s, ToolCallPartDelta)]
            check_law(
                list(obs.parts_after) == expected_complete,
                LAW_TOOL_CALL_PROMOTION,
                checkpoint=f'step[{idx}].get_parts_excludes_deltas',
                detail=f'get_parts()={obs.parts_after!r} != complete_slots={expected_complete!r}',
                counterexample=plan,
            )
            for vid, expected_slot_idx in ref.vendor_indices.items():
                got_by_vid = obs.vendor_parts_after.get(vid)
                check_law(
                    got_by_vid == obs.slot_parts_after[expected_slot_idx],
                    LAW_ROUTING_AND_ATOMICITY,
                    checkpoint=f'step[{idx}].get_part_by_vendor_id({vid!r})',
                    detail=f'{got_by_vid!r} != slot[{expected_slot_idx}] {obs.slot_parts_after[expected_slot_idx]!r}',
                    counterexample=plan,
                )
            reduced = _independent_reduce_events(accumulated_raw)
            if ref.replay_safe:
                check_law(
                    reduced == list(obs.parts_after),
                    LAW_EVENT_REPLAY,
                    checkpoint=f'step[{idx}].independent_event_replay',
                    detail=f'reduced={reduced!r} != get_parts()={list(obs.parts_after)!r}',
                    counterexample=plan,
                )
                check_law(
                    list(obs.replay_parts) == list(obs.parts_after),
                    LAW_EVENT_REPLAY,
                    checkpoint=f'step[{idx}].apply_event_replay',
                    detail=f'replay={list(obs.replay_parts)!r} != get_parts()={list(obs.parts_after)!r}',
                    counterexample=plan,
                )
        else:
            # With StreamRestorer active, replaying restored events emitted so far must match get_parts()
            # at every step (restore_part_so_far hides held prefixes so snapshots never overlap flush).
            if ref.replay_safe:
                reduced_restored = _independent_reduce_events(accumulated_restored)
                check_law(
                    reduced_restored == list(obs.parts_after),
                    LAW_BUFFERING_AND_RESTORATION,
                    checkpoint=f'step[{idx}].stream_restorer_step_sync',
                    detail=f'restored_replay={reduced_restored!r} != get_parts()={list(obs.parts_after)!r}',
                    counterexample=plan,
                )

    final_obs = trace.last('final')
    if plan.enable_restorer:
        accumulated_restored.extend(final_obs.restored_stream_events)
        if expected.replay_safe:
            reduced_final = _independent_reduce_events(accumulated_restored)
            check_law(
                reduced_final == list(final_obs.parts_after),
                LAW_BUFFERING_AND_RESTORATION,
                checkpoint='final.stream_restorer_replay',
                detail=f'restored_replay={reduced_final!r} != get_parts()={list(final_obs.parts_after)!r}',
                counterexample=plan,
            )
            check_law(
                list(final_obs.replay_parts) == list(final_obs.parts_after),
                LAW_EVENT_REPLAY,
                checkpoint='final.apply_event_with_restorer',
                detail=f'replay={list(final_obs.replay_parts)!r} != get_parts()={list(final_obs.parts_after)!r}',
                counterexample=plan,
            )
        expected_at_rest = restore_special_tokens_in_parts(list(final_obs.unrestored_parts))
        complete_restored_refs = [
            s for s in expected.final_restored_slots if not isinstance(s, ToolCallPartDelta | RefIncompleteToolCall)
        ]
        aligned_at_rest = [
            replace(ap, tool_call_id=sp.tool_call_id)
            if (
                isinstance(ref_slot, RefToolCall)
                and isinstance(ref_slot.tool_call_id, RefAutoId)
                and isinstance(ap, ToolCallPart)
                and isinstance(sp, ToolCallPart)
                and bool(ap.tool_call_id)
            )
            else ap
            for sp, ap, ref_slot in zip(final_obs.parts_after, expected_at_rest, complete_restored_refs)
        ]
        check_law(
            len(final_obs.parts_after) == len(expected_at_rest) and list(final_obs.parts_after) == aligned_at_rest,
            LAW_BUFFERING_AND_RESTORATION,
            checkpoint='final.stream_vs_at_rest_restoration',
            detail=f'stream={list(final_obs.parts_after)!r} != at_rest={expected_at_rest!r}',
            counterexample=plan,
        )
        check_law(
            len(final_obs.parts_after) == len(complete_restored_refs),
            LAW_BUFFERING_AND_RESTORATION,
            checkpoint='final.restored_count',
            detail=f'got {len(final_obs.parts_after)} parts, expected {len(complete_restored_refs)}',
            counterexample=plan,
        )
        for p_idx, (actual_part, ref_slot) in enumerate(zip(final_obs.parts_after, complete_restored_refs)):
            ok, reason = _slot_matches(actual_part, ref_slot, resolved_ids)
            check_law(
                ok,
                LAW_BUFFERING_AND_RESTORATION,
                checkpoint=f'final.restored_part[{p_idx}]',
                detail=reason,
                counterexample=plan,
            )
    else:
        check_law(
            final_obs.single_shot_eq and final_obs.single_shot_repr_eq,
            LAW_BUFFERING_AND_RESTORATION,
            checkpoint='final.eq_and_repr',
            detail=f'single_shot_eq={final_obs.single_shot_eq}, single_shot_repr_eq={final_obs.single_shot_repr_eq}',
            counterexample=plan,
        )


ORACLE: Oracle[Plan, RefModelOutput, DriverObservation] = Oracle(
    laws=LAWS,
    model=run_reference_model,
    driver=run_driver,
    check=check_oracle,
)

# ---------------------------------------------------------------------------
# Hypothesis Grammar (ORC-004)
# ---------------------------------------------------------------------------

_VENDOR_IDS: st.SearchStrategy[VendorId | None] = st.sampled_from(
    [None, 0, 1, 'text', 'tool', ('content', 0), ('reasoning', 'summary', 0)]
)
_PROVIDER_NAMES: st.SearchStrategy[str | None] = st.sampled_from([None, 'openai', 'anthropic', 'google'])
_SMALL_KEYS: st.SearchStrategy[str] = st.sampled_from(['a', 'b', 'stable', 'phase'])
_SMALL_VALUES: st.SearchStrategy[JsonValue] = st.sampled_from([1, True, 'v', 'other'])
_DETAILS: st.SearchStrategy[DetailsTuple | None] = st.one_of(
    st.none(),
    st.just(()),  # empty dict normalization boundary
    st.lists(st.tuples(_SMALL_KEYS, _SMALL_VALUES), min_size=1, max_size=2, unique_by=lambda kv: kv[0]).map(tuple),
)
_TEXT_CHUNKS: st.SearchStrategy[str] = st.sampled_from(
    [
        '',
        ' ',
        '\n\t',
        'hello',
        ' world',
        '<think>',
        '</think>',
        '<',
        '\u200d',
        '\u200b',
        '|im_start|>',
        '<\u200d|im',
        '_start|>',
        '[',
        'INST]',
        ']',
        '~b]',
        'not_a_token>',
    ]
)
_JSON_CHUNKS: st.SearchStrategy[str] = st.sampled_from(
    [
        '',
        '{"id":',
        '"cap_1"}',
        '{"queries":',
        '["alpha"]}',
        '{"q":"<',
        '\\u200d',
        '|im_start|>"}',
        '<\u200d|im',
        '_start|>"}',
        '{"q":"<\u200dnot"}',
    ]
)
_DICT_ARGS: st.SearchStrategy[DetailsTuple] = st.sampled_from(
    [
        (('id', 'cap_1'),),
        (('wrong', 1),),
        (('queries', ['q1']),),
        (('k', '<\u200d|im_start|>'),),
        (('x', 1),),
    ]
)
_TOOL_NAMES: st.SearchStrategy[str] = st.sampled_from(
    ['alpha', 'load_capability', 'tool_search', 'final_result', 'ext_tool', 'approval_tool', 'custom_tool']
)
_CITATIONS: st.SearchStrategy[tuple[CitationSpec, ...] | None] = st.one_of(
    st.none(),
    st.none(),
    st.just((('https://example.com/1', 'Doc 1'),)),
    st.just((('https://example.com/2', None),)),
)

_DEFAULT_TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(name='alpha', role='function', kind='function'),
    ToolSpec(
        name='load_capability', role='function', kind='function', tool_kind='capability-load', ui_visibility='private'
    ),
    ToolSpec(name='tool_search', role='function', kind='function', tool_kind='tool-search', ui_visibility='public'),
    ToolSpec(name='ext_tool', role='function', kind='external', ui_visibility='private'),
    ToolSpec(name='approval_tool', role='function', kind='unapproved', ui_visibility='private'),
    ToolSpec(name='custom_tool', role='function', kind='function', tool_kind='custom-kind', ui_visibility='private'),
    ToolSpec(name='final_result', role='output', kind='output', ui_visibility='private'),
    ToolSpec(name='final_result_fn', role='function', kind='function', ui_visibility='private'),
)


@st.composite
def _steps(draw: st.DrawFn, *, allow_overwrite: bool, allow_empty_details: bool) -> Step:
    kind = draw(
        st.sampled_from(['text', 'thinking', 'tool_delta', 'tool_part', 'direct_part'])
        if allow_overwrite
        else st.sampled_from(['text', 'thinking', 'tool_delta'])
    )
    details_strategy = (
        _DETAILS
        if allow_empty_details
        else st.one_of(
            st.none(),
            st.lists(st.tuples(_SMALL_KEYS, _SMALL_VALUES), min_size=1, max_size=2, unique_by=lambda kv: kv[0]).map(
                tuple
            ),
        )
    )
    vid = draw(_VENDOR_IDS)
    if kind == 'text':
        use_tags = vid is not None and draw(st.booleans())
        return TextDeltaStep(
            vendor_part_id=vid,
            content=draw(_TEXT_CHUNKS),
            id=draw(st.sampled_from([None, 'txt_1'])),
            provider_name=draw(_PROVIDER_NAMES),
            provider_details=draw(details_strategy),
            citations=draw(_CITATIONS),
            thinking_tags=('<think>', '</think>') if use_tags else None,
            ignore_leading_whitespace=draw(st.booleans()),
        )
    if kind == 'thinking':
        cb_mode: Literal['none', 'increment', 'failing'] = draw(
            st.sampled_from(['none', 'none', 'increment', 'failing'])
        )
        return ThinkingDeltaStep(
            vendor_part_id=vid,
            content=draw(st.one_of(st.none(), _TEXT_CHUNKS)),
            id=draw(st.sampled_from([None, 'th_1'])),
            signature=draw(st.sampled_from([None, 'sig_abc'])),
            provider_name=draw(_PROVIDER_NAMES),
            provider_details=None if cb_mode != 'none' else draw(details_strategy),
            callback_mode=cb_mode,
        )
    if kind == 'tool_delta':
        return ToolCallDeltaStep(
            vendor_part_id=vid,
            tool_name=draw(st.one_of(st.none(), _TOOL_NAMES, st.sampled_from(['', 'load_', 'capability', '_fn']))),
            args=draw(st.one_of(st.none(), _JSON_CHUNKS, _DICT_ARGS)),
            tool_call_id=draw(st.sampled_from([None, 'call_1', 'call_2'])),
            provider_name=draw(_PROVIDER_NAMES),
            provider_details=draw(details_strategy),
            use_events_wrapper=draw(st.booleans()),
        )
    if kind == 'tool_part':
        return ToolCallPartStep(
            vendor_part_id=vid,
            tool_name=draw(_TOOL_NAMES),
            args=draw(st.one_of(st.none(), _JSON_CHUNKS, _DICT_ARGS)),
            tool_call_id=draw(st.sampled_from([None, 'call_1'])),
            id=draw(st.sampled_from([None, 'tc_1'])),
            provider_name=draw(_PROVIDER_NAMES),
            provider_details=draw(details_strategy),
        )
    part_kind: Literal[
        'text', 'thinking', 'tool-call', 'builtin-tool-call', 'builtin-tool-return', 'file', 'compaction'
    ] = draw(
        st.sampled_from(
            ['text', 'thinking', 'tool-call', 'builtin-tool-call', 'builtin-tool-return', 'file', 'compaction']
        )
    )
    return DirectPartStep(
        vendor_part_id=vid,
        kind=part_kind,
        text_or_name=draw(
            _TOOL_NAMES if part_kind in ('tool-call', 'builtin-tool-call', 'builtin-tool-return') else _TEXT_CHUNKS
        ),
        args=draw(st.one_of(st.none(), _DICT_ARGS)) if part_kind in ('tool-call', 'builtin-tool-call') else None,
        provider_name=draw(_PROVIDER_NAMES),
        provider_details=draw(details_strategy),
    )


@st.composite
def plans(draw: st.DrawFn) -> Plan:
    """Generate legal `ModelResponsePartsManager` histories covering all declared axes."""
    enable_restorer = draw(st.booleans())
    steps = tuple(
        draw(
            st.lists(
                _steps(allow_overwrite=not enable_restorer, allow_empty_details=not enable_restorer),
                min_size=1,
                max_size=12,
            )
        )
    )
    return Plan(tools=_DEFAULT_TOOLS, enable_restorer=enable_restorer, steps=steps)


# ---------------------------------------------------------------------------
# Property campaign
# ---------------------------------------------------------------------------


@ORACLE_SETTINGS
@given(plans())
def test_parts_manager_oracle_properties(plan: Plan) -> None:
    """All four behavioral laws hold across Hypothesis-generated histories."""
    ORACLE.verify(plan)


# ---------------------------------------------------------------------------
# Constructed boundary witnesses & declared reach (ORC-004, ORC-015, ORC-016)
# ---------------------------------------------------------------------------

CONSTRUCTED_BOUNDARIES: dict[str, Plan] = {
    'keyed_interleaved_text_and_tool': Plan(
        tools=_DEFAULT_TOOLS,
        steps=(
            TextDeltaStep(
                vendor_part_id='t1', content='hello ', provider_name='openai', provider_details=(('stable', 1),)
            ),
            ToolCallDeltaStep(vendor_part_id='c1', tool_name='alpha', args='{"x":', provider_details=(('stable', 2),)),
            TextDeltaStep(vendor_part_id='t1', content='world', citations=(('https://example.com/1', 'Doc'),)),
            ToolCallDeltaStep(vendor_part_id='c1', args='1}'),
        ),
    ),
    'unkeyed_routing_and_tool_name_splits': Plan(
        tools=_DEFAULT_TOOLS,
        steps=(
            TextDeltaStep(vendor_part_id=None, content='first '),
            TextDeltaStep(vendor_part_id=None, content='part'),
            ToolCallDeltaStep(vendor_part_id=None, tool_name='alpha', args='{"a":'),
            ToolCallDeltaStep(vendor_part_id=None, tool_name=None, args='1}'),
            ToolCallDeltaStep(vendor_part_id=None, tool_name='alpha', args='{}'),
            TextDeltaStep(vendor_part_id=None, content='after'),
        ),
    ),
    'embedded_thinking_tags_and_whitespace': Plan(
        tools=_DEFAULT_TOOLS,
        steps=(
            TextDeltaStep(vendor_part_id='t', content='   \n', ignore_leading_whitespace=True),
            TextDeltaStep(vendor_part_id='t', content='lead', ignore_leading_whitespace=True),
            TextDeltaStep(vendor_part_id='t', content='<think>', thinking_tags=('<think>', '</think>')),
            TextDeltaStep(vendor_part_id='t', content='inner ', thinking_tags=('<think>', '</think>')),
            TextDeltaStep(vendor_part_id='t', content='thought', thinking_tags=('<think>', '</think>')),
            TextDeltaStep(vendor_part_id='t', content='</think>', thinking_tags=('<think>', '</think>')),
            TextDeltaStep(vendor_part_id='t', content='tail', thinking_tags=('<think>', '</think>')),
        ),
    ),
    'incomplete_tool_call_buffered_then_promoted': Plan(
        tools=_DEFAULT_TOOLS,
        steps=(
            ToolCallDeltaStep(
                vendor_part_id='cap',
                tool_name=None,
                args='{"id":',
                provider_name='anthropic',
                provider_details=(('stable', 1),),
                use_events_wrapper=True,
            ),
            ToolCallDeltaStep(vendor_part_id='cap', tool_name=None, args='"cap_1"}', use_events_wrapper=True),
            ToolCallDeltaStep(vendor_part_id='cap', tool_name='load_capability', args='', use_events_wrapper=True),
        ),
    ),
    'ui_visibility_and_tool_kind_matrix': Plan(
        tools=_DEFAULT_TOOLS,
        steps=(
            ToolCallDeltaStep(vendor_part_id='k1', tool_name='load_capability', args=(('id', 'c1'),)),
            ToolCallDeltaStep(vendor_part_id='k1', args=(('scope', 'read'),)),
            ToolCallDeltaStep(vendor_part_id='k2', tool_name='tool_search', args=(('queries', ['q']), ('extra', 1))),
            ToolCallDeltaStep(vendor_part_id='k2_bad', tool_name='tool_search', args=(('queries', [1]),)),
            ToolCallDeltaStep(vendor_part_id='k3', tool_name='ext_tool', args=(('a', 1),)),
            ToolCallDeltaStep(vendor_part_id='k3', args=(('b', 2),), provider_details=(('k', 1),)),
            ToolCallDeltaStep(vendor_part_id='k4', tool_name='approval_tool', args=(('a', 1),)),
            ToolCallDeltaStep(vendor_part_id='k5', tool_name='final_result', args=(('a', 1),)),
            ToolCallDeltaStep(vendor_part_id='k6', tool_name='custom_tool', args=(('a', 1),)),
            ToolCallDeltaStep(vendor_part_id='k7', tool_name='load_capability', args=(('wrong', 1),)),
        ),
    ),
    'error_atomicity_and_rollback': Plan(
        tools=_DEFAULT_TOOLS,
        steps=(
            TextDeltaStep(vendor_part_id='txt', content='hello'),
            ToolCallDeltaStep(vendor_part_id='txt', tool_name='alpha', args='{}'),
            ThinkingDeltaStep(vendor_part_id=None, content=None, signature=None),
            ThinkingDeltaStep(vendor_part_id='th', content='initial', provider_details=(('keep', True),)),
            ThinkingDeltaStep(vendor_part_id='th', content=' bad', callback_mode='failing'),
            ThinkingDeltaStep(vendor_part_id='th', content=' good', callback_mode='increment'),
            ThinkingDeltaStep(vendor_part_id=None, content='unkeyed '),
            ThinkingDeltaStep(vendor_part_id=None, content='more'),
            ThinkingDeltaStep(vendor_part_id=None, content=None),
            ToolCallDeltaStep(vendor_part_id=None, tool_name=None, args='{"u":1}'),
            ToolCallDeltaStep(vendor_part_id='inc', tool_name=None, args='{"a":'),
            ToolCallDeltaStep(vendor_part_id='inc', tool_name=None, args=(('bad', 1),)),
            ToolCallDeltaStep(vendor_part_id='tc', tool_name='alpha', args='{"x":'),
            ToolCallDeltaStep(vendor_part_id='tc', args=(('y', 1),)),
            ToolCallDeltaStep(vendor_part_id='tc', args='1}'),
            ToolCallDeltaStep(vendor_part_id='dc', tool_name='alpha', args=(('x', 1),)),
            ToolCallDeltaStep(vendor_part_id='dc', args='bad_str'),
        ),
    ),
    'empty_provider_details_normalization': Plan(
        tools=_DEFAULT_TOOLS,
        steps=(
            TextDeltaStep(vendor_part_id='t', content='a', provider_details=()),
            TextDeltaStep(vendor_part_id='t', content='b'),
            ThinkingDeltaStep(vendor_part_id='th', content='a', provider_details=()),
            ThinkingDeltaStep(vendor_part_id='th', content='b'),
        ),
    ),
    'direct_part_and_tool_part_overrides': Plan(
        tools=_DEFAULT_TOOLS,
        steps=(
            DirectPartStep(vendor_part_id='t1', kind='text', text_or_name='first'),
            DirectPartStep(vendor_part_id='t1', kind='text', text_or_name='replaced'),
            DirectPartStep(vendor_part_id='th1', kind='thinking', text_or_name='think1'),
            DirectPartStep(vendor_part_id='th1', kind='thinking', text_or_name='think2'),
            DirectPartStep(vendor_part_id='n1', kind='builtin-tool-call', text_or_name='web_search', args='{"q":'),
            ToolCallDeltaStep(vendor_part_id='n1', args='"hi"}'),
            DirectPartStep(
                vendor_part_id='p1', kind='tool-call', text_or_name='alpha', args='{"a": 1}', tool_call_id='p1'
            ),
            DirectPartStep(
                vendor_part_id='p1', kind='tool-call', text_or_name='alpha', args='{"a": 2}', tool_call_id='p2'
            ),
            ToolCallDeltaStep(vendor_part_id='cap_ow', tool_name='load_capability', args=(('id', 'c1'),)),
            DirectPartStep(
                vendor_part_id='cap_ow', kind='tool-call', text_or_name='alpha', args='{}', tool_call_id='c2'
            ),
            ToolCallPartStep(vendor_part_id='tc', tool_name='alpha', args='{"a": 1}', tool_call_id='id_1'),
            ToolCallPartStep(vendor_part_id='tc', tool_name='final_result', args='{"b": 2}', tool_call_id='id_2'),
            DirectPartStep(vendor_part_id='f1', kind='file', text_or_name='data'),
            DirectPartStep(vendor_part_id='c1', kind='compaction', text_or_name='summary'),
            DirectPartStep(vendor_part_id='r1', kind='builtin-tool-return', text_or_name='web_search'),
            DirectPartStep(vendor_part_id='r1', kind='builtin-tool-return', text_or_name='web_search'),
            DirectPartStep(vendor_part_id='t1', kind='compaction', text_or_name='diff_kind'),
            DirectPartStep(vendor_part_id=None, kind='text', text_or_name='unkeyed_direct'),
            ToolCallPartStep(vendor_part_id=None, tool_name='alpha', args='{}', tool_call_id='unkeyed_tc'),
        ),
    ),
    'stream_restorer_split_tokens_and_json_escapes': Plan(
        tools=_DEFAULT_TOOLS,
        enable_restorer=True,
        steps=(
            TextDeltaStep(vendor_part_id='t', content='hi <\u200d|im'),
            TextDeltaStep(vendor_part_id='t', content='_start|> and <\u200d'),
            TextDeltaStep(vendor_part_id='t', content='non_token'),
            ToolCallDeltaStep(vendor_part_id='c', tool_name='alpha', args='{"a":"line\\n<\\u200d|im'),
            ToolCallDeltaStep(vendor_part_id='c', args='_start|>","b":"[\\u200bINST]","c":"<\\u200bfoo"}'),
            ToolCallDeltaStep(
                vendor_part_id='d',
                tool_name='alpha',
                args=(('nested', {'a': '<\u200d|im_start|>'}), ('items', ['<\u200d|endoftext|>', 1])),
            ),
            ToolCallDeltaStep(vendor_part_id='u', tool_name='alpha', args='{"tail":"unclosed'),
            TextDeltaStep(vendor_part_id='t2', content=']\u200d~b] end <\u200d|im'),
        ),
    ),
    'out_of_order_promotion_with_restorer': Plan(
        tools=_DEFAULT_TOOLS,
        enable_restorer=True,
        steps=(
            ToolCallDeltaStep(vendor_part_id='late', tool_name=None, args='{"a":1}'),
            TextDeltaStep(vendor_part_id='mid', content='between'),
            ToolCallDeltaStep(vendor_part_id='late', tool_name='alpha'),
        ),
    ),
    'long_chunked_buffering_eq_and_repr': Plan(
        tools=_DEFAULT_TOOLS,
        steps=(
            TextDeltaStep(vendor_part_id='t', content='start-'),
            *(TextDeltaStep(vendor_part_id='t', content='x') for _ in range(300)),
            ThinkingDeltaStep(vendor_part_id='th', content='a', provider_details=(('count', 0),)),
            *(ThinkingDeltaStep(vendor_part_id='th', content='b', callback_mode='increment') for _ in range(100)),
        ),
    ),
    'tool_name_prefix_collision_restamps': Plan(
        tools=_DEFAULT_TOOLS,
        steps=(
            ToolCallDeltaStep(vendor_part_id='p', tool_name='final_result', args='{"a": 1}'),
            ToolCallDeltaStep(vendor_part_id='p', tool_name='_fn'),
        ),
    ),
    'snapshot_isolation_on_content_delta': Plan(
        tools=_DEFAULT_TOOLS,
        steps=(
            TextDeltaStep(vendor_part_id='t', content='a', provider_details=(('stable', 1),)),
            TextDeltaStep(vendor_part_id='t', content='b'),
            ThinkingDeltaStep(vendor_part_id='th', content='a', provider_details=(('stable', 1),)),
            ThinkingDeltaStep(vendor_part_id='th', content='b'),
            ToolCallDeltaStep(vendor_part_id='tc', tool_name='alpha', args='{"x":', provider_details=(('stable', 1),)),
            ToolCallDeltaStep(vendor_part_id='tc', args='1}'),
        ),
    ),
    'snapshot_isolation_on_tool_metadata_delta': Plan(
        tools=_DEFAULT_TOOLS,
        steps=(
            ToolCallDeltaStep(
                vendor_part_id=None,
                tool_name='alpha',
                args=None,
                provider_details=(('stable', 1),),
            ),
            ToolCallDeltaStep(
                vendor_part_id=None,
                args='{"id":',
                provider_name='openai',
                provider_details=None,
            ),
        ),
    ),
    'apply_event_subclass_replacement': Plan(
        tools=_DEFAULT_TOOLS,
        steps=(
            ToolCallPartStep(vendor_part_id=0, tool_name='alpha'),
            ToolCallPartStep(vendor_part_id=0, tool_name='load_capability'),
        ),
    ),
}


REACH_PREDICATES: dict[str, Callable[[Plan], bool]] = {
    'keyed_interleaving': lambda p: len({s.vendor_part_id for s in p.steps if s.vendor_part_id is not None}) >= 2,
    'unkeyed_steps': lambda p: any(s.vendor_part_id is None for s in p.steps),
    'thinking_tags': lambda p: any(isinstance(s, TextDeltaStep) and s.thinking_tags is not None for s in p.steps),
    'ignore_leading_whitespace': lambda p: any(
        isinstance(s, TextDeltaStep) and s.ignore_leading_whitespace for s in p.steps
    ),
    'citations': lambda p: any(isinstance(s, TextDeltaStep) and s.citations is not None for s in p.steps),
    'incomplete_tool_delta': lambda p: any(isinstance(s, ToolCallDeltaStep) and s.tool_name is None for s in p.steps),
    'dict_args_delta': lambda p: any(isinstance(s, ToolCallDeltaStep) and isinstance(s.args, tuple) for s in p.steps),
    'callback_provider_details': lambda p: any(
        isinstance(s, ThinkingDeltaStep) and s.callback_mode != 'none' for s in p.steps
    ),
    'empty_provider_details': lambda p: any(s.provider_details == () for s in p.steps),
    'stream_restorer': lambda p: p.enable_restorer,
    'tool_name_prefix_growth': lambda p: any(
        isinstance(s, ToolCallDeltaStep) and s.tool_name == '_fn' for s in p.steps
    ),
    'content_only_after_details': lambda p: any(
        isinstance(s, TextDeltaStep)
        and s.provider_details is None
        and s.provider_name is None
        and s.citations is None
        and bool(s.content)
        for s in p.steps
    ),
}


def test_constructed_boundaries_satisfy_laws_and_reach() -> None:
    """Every constructed boundary witness passes all laws and reaches every declared axis."""
    for plan in CONSTRUCTED_BOUNDARIES.values():
        ORACLE.verify(plan)
    assert_reach(CONSTRUCTED_BOUNDARIES.values(), REACH_PREDICATES)


def test_generator_reaches_all_boundary_axes() -> None:
    """Fail loudly if the Hypothesis `plans()` grammar stops reaching any declared axis."""
    drawn: list[Plan] = []

    @ORACLE_SETTINGS
    @given(plans())
    def _collect(plan: Plan) -> None:
        drawn.append(plan)

    _collect()
    assert_reach(drawn, REACH_PREDICATES)


def test_snapshot_isolation_probe_detects_aliasing() -> None:
    """Snapshot probe detects when an emitted snapshot shares `provider_details` with manager state."""
    manager = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    manager.handle_part(vendor_part_id='t', part=TextPart(content='a', provider_details={'stable': 1}))
    snap = manager.get_part(0)
    assert isinstance(snap, TextPart) and snap.provider_details is not None
    corrupted = _apply_snapshot_isolation_probe(
        TextDeltaStep(vendor_part_id='t', content='b'),
        [PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='b'))],
        [(0, snap, dict(snap.provider_details))],
        manager,
    )
    assert corrupted is True


def test_oracle_primitives_contracts() -> None:
    """Exercise error/edge paths of `tests/_oracles.py` helpers cleanly."""
    with pytest.raises(ValueError, match=r'Law\.id'):
        Law(id=' ', statement='s', authority='a', limits='l')

    msg = LAW_EVENT_REPLAY.format_failure(checkpoint='cp', detail='bad', counterexample=None)
    assert 'Counterexample:' not in msg

    trace: Trace[int] = Trace()
    trace.observe('first', 1)
    trace.observe('second', 2)
    assert trace.last('first') == 1
    with pytest.raises(KeyError, match='missing'):
        trace.last('missing')

    with pytest.raises(ValueError, match='at least one Law'):
        Oracle(laws=(), model=lambda x: x, driver=lambda x, t: None, check=lambda x, y, t: None)
    with pytest.raises(ValueError, match='Duplicate law id'):
        Oracle(
            laws=(LAW_EVENT_REPLAY, LAW_EVENT_REPLAY),
            model=lambda x: x,
            driver=lambda x, t: None,
            check=lambda x, y, t: None,
        )

    unregistered = Law(id='UNREG', statement='s', authority='a', limits='l')
    with pytest.raises(ValueError, match='not registered'):
        calibrate(ORACLE, Plan(), expected_law=unregistered, corrupt=lambda t: t)
    with pytest.raises(AssertionError, match='accepted the corrupted trace'):
        calibrate(
            ORACLE,
            CONSTRUCTED_BOUNDARIES['keyed_interleaved_text_and_tool'],
            expected_law=LAW_EVENT_REPLAY,
            corrupt=lambda t: t,
        )
    with pytest.raises(AssertionError, match='but checker raised'):
        calibrate(
            ORACLE,
            CONSTRUCTED_BOUNDARIES['keyed_interleaved_text_and_tool'],
            expected_law=LAW_ROUTING_AND_ATOMICITY,
            corrupt=_corrupt_replay_parts,
        )

    tracker = ReachTracker(required=frozenset({'missing_state'}))
    with pytest.raises(AssertionError, match='Unreached boundary states'):
        tracker.assert_reached()


# ---------------------------------------------------------------------------
# Checker calibration (ORC-006)
# ---------------------------------------------------------------------------


def _replace_first(
    trace: Trace[DriverObservation],
    predicate: Callable[[DriverObservation], bool],
    transform: Callable[[DriverObservation], DriverObservation],
) -> Trace[DriverObservation]:
    idx = [i for i, entry in enumerate(trace.observations) if predicate(entry.value)][0]
    return trace.with_replaced(idx, transform(trace.observations[idx].value))


def _corrupt_replay_parts(trace: Trace[DriverObservation]) -> Trace[DriverObservation]:
    return _replace_first(
        trace,
        lambda obs: obs.kind == 'step' and obs.step_index > 0 and bool(obs.replay_parts),
        lambda obs: replace(obs, replay_parts=()),
    )


def _corrupt_error_type(trace: Trace[DriverObservation]) -> Trace[DriverObservation]:
    return _replace_first(
        trace,
        lambda obs: obs.kind == 'step' and obs.error_type is not None,
        lambda obs: replace(obs, error_type=None),
    )


def _corrupt_tool_promotion(trace: Trace[DriverObservation]) -> Trace[DriverObservation]:
    return _replace_first(
        trace,
        lambda obs: obs.kind == 'step' and any(isinstance(p, ToolSearchCallPart) for p in obs.parts_after),
        lambda obs: replace(
            obs,
            parts_after=tuple(
                ToolCallPart(
                    tool_name=p.tool_name,
                    args={k: v for k, v in p.args.items()} if isinstance(p.args, dict) else p.args,
                    tool_call_id=p.tool_call_id,
                )
                if isinstance(p, ToolSearchCallPart)
                else p
                for p in obs.parts_after
            ),
        ),
    )


def _corrupt_restorer_output(trace: Trace[DriverObservation]) -> Trace[DriverObservation]:
    return _replace_first(
        trace,
        lambda obs: obs.kind == 'final' and bool(obs.parts_after),
        lambda obs: replace(obs, parts_after=(TextPart(content='corrupted<\u200d|im_start|>'), *obs.parts_after[1:])),
    )


@pytest.mark.parametrize(
    'boundary_key,expected_law,corrupt',
    [
        pytest.param('keyed_interleaved_text_and_tool', LAW_EVENT_REPLAY, _corrupt_replay_parts, id='PM-001'),
        pytest.param('error_atomicity_and_rollback', LAW_ROUTING_AND_ATOMICITY, _corrupt_error_type, id='PM-002'),
        pytest.param(
            'ui_visibility_and_tool_kind_matrix', LAW_TOOL_CALL_PROMOTION, _corrupt_tool_promotion, id='PM-003'
        ),
        pytest.param(
            'stream_restorer_split_tokens_and_json_escapes',
            LAW_BUFFERING_AND_RESTORATION,
            _corrupt_restorer_output,
            id='PM-004',
        ),
    ],
)
def test_calibration_laws_reject_corrupted_observations(
    boundary_key: str,
    expected_law: Law,
    corrupt: Callable[[Trace[DriverObservation]], Trace[DriverObservation]],
) -> None:
    """Each Law rejects a deliberately corrupted observation and attributes the exact law id."""
    calibrate(ORACLE, CONSTRUCTED_BOUNDARIES[boundary_key], expected_law=expected_law, corrupt=corrupt)

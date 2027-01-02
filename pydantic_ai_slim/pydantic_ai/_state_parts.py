"""Recording and rendering [`StatePart`][pydantic_ai.messages.StatePart]s, on the engine in `_state`.

A capability states the current value of each of its keys every request (`get_state()`), and code can enqueue a
`StatePart` mid-step. The agent records what changed in history as `StatePart`s; `prepare_messages` renders them for
the model:

- [`record_state`][pydantic_ai._state_parts.record_state] runs before the `before_model_request` hooks, so they see,
  and can redact or remove, every statement before it's sent. A key whose value and authority are what the history last
  states gets no statement. A changed one is stated in full, with its change against the earlier statement computed
  once and stored on the record, when that's shorter. A key a capability stopped stating, or of a capability the agent
  no longer has, is withdrawn, and every live key the model can't see any more, after a compaction, is stated again.
- [`record_enqueued_state`][pydantic_ai._state_parts.record_enqueued_state] runs after the hooks, for the `StatePart`s
  enqueued meanwhile, judged against what the request sends. Nothing a hook redacted or removed is stated again.
- [`restate_state_hooks_dropped`][pydantic_ai._state_parts.restate_state_hooks_dropped] runs after it, for the keys
  whose latest statement the hooks dropped along with the request holding it, as a sliding window does: each is stated
  again in full, as after a compaction.
- [`project_state`][pydantic_ai._state_parts.project_state] renders the statements in the window the model sees: a
  statement's stored change when the statement it was computed against is the one the model has, its full value
  otherwise.

Rendering a statement is a pure function of the stored part and the statements before it, so a history renders the same
bytes on every request, for every model that serves it.
"""

from __future__ import annotations

import difflib
import threading
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, Literal, cast

import pydantic_core
from pydantic import BaseModel, TypeAdapter

from . import _state
from ._capability_parts import demote_operator_lookalike_state, effective_authority, render_capability_part
from ._framing import resembles_frame
from ._instructions import loaded_window_parts
from ._utils import now_utc
from ._uuid import uuid7
from .exceptions import UserError
from .messages import (
    Authority,
    BinaryContent,
    CapabilitySource,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    OperatorSource,
    StatePart,
    StructuredContent,
    SystemPromptPart,
    TextContent,
    UnknownCapabilityPart,
    UserPromptPart,
    _held_text_origin,  # pyright: ignore[reportPrivateUsage]
    _is_unsourced,  # pyright: ignore[reportPrivateUsage]
    _lower_authority,  # pyright: ignore[reportPrivateUsage]
    _post_compaction_window_start,  # pyright: ignore[reportPrivateUsage]
    _RenderedStatePart,  # pyright: ignore[reportPrivateUsage]
)

ChangeFormat = Literal['diff', 'json-patch', 'custom']

StateKey = tuple[str, str]
"""What identifies one stream of statements: the kind of the part and its `key`, so two kinds can use one key."""


def state_key(part: StatePart) -> StateKey:
    return part.kind, part.key


@dataclass(frozen=True)
class StateStatement:
    """What a capability says one of its state keys is this request."""

    key: str
    content: str | StructuredContent | None
    """The full current value, or `None` when the capability returned the key with no value."""
    authority: Authority
    capability_id: str
    on_change: Literal['append', 'rewrite']
    template: StatePart | None = None
    """The part the capability returned for the key, if it returned one: its class and its source, which `authority` caps."""


_registered_base_kind = StatePart._registered_kind  # pyright: ignore[reportPrivateUsage]
assert _registered_base_kind is not None
_BASE_KIND: str = _registered_base_kind


def statement_content(value: Any) -> str | StructuredContent | None:
    """A value a capability returned for a state key, as the content of a statement: text, structured content or none."""
    if isinstance(value, StatePart):
        return None if value.withdrawn else value.content
    if value is None or isinstance(value, str | StructuredContent):
        return value
    # The JSON form of the value, copied: the statement is stored, and the capability may change its value in place.
    value = pydantic_core.to_jsonable_python(_sorted_sets(value))
    return StructuredContent(value=value, content=_state.json_text(value))


_ANY_ADAPTER: TypeAdapter[Any] = TypeAdapter(Any)


def holds_binary(value: Any) -> bool:
    """Whether `value` is or holds a `BinaryContent`, which state refuses to send as base64 text."""
    return _holds_binary(value, set())


def _holds_binary(value: Any, seen: set[int]) -> bool:
    """Whether `value` is or holds a `BinaryContent`, in a dict, list, tuple, set, model or dataclass at any depth."""
    if isinstance(value, BinaryContent):
        return True
    value_id = id(value)
    if isinstance(value, dict):
        items: Iterable[Any] = cast('dict[Any, Any]', value).values()
    elif isinstance(value, list | tuple | set | frozenset):
        items = cast('Collection[Any]', value)
    elif isinstance(value, BaseModel):
        items = value.__dict__.values()
    elif is_dataclass(value) and not isinstance(value, type):
        items = (getattr(value, f.name) for f in fields(value))
    else:
        return False
    if value_id in seen:
        return False
    seen.add(value_id)
    return any(_holds_binary(item, seen) for item in items)


def _sorted_sets(value: Any) -> Any:
    """`value` with each set in it, at any depth of dicts, lists and tuples, as a list sorted by its elements' JSON.

    A set iterates in an order that depends on `PYTHONHASHSEED`, so without this the same value would give different
    content, and a different change, in another process, such as a durable execution worker replaying the run.
    """
    if isinstance(value, set | frozenset):
        elements = [pydantic_core.to_jsonable_python(_sorted_sets(e)) for e in cast('Collection[Any]', value)]
        return sorted(elements, key=_state.json_text)
    if isinstance(value, dict):
        return {key: _sorted_sets(item) for key, item in cast('dict[Any, Any]', value).items()}
    if isinstance(value, list | tuple):
        return [_sorted_sets(item) for item in cast('Sequence[Any]', value)]
    if isinstance(value, BaseModel) or is_dataclass(value) and not isinstance(value, type):
        # Not a walk over the fields, which would skip the model's aliases, exclusions and custom serializers: Pydantic
        # serializes it in `json` mode, so a JSON-only serializer (say one that redacts a field) applies as it will
        # when the state is stored. The `python` mode form keeps the sets as sets, to find the lists to sort.
        return _sorted_like(
            _ANY_ADAPTER.dump_python(value, by_alias=True), _ANY_ADAPTER.dump_python(value, mode='json', by_alias=True)
        )
    return value


def _sorted_like(python_form: Any, json_form: Any) -> Any:
    """`json_form`, with the lists that are sets in the matching place of `python_form` sorted by their elements' JSON."""
    if isinstance(python_form, set | frozenset) and isinstance(json_form, list):
        return sorted(cast('list[Any]', json_form), key=_state.json_text)
    if isinstance(python_form, dict) and isinstance(json_form, dict):
        python_items = cast('dict[Any, Any]', python_form)
        return {
            key: _sorted_like(python_items.get(key), item) for key, item in cast('dict[Any, Any]', json_form).items()
        }
    if isinstance(python_form, list | tuple) and isinstance(json_form, list):
        python_list = cast('Sequence[Any]', python_form)
        json_list = cast('list[Any]', json_form)
        return (
            [_sorted_like(a, b) for a, b in zip(python_list, json_list)]
            if len(python_list) == len(json_list)
            else json_list
        )
    return json_form


def capability_statements(
    state: Mapping[str, Any], *, authority: Authority, capability_id: str, on_change: Literal['append', 'rewrite']
) -> list[StateStatement]:
    """What a capability's `get_state()` mapping says, at the capability's `authority` or less.

    A value may be a `StatePart`, which gives its key its own source and class: its authority is the lower of its
    source's and the capability's, so a key can be stated with less authority than the capability, never more. It may
    leave out its `key`, which is the one it's returned under, and its `source`, to take the capability's. A value
    holding text read from a workspace (an `OperatorText`) has no more authority than that workspace, as a part holding
    it doesn't: serializing the value drops where the text came from, so it's asked first.
    """
    statements: list[StateStatement] = []
    for key, value in state.items():
        template = value if isinstance(value, StatePart) else None
        if template is not None and template.key not in ('', key):
            raise UserError(f'The `StatePart` returned for {key!r} by `get_state()` has the key {template.key!r}.')
        if template is None and _holds_binary(value, set()):
            raise UserError(
                f'The state {key!r} holds a `BinaryContent`, which state would send as base64 text. Send the file '
                'to the model as user content, and state its name or URL instead.'
            )
        content = statement_content(value)
        if (
            template is None
            and content is not None
            and (origin := _held_text_origin(value)) is not None
            and _lower_authority(origin.authority, authority) != authority
        ):
            # Stated from the workspace when that lowers it, as a part holding the text is, so the note names the file's
            # author. A workspace with the capability's authority leaves the statement as it was.
            template = StatePart(key=key, content=content, source=origin, on_change=on_change)
        statements.append(
            StateStatement(
                key=key,
                content=content,
                authority=authority
                if template is None or _is_unsourced(template)
                else _lower_authority(template.source.authority, authority),
                capability_id=capability_id,
                on_change=on_change if template is None else template.on_change,
                template=template,
            )
        )
    return statements


@dataclass
class StateFold:
    """The last statement of each state key over a window of history, with how long its run of changes is."""

    values: _state.KeyedValues[StateKey] = field(default_factory=_state.KeyedValues[StateKey])
    parts: dict[StateKey, StatePart] = field(default_factory=dict[StateKey, StatePart])
    """The part that made each key's last statement."""
    runs: dict[StateKey, int] = field(default_factory=dict[StateKey, int])
    """How many statements in a row, up to each key's last, were sent as a change."""

    @classmethod
    def of(cls, messages: Sequence[ModelMessage], *, window: bool) -> StateFold:
        """The statements in `messages`: those in the post-compaction window the model sees, or all of them."""
        fold = cls()
        if window:
            parts = (part for _, part in loaded_window_parts(messages))
        else:
            parts = (part for message in messages if isinstance(message, ModelRequest) for part in message.parts)
        for part in parts:
            if isinstance(part, StatePart):
                fold.apply(part)
        return fold

    def apply(self, part: StatePart) -> _state.Statement | None:
        """Fold in a statement, returning the one it replaces."""
        key = state_key(part)
        previous = self.values.apply(key, part.text, effective_authority(part))
        self.parts[key] = part
        self.runs[key] = self.runs.get(key, 0) + 1 if part.change is not None else 0
        return previous


_NOT_JSON = object()
"""What `_jsonable` returns for content that isn't plain JSON."""


def _jsonable(content: str | StructuredContent) -> Any:
    """The value of `content` as JSON, if its text is that value's plain compact JSON: the one a JSON Patch describes."""
    if isinstance(content, StructuredContent):
        value = pydantic_core.to_jsonable_python(content.value)
        if content.content == _state.json_text(value):
            return value
    return _NOT_JSON


_PATCH_ALLOWANCE = 512
"""How much longer than the new value's text a JSON Patch may grow before it's cut short.

A full statement carries a note a change doesn't, so a change a little longer than the value can still be the shorter
of the two once rendered; `_statement` makes that call. Past this, the patch can't win, and generating it stops.
"""


_DIFF_MAX_LINES = 2_000
"""The most lines either side of a text change may have for it to be sent as a diff; a longer text is restated in full.

`difflib`'s matching is quadratic in the number of lines at worst, and it runs on the event loop. State is something the
model reads each turn, so text this long is rare, and at 2,000 lines a side the worst case stays in the tens of
milliseconds. Each change is computed once per process: `_stored_change_holds` remembers the ones it has checked.
"""


def default_change(previous: StatePart, content: str | StructuredContent) -> str | None:
    """The change from `previous`'s text to `content`'s, a JSON Patch for two JSON values and a unified diff otherwise.

    `None` when either text has more than `_DIFF_MAX_LINES` lines, a JSON Patch would be longer than the new value's
    text, or it would be empty, for the full value to be stated instead. An empty patch means the two values are equal
    while their texts differ, as for `0.0` and `-0.0` or reordered keys: the model would be told the value changed and
    have nothing to apply.

    Its output is a compatibility surface: it's stored on each statement as its `change`, and every request recomputes
    it to check the stored one still holds (`_stored_change_holds`), sending the full value when it doesn't. Changing the
    diff or patch it produces for the same two values changes the bytes new histories store, and sends the full value,
    moving the cached prefix, in place of every change already stored. `test_default_change_output_is_pinned` pins it.
    """
    old, new = _jsonable(previous.content), _jsonable(content)
    if old is not _NOT_JSON and new is not _NOT_JSON:
        text = content if isinstance(content, str) else content.content
        patch = _state.json_patch(old, new, limit=len(text) + _PATCH_ALLOWANCE)
        return None if patch == '[]' else patch
    before, after = previous.text, content if isinstance(content, str) else content.content
    assert before is not None
    before_lines, after_lines = before.split('\n'), after.split('\n')
    if max(len(before_lines), len(after_lines)) > _DIFF_MAX_LINES:
        return None
    return '\n'.join(difflib.unified_diff(before_lines, after_lines, 'before', 'after', lineterm='', n=2))


def change_format(previous: StatePart, part: StatePart) -> ChangeFormat:
    """The format of `part`'s change from `previous`: a unified diff starts with `--- before`, a JSON Patch with `[`.

    A `render_change` override's change is `'custom'`, unless it's the default change, as `super().render_change()`
    returns: then it's labelled as the diff or JSON Patch it is.
    """
    assert part.change is not None
    overridden = type(part).render_change is not StatePart.render_change
    if overridden and part.change != default_change(previous, part.content):
        return 'custom'
    return 'diff' if part.change.startswith('--- before') else 'json-patch'


def _change(previous: StatePart, current: StatePart) -> str | None:
    if type(current).render_change is StatePart.render_change:
        return current.render_change(previous)
    if type(previous) is not type(current):
        return None
    change = replace(current, change=None, base_hash=None).render_change(previous)
    if change and effective_authority(current) == 'operator' and resembles_frame(change):
        # In the application's voice it could pass for a message from the application: the full value is sent instead.
        return None
    return change or None


_ChangeKey = tuple[tuple[bool, str], tuple[bool, str], str]
"""The inputs of a default change and the stored change: each value's text digest and whether it's diffed as JSON."""

_CHECKED_CHANGES: dict[_ChangeKey, bool] = {}
"""Whether the stored change of each default change checked in this process is the one its two values give."""

_CHECKED_CHANGES_LOCK = threading.Lock()
"""Guards the eviction, so concurrent requests on a free-threaded build can't break it."""

_CHECKED_CHANGES_MAX = 8_192
"""How many checked changes are remembered, least recently used first out: a few digests each, about a megabyte."""


def _change_key(previous: StatePart, current: StatePart, change: str) -> _ChangeKey | None:
    """What `current`'s change from `previous` depends on, or `None` for a `render_change` override, which isn't kept.

    `default_change` reads only the two contents: their texts, and for structured content whether its text is its
    value's JSON, which then follows from the text. An override may read more, so its change is checked every time.
    """
    if type(current).render_change is not StatePart.render_change:
        return None

    def of(content: str | StructuredContent) -> tuple[bool, str]:
        text = content if isinstance(content, str) else content.content
        return _jsonable(content) is not _NOT_JSON, _state.text_hash(text)

    return of(previous.content), of(current.content), _state.text_hash(change)


def _remember_change(key: _ChangeKey, holds: bool) -> None:
    with _CHECKED_CHANGES_LOCK:
        _CHECKED_CHANGES.pop(key, None)
        if len(_CHECKED_CHANGES) >= _CHECKED_CHANGES_MAX:
            _CHECKED_CHANGES.pop(next(iter(_CHECKED_CHANGES)), None)
        _CHECKED_CHANGES[key] = holds


def _stored_change_holds(previous: StatePart, current: StatePart) -> bool:
    """Whether `current`'s stored change is the one from `previous` to its content, as a hook may have edited either.

    Every request projects every statement in the window, so a default change, which only depends on the two values, is
    computed once and remembered rather than diffed again on each request.
    """
    assert current.change is not None
    key = _change_key(previous, current, current.change)
    if key is not None and (holds := _CHECKED_CHANGES.get(key)) is not None:
        _remember_change(key, holds)
        return holds
    holds = _change(previous, current) == current.change
    if key is not None:
        _remember_change(key, holds)
    return holds


def _rendered_length(part: StatePart) -> int:
    """How many characters of text `part` reaches the model as, its note included."""
    length = 0
    # Worded for a model without inline system messages, the longer form, so the length doesn't depend on the model.
    for rendered in render_capability_part(part, inline_system=False).parts:
        if isinstance(rendered, SystemPromptPart):
            length += len(rendered.content)
        else:
            assert isinstance(rendered, UserPromptPart) and not isinstance(rendered.content, str)
            length += sum(len(item.content) for item in rendered.content if isinstance(item, TextContent))
    return length


def _statement(previous: _state.Statement | None, fold: StateFold, wanted: StatePart) -> StatePart:
    """`wanted`, with the change from the statement it replaces and the digest of that statement, when a change is shorter."""
    if (
        wanted.withdrawn
        or wanted.on_change == 'rewrite'
        or previous is None
        or previous.text is None
        or previous.authority != effective_authority(wanted)
        or fold.runs[state_key(wanted)] >= _state.RESTATE_AFTER
    ):
        return replace(wanted, base_hash=None, change=None)
    prior = fold.parts[state_key(wanted)]
    change = _change(prior, wanted)
    if change is None:
        return replace(wanted, base_hash=None, change=None)
    candidate = replace(wanted, base_hash=previous.hash, change=change)
    shown = _RenderedStatePart.of(candidate, form=change_format(prior, candidate))
    if _rendered_length(shown) < _rendered_length(wanted):
        if (key := _change_key(prior, candidate, change)) is not None:
            _remember_change(key, True)
        return candidate
    return replace(wanted, base_hash=None, change=None)


def _state_source(authority: Authority, capability_id: str) -> CapabilitySource | OperatorSource:
    return OperatorSource() if authority == 'operator' else CapabilitySource(capability_id, authority=authority)


def record_state(
    messages: Sequence[ModelMessage],
    persisted: Sequence[ModelMessage],
    targets: Sequence[ModelRequest],
    statements: Sequence[StateStatement],
    producers: Collection[str],
    *,
    owners: Collection[str] | None = None,
    shared: Collection[str] = (),
) -> list[StatePart]:
    """Record on `targets` what the model needs to be told about its state keys, for the request being sent.

    `statements` are the keys the capabilities state this request and `producers` every capability that states state,
    or that defers loading and isn't loaded, by id, and `owners` the ids of every capability the agent has, loaded or
    not, or `None` to take every capability a statement names as still there. `shared` are the ids Pydantic AI assigned
    that several of the agent's capabilities have (`_may_supersede`). Besides those, a `StatePart` enqueued
    during the step and already in `targets` is a statement too, unless its capability states the key itself: the
    capability's value is current.

    Per key, a statement whose text and authority are what the model last received, in `messages`' post-compaction
    window, records nothing. Otherwise a statement is recorded with the change from the earlier one when that's
    shorter, unless it follows `_state.RESTATE_AFTER` changes in a row. A key a producer stated before and no longer
    does is withdrawn, and so is one a capability the agent no longer has stated or enqueued: nothing is left to
    withdraw it, and its tools and instructions are gone with it. A key whose latest statement in `persisted` isn't the
    one the window ends with, because a compaction left it out, is stated again: its value, or its withdrawal.

    A statement that may not replace or withdraw the key's latest statement (`_may_supersede`) records nothing.

    Returns the statements recorded, which are every `StatePart` `targets` hold now.
    """
    enqueued = _take_enqueued(targets)
    visible = StateFold.of(messages, window=True)
    history = StateFold.of(persisted, window=False)
    wanted = _wanted(statements, enqueued, history, stored=_statements_by_record(persisted), shared=shared)
    live = history.values.live()
    for key, last in history.parts.items():
        if key in wanted:
            continue
        if key in live and (last.capability_id in producers or _owner_gone(last.capability_id, owners)):
            # A capability stated it before and doesn't now, or the agent doesn't have that capability any more.
            wanted[key] = _fresh(last, content=None)
        elif _state.differs(visible.values.statements.get(key), last.text, effective_authority(last)):
            # The latest statement the model has isn't history's, because a compaction left history's out: without
            # it, the model would take an earlier value, or one history withdrew, as current.
            wanted[key] = _fresh(last, content=None if last.withdrawn else last.content)
    changes: list[StatePart] = [
        _statement(visible.values.statements.get(key), visible, part)
        for key, part in wanted.items()
        if _needs_statement(part, visible.values.statements.get(key), visible.parts.get(key), live=key in live)
    ]
    for target in targets:
        target.parts = placed(target.parts, changes)
    return changes


def placed(parts: Sequence[ModelRequestPart], statements: Sequence[ModelRequestPart]) -> list[ModelRequestPart]:
    """`parts` with `statements` added where each one's `placement` puts it.

    A `'before_prompt'` statement goes right before the first `UserPromptPart`, after the instructions and system
    prompts that open the request, and an `'append'` one at the end. Without a user prompt, as in a request that
    carries tool results, every statement goes at the end, in order.
    """
    prompt_at = next((i for i, part in enumerate(parts) if isinstance(part, UserPromptPart)), None)
    if prompt_at is None:
        return [*parts, *statements]
    before = [part for part in statements if isinstance(part, StatePart) and part.placement == 'before_prompt']
    after = [part for part in statements if not (isinstance(part, StatePart) and part.placement == 'before_prompt')]
    return [*parts[:prompt_at], *before, *parts[prompt_at:], *after]


def _may_supersede(part: StatePart, latest: StatePart | None, *, shared: Collection[str] = ()) -> bool:
    """Whether `part` may replace or withdraw `latest`, an earlier statement of its key, in history or this request.

    Only a statement from the capability that made `latest`, or with at least its authority, as each is sent, may. A key
    is its kind and name alone, so otherwise a capability lowered below `'operator'` that states an operator
    capability's key could replace that capability's statement, or end it with `on_change='rewrite'` or a withdrawal.
    A withdrawn key holds nothing to replace, so any statement may state it again. The capability is the one that made
    each part (`_maker`). The id Pydantic AI assigns a capability without one, `:<class_name>`, is shared by every
    instance of its class, so statements naming it are one capability's only when the run has one such instance (not
    one of `shared`), so that a single capability without an `id` whose authority dropped between runs can still
    update its own key. A run-local `<...>` key names one instance. A part no capability made, the application's own from a plain
    tool, a `Hooks` callback or `AgentRun.enqueue`, may replace any statement: a capability's always names it. That
    relies on every path a capability's part takes stamping its id (`_stamped` on enqueue, `stamp_capability_parts` on a
    held hook's appends, `capability_statements` for `get_state()`); a new path that doesn't would make its parts the
    application's.
    """
    if latest is None or latest.withdrawn or part.capability_id is None:
        return True
    maker = _maker(part)
    if maker is not None and maker not in shared and maker == _maker(latest):
        return True
    authority = effective_authority(latest)
    return _lower_authority(effective_authority(part), authority) == authority


def _maker(part: StatePart) -> str | None:
    """The capability that made `part`, or `None` when the part doesn't say so for certain.

    That's its `capability_id`, as long as a source naming a capability names the same one. `ctx.enqueue` stamps the
    enqueuing capability on a lowered part's source, and recording a `get_state()` value sets `capability_id`, so a
    lowered capability that names another one in the field it sets itself names two capabilities, and is none.
    """
    capability_id = part.capability_id
    if capability_id is None:
        return None
    source = part.source
    if isinstance(source, CapabilitySource) and source.capability_id != capability_id:
        return None
    return capability_id


def _owner_gone(capability_id: str | None, owners: Collection[str] | None) -> bool:
    """Whether the capability `capability_id` names isn't one of `owners`.

    `False` for a statement no capability made, and for one stamped with the run-local key of a capability without an
    `id` (`<snake_class_name:suffix>`), which a later run can't match to the capability it registers in its place.
    """
    return (
        owners is not None
        and capability_id is not None
        and not capability_id.startswith('<')
        and capability_id not in owners
    )


def record_enqueued_state(
    messages: Sequence[ModelMessage],
    targets: Sequence[ModelRequest],
    statements: Sequence[StateStatement],
    recorded: Collection[str],
    earlier: Collection[str] = (),
    delivered: Sequence[ModelRequest] = (),
    shared: Collection[str] = (),
) -> list[ModelRequest]:
    """Record the `StatePart`s enqueued onto `targets` during the `before_model_request` hooks.

    `recorded` are the `record_id`s of the statements `record_state` recorded before the hooks, which stay as the hooks
    left them. Any other `StatePart` in `targets` was enqueued, by a tool through the queue the hooks drain or by a
    hook, and is judged against `messages`, the request the hooks left, alone: it's dropped when its capability states
    the key itself, or when the model is sent the same statement already. Nothing the hooks redacted or removed is
    stated again, so a hook that does has the last word on what the model is sent. A part that may not replace or
    withdraw the key's latest statement (`_may_supersede`) is dropped too.

    Run before the instruction changes are recorded on `targets`: it takes the enqueued parts out of them, which would
    move the position those changes are recorded from. `earlier` are the `record_id`s of the statements on the
    requests before this step's, which stay too: a hook can make one of those requests a target, such as by keeping
    only the first request, and its statements were recorded on an earlier step. `delivered` are the requests the
    queue delivered as messages of their own during the hooks, as a hook that enqueues a message after a statement
    leaves the statement: the statements on those still in `messages`, other than `targets`, are taken out to be judged
    with the targets' own. No other request is touched. `shared` is as for `record_state`. Returns the requests this
    left empty, for the caller to remove.
    """
    moved, emptied = _take_delivered(messages, targets, delivered, keep=recorded)
    candidates = [*moved, *_take_enqueued(targets, keep={*recorded, *earlier})]
    if not candidates:
        return emptied
    history = StateFold.of(messages, window=False)
    # Only a statement that could be recorded takes its key: one dropped against history leaves the enqueued parts.
    stated = _picked([_statement_part(statement) for statement in statements], history, shared=shared).keys()
    enqueued = [part for key, part in _picked(candidates, history, shared=shared).items() if key not in stated]
    if not enqueued:
        return emptied
    visible = StateFold.of(messages, window=True)
    live = history.values.live()
    changes: list[ModelRequestPart] = [
        _statement(visible.values.statements.get(key), visible, part)
        for part in enqueued
        if _needs_statement(
            part, visible.values.statements.get(key := state_key(part)), visible.parts.get(key), live=key in live
        )
    ]
    for target in targets:
        target.parts = placed(target.parts, changes)
    return emptied


def _take_delivered(
    messages: Sequence[ModelMessage],
    targets: Sequence[ModelRequest],
    delivered: Sequence[ModelRequest],
    *,
    keep: Collection[str],
) -> tuple[list[StatePart], list[ModelRequest]]:
    """Take the statements out of the requests in `delivered` that `messages` holds, other than `targets`, in order.

    Those whose `record_id` is in `keep` were recorded already, and stay. Also returns the requests this left with no
    parts. They're requests the queue delivered this step, so changing them in place changes no earlier history.
    """
    requests = [
        message
        for message in messages
        if isinstance(message, ModelRequest)
        and any(message is request for request in delivered)
        and not any(message is target for target in targets)
    ]
    taken: list[StatePart] = []
    emptied: list[ModelRequest] = []
    for request in requests:
        parts = _take_unrecorded(request, keep=keep)
        taken.extend(parts)
        if parts and not request.parts:
            emptied.append(request)
    return taken, emptied


def _take_unrecorded(request: ModelRequest, *, keep: Collection[str]) -> list[StatePart]:
    """Take the `StatePart`s whose `record_id` isn't in `keep` out of `request`, in order."""
    taken = [part for part in request.parts if isinstance(part, StatePart) and part.record_id not in keep]
    if taken:
        request.parts = [part for part in request.parts if not any(part is taken_part for taken_part in taken)]
    return taken


class RequestState:
    """Track which outgoing statements may be repeated if a later hook trims their request."""

    def __init__(self, shown: Sequence[ModelMessage]):
        self.latest = StateFold.of(shown, window=False).parts if may_hold_state(shown) else {}
        self.shown = (
            [replace(m, parts=list(m.parts)) for m in shown if isinstance(m, ModelRequest)] if self.latest else []
        )

    def observe(self, messages: Sequence[ModelMessage]) -> None:
        # Remember edits while they are still visible. After a trim, a redacted request and an
        # untouched one are indistinguishable. Never recover a missing value from run history.
        if self.latest:
            for key in _keys_hooks_edited(self.shown, messages):
                self.latest.pop(key, None)

    def dropped(self, messages: Sequence[ModelMessage]) -> dict[StateKey, StatePart]:
        if not self.latest:
            return {}
        self.observe(messages)
        kept = _statements_by_record(messages)
        return {key: part for key, part in self.latest.items() if part.record_id not in kept}


def _statements_by_record(messages: Sequence[ModelMessage]) -> dict[str, StatePart]:
    """Every statement in `messages`, by its `record_id`."""
    return {
        part.record_id: part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, StatePart)
    }


def _keys_hooks_edited(shown: Sequence[ModelRequest], processed: Sequence[ModelMessage]) -> set[StateKey]:
    """The keys of the statements the hooks added, replaced with a copy, or took out of a request they kept.

    `shown` is the requests the hooks were given and `processed` the messages they left. A statement they dropped along with
    every other part of its request isn't an edit: that's a request they dropped.
    """
    kept_parts = {id(part) for message in processed if isinstance(message, ModelRequest) for part in message.parts}
    kept = _statements_by_record(processed)
    given = _statements_by_record(shown)
    kept_requests = {id(m) for m in processed} | {
        _request_identity(m) for m in processed if isinstance(m, ModelRequest) and m.timestamp is not None
    }
    # A statement the hooks added themselves, such as a redacted stand-in for the value.
    edited = {state_key(part) for record_id, part in kept.items() if record_id not in given}
    for message in shown:
        request_kept = id(message) in kept_requests or (
            message.timestamp is not None and _request_identity(message) in kept_requests
        )
        edited.update(_keys_edited_in(message, kept_parts, kept, request_kept=request_kept))
    return edited


def _request_identity(message: ModelRequest) -> tuple[Any, ...]:
    """What a request keeps when a hook rewrites its parts, such as with `dataclasses.replace`, to tell it was kept."""
    return (message.timestamp, message.run_id, message.conversation_id)


def _keys_edited_in(
    message: ModelRequest, kept_parts: Collection[int], kept: Collection[str], *, request_kept: bool = False
) -> set[StateKey]:
    """The keys of `message`'s statements the hooks replaced with a copy, or took out of it while keeping the request.

    `kept_parts` are the ids of the parts the hooks kept, and `kept` the `record_id`s of the statements they kept.
    """
    request_kept = request_kept or any(
        id(part) in kept_parts for part in message.parts if not isinstance(part, StatePart)
    )
    return {
        state_key(part)
        for part in message.parts
        if isinstance(part, StatePart) and id(part) not in kept_parts and (part.record_id in kept or request_kept)
    }


def restate_state_hooks_dropped(
    messages: Sequence[ModelMessage], targets: Sequence[ModelRequest], dropped: Mapping[StateKey, StatePart]
) -> None:
    """State again, in full, each key in `dropped` whose latest statement the request the hooks left doesn't end with.

    `dropped` comes from `RequestState.dropped`. Like a compaction, a hook that drops old requests would otherwise leave
    the model an earlier value, or one withdrawn since, as current. The statement is recorded on `targets`, so history
    holds what the request sends and the next request finds it in the window.
    """
    if not dropped:
        return
    visible = StateFold.of(messages, window=True)
    changes: list[ModelRequestPart] = []
    for key, last in dropped.items():
        again = _fresh(last, content=None if last.withdrawn else last.content)
        if _needs_statement(again, visible.values.statements.get(key), visible.parts.get(key), live=False):
            changes.append(again)
    if changes:
        for target in targets:
            target.parts = placed(target.parts, changes)


def withdraw_state_of(
    persisted: Sequence[ModelMessage], targets: Sequence[ModelRequest], capability_ids: Collection[str]
) -> None:
    """Withdraw on `targets` each live key whose latest statement in `persisted` one of `capability_ids` made.

    For the capabilities a hook unloaded after `record_state` recorded the request's state, while they were still
    loaded: their keys are withdrawn on the request the unload is recorded on, as their instructions are, rather than on
    the next one. A key no capability stated, or that another capability stated last, isn't touched.
    """
    if not may_hold_state(persisted):
        return
    history = StateFold.of(persisted, window=False)
    live = history.values.live()
    changes: list[ModelRequestPart] = [
        _fresh(last, content=None)
        for key, last in history.parts.items()
        if key in live and last.capability_id in capability_ids
    ]
    if changes:
        for target in targets:
            target.parts = placed(target.parts, changes)


def record_state_after_compaction(
    history: Sequence[ModelMessage],
    shown: Sequence[ModelMessage],
    sent: Sequence[ModelMessage],
    committed: list[ModelMessage],
) -> None:
    """Restate the live keys a `compact_history` hook removed, on the compacted request and the history it commits.

    `history` is the persisted history before the compaction and `shown` the same history as the request showed it, with
    the `before_model_request` hooks' edits, which is what the compaction was made from. Both still have every key's
    statements. `sent` and `committed` are the compacted messages: what the attempt sends and what replaces the history
    once it's kept. Their last requests are where the restatements go, as `record_state` records them for any key out of
    the window: on `sent`'s from `shown`, so a statement the hooks redacted or removed is restated as they left it or not
    at all, and on `committed`'s from `history`. Separate a shared tail before recording either view when their
    state differs, so the model never sees the persisted value through an alias.
    """
    if not may_hold_state(history) and not may_hold_state(shown):
        return  # No key was ever stated, so there's none to restate: skip comparing and copying the views.
    # A compacted history ends with the request being answered, and what's sent keeps it.
    sent_tail = sent[-1]
    assert isinstance(sent_tail, ModelRequest)
    committed_tail = committed[-1] if committed else None
    if committed_tail is sent_tail and _statements_by_record(shown) != _statements_by_record(history):
        committed[-1] = committed_tail = replace(sent_tail)
    if isinstance(committed_tail, ModelRequest) and committed_tail is not sent_tail:
        if any(message is committed_tail for message in sent):
            # What's sent holds it too, before a request the hooks added, so restating from `history` goes on a copy.
            committed[-1] = committed_tail = replace(committed_tail)
        # Before what's sent is recorded: its tail can be `history`'s own request, so recording on it first would make
        # what it sends, redacted, `history`'s latest statement.
        record_state(committed, history, [committed_tail], (), ())
    record_state(sent, shown, [sent_tail], (), ())


def _wanted(
    statements: Sequence[StateStatement],
    enqueued: Sequence[StatePart],
    history: StateFold,
    *,
    stored: Collection[str] = (),
    shared: Collection[str] = (),
) -> dict[StateKey, StatePart]:
    """What each key is to say this request: its capability's statement, or the part enqueued for it otherwise.

    `statements` are in composition order, several capabilities' of one key included. Of those, the later one's is
    taken when it may replace the earlier one (`_may_supersede`), compared as the parts recorded. A statement that
    can't replace the key's latest statement in `history` is left out first, so an earlier capability's own update
    isn't lost to one that would be dropped. `enqueued` were judged against history already (`_take_enqueued`).
    `stored` are the `record_id`s of the statements in history: see `_statement_part`. `shared` is as for
    `record_state`.
    """
    wanted = _picked([_statement_part(statement, stored=stored) for statement in statements], history, shared=shared)
    for key, part in _picked(enqueued, history, shared=shared).items():
        wanted.setdefault(key, part)
    return wanted


def _picked(
    parts: Sequence[StatePart], history: StateFold, *, shared: Collection[str] = ()
) -> dict[StateKey, StatePart]:
    """Per key, the last of `parts` that may replace the one picked before it and the key's latest statement in `history`.

    A part that can't replace the latest statement in history (`_may_supersede`) is left out first, so an earlier
    part's update, such as a capability's own, isn't lost to one that would be dropped.
    """
    picked: dict[StateKey, StatePart] = {}
    for part in parts:
        key = state_key(part)
        if _may_supersede(part, picked.get(key), shared=shared) and _may_supersede(
            part, history.parts.get(key), shared=shared
        ):
            picked[key] = part
    return picked


def _statement_part(statement: StateStatement, *, stored: Collection[str] = ()) -> StatePart:
    """The part recording `statement`: of the class the capability returned, if it returned one, from its source.

    The part's own source is kept when it has no more authority than the capability's ceiling, and replaced by the
    capability's when it has more, as `ctx.enqueue` caps a part. A part without a source takes the capability's,
    except a copy of a statement already in history (its `record_id` is in `stored`): one put there without a source
    was sent with no authority, and relaying it doesn't give it more.
    """
    template = statement.template
    source = _state_source(statement.authority, statement.capability_id)
    if template is not None and _is_unsourced(template) and template.record_id in stored:
        source = CapabilitySource(statement.capability_id, authority='none')
    elif template is not None and not _is_unsourced(template) and template.source.authority == statement.authority:
        source = template.source
    if template is None:
        part = StatePart(
            key=statement.key,
            content='' if statement.content is None else statement.content,
            withdrawn=statement.content is None,
            source=source,
            capability_id=statement.capability_id,
            on_change=statement.on_change,
        )
    else:
        part = replace(
            template,
            key=statement.key,
            source=source,
            capability_id=statement.capability_id,
            base_hash=None,
            change=None,
            # A new statement, even when `get_state()` returned a copy of one in history: a shared `record_id` would
            # make that earlier statement look like this one wherever statements are told apart by it.
            record_id=str(uuid7()),
        )
    return demote_operator_lookalike_state(part, statement.capability_id)


def _needs_statement(
    part: StatePart, previous: _state.Statement | None, previous_part: StatePart | None, *, live: bool
) -> bool:
    """Whether `part` has to be recorded, given the statement `previous` the model last received for its key.

    A withdrawal is when the model has something to forget, or history still has the key live, so it doesn't come back.
    A key that switches to `on_change='rewrite'` is stated again even when its value, or its withdrawal, didn't change,
    so the statements before it stop being sent.
    """
    switched_to_rewrite = (
        part.on_change == 'rewrite' and previous_part is not None and previous_part.on_change != 'rewrite'
    )
    if part.withdrawn:
        return live or switched_to_rewrite or (previous is not None and previous.text is not None)
    if not switched_to_rewrite and not _state.differs(previous, part.text, effective_authority(part)):
        return False
    return True


def _fresh(part: StatePart, *, content: str | StructuredContent | None) -> StatePart:
    """A new statement of `part`'s key, of its class, from the same source and capability, with no change.

    It has `content`, or withdraws the key for `None`.
    """
    return replace(
        part,
        content='' if content is None else content,
        withdrawn=content is None,
        base_hash=None,
        change=None,
        timestamp=now_utc(),
        record_id=str(uuid7()),
    )


def _take_enqueued(targets: Sequence[ModelRequest], *, keep: Collection[str] = ()) -> list[StatePart]:
    """Take the `StatePart`s out of `targets`, which they were enqueued onto, to be recorded again as they're judged.

    Those whose `record_id` is in `keep` were recorded already, and stay. Every part the first target holds is taken, in
    order, for the caller to pick one per key (`_picked`), and the other targets' parts of those keys with them: the
    first target is the request being sent, which may be a hook's redacted copy of the next. A key only another target
    holds is one a hook left out of the request, so its parts stay there, kept in history and not sent.
    """
    taken: list[StatePart] = []
    held: set[StateKey] = set()
    for index, target in enumerate(targets):
        kept: list[ModelRequestPart] = []
        for part in target.parts:
            if not isinstance(part, StatePart) or part.record_id in keep:
                kept.append(part)
            elif index == 0:
                held.add(state_key(part))
                taken.append(part)
            elif state_key(part) not in held:
                kept.append(part)
        target.parts = kept
    return taken


def has_state_parts(messages: Sequence[ModelMessage]) -> bool:
    """Whether any request in `messages` holds a `StatePart`."""
    return any(
        isinstance(part, StatePart)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


def may_hold_state(messages: Sequence[ModelMessage]) -> bool:
    """Whether `messages` may hold a statement: a `StatePart`, or an unknown capability part that may be one.

    An unknown part may be a statement of a kind this process hasn't imported, which `_revive_unknown_state` reads back.
    """
    return any(
        isinstance(part, StatePart | UnknownCapabilityPart)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


def project_state(messages: list[ModelMessage]) -> list[ModelMessage]:
    """`messages` with each `StatePart` in the post-compaction window as the form the model is sent it in.

    Statements before the latest compaction are left out: the compaction ended them, and every live key was stated
    again after it. A statement is sent as its stored change when the statement before it in the window is the one the
    change was computed against, and in full otherwise. A statement of an `on_change='rewrite'` key that a later one
    replaces is left out, so the model is sent only the latest, in full. A withdrawal of a key the model was never sent
    is left out.
    """
    messages = _revive_unknown_state(messages)
    if not has_state_parts(messages):
        return messages
    start = _post_compaction_window_start(messages)
    last, ended = _latest(part for _, part in loaded_window_parts(messages) if isinstance(part, StatePart))
    fold = StateFold()
    projected: list[ModelMessage] = []
    for index, message in enumerate(messages):
        if not isinstance(message, ModelRequest) or not any(isinstance(part, StatePart) for part in message.parts):
            projected.append(message)
            continue
        parts: list[ModelRequestPart] = []
        for part_index, part in enumerate(message.parts):
            if not isinstance(part, StatePart):
                parts.append(part)
            elif (index, part_index) >= start and (rendered := _projected(part, last, ended, fold)) is not None:
                parts.append(rendered)
        projected.append(replace(message, parts=parts))
    return projected


def drop_state_a_hook_ended(messages: list[ModelMessage], history: Sequence[ModelMessage]) -> list[ModelMessage]:
    """`messages` without the statements of each `on_change='rewrite'` key whose latest statement in `history` they lack.

    A `before_model_request` hook that leaves a rewrite key's latest statement out of the request, such as one that
    keeps only the first and the latest requests, would otherwise leave an earlier statement that one replaced as the
    one the model is sent: a value withdrawn since would come back. The key's earlier statements, matched by
    `record_id`, are left out with it, from copies of the requests holding them; `history` stays as it is. When the hook
    dropped the latest statement with the request holding it, `restate_state_hooks_dropped` states it again after this.
    """
    if not may_hold_state(history):
        return messages
    stored = _statement_parts(history)
    if not stored:
        return messages
    sent = {part.record_id for part in _statement_parts(messages)}
    last, _ = _latest(stored)
    ended_keys = {key for key, part in last.items() if part.on_change == 'rewrite' and part.record_id not in sent}
    ended = {part.record_id for part in stored if state_key(part) in ended_keys}
    return [
        replace(message, parts=[part for part in message.parts if not _is_statement(part, ended)])
        if isinstance(message, ModelRequest) and any(_is_statement(part, ended) for part in message.parts)
        else message
        for message in messages
    ]


def _statement_parts(messages: Sequence[ModelMessage]) -> list[StatePart]:
    """Every statement in `messages`, those of a `StatePart` kind this process hasn't imported included."""
    return [
        part
        for message in _revive_unknown_state(list(messages))
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, StatePart)
    ]


def _is_statement(part: ModelRequestPart, record_ids: Collection[str]) -> bool:
    """Whether `part` is a statement, of a kind this process imported or not, with one of `record_ids`."""
    return isinstance(part, StatePart | UnknownCapabilityPart) and part.record_id in record_ids


def drop_rewritten_state(
    messages: list[ModelMessage], *, history: Sequence[ModelMessage] | None = None
) -> list[ModelMessage]:
    """`messages` without the statements of `on_change='rewrite'` keys that `project_state` leaves out.

    For a realtime session's seeded history, which sends every other statement in full, and for a history rendered as
    data for another model to read (`render_history_as_data`): a rewrite key's earlier values are never sent, and
    neither is its withdrawal. One message for each of `messages`, so an index into them names the same message.

    `history` is the whole history when `messages` is a part of it, such as the older messages a compaction
    summarizes: which statements are replaced is decided against it, so a value a later statement outside `messages`
    replaces is left out too. Statements are matched by `record_id`.
    """
    messages = _revive_unknown_state(messages)
    if not has_state_parts(messages):
        return messages
    records: dict[int, StatementRecord] = {}
    rewritten = rewritten_record_ids(
        [
            records.setdefault(id(part), StatementRecord.of(part))
            for part in _statement_parts(messages if history is None else history)
        ]
    )
    return [
        replace(message, parts=[part for part in message.parts if not _is_statement(part, rewritten)])
        if isinstance(message, ModelRequest)
        else message
        for message in messages
    ]


_STATE_FIELDS = frozenset(f.name for f in fields(StatePart)) - frozenset(f.name for f in fields(UnknownCapabilityPart))
"""The fields a `StatePart` has on top of every capability part's, which an unknown part keeps in its `data`."""

_OPTIONAL_STATE_FIELDS = frozenset({'placement'})
"""The `_STATE_FIELDS` a statement stored before they existed lacks, which take their defaults."""


def _revived(part: ModelRequestPart) -> ModelRequestPart:
    """`part` as the statement it records, if it's one of a `StatePart` kind this process hasn't imported.

    Only a part stored with `StatePart`'s `base_kind` is one: an unknown part of another kind that happens to have the
    same fields stays framed data, so its source can't put it in the application's voice.
    """
    if (
        not isinstance(part, UnknownCapabilityPart)
        or part.data is None
        or part.data.get('base_kind') != _BASE_KIND
        or not _STATE_FIELDS - _OPTIONAL_STATE_FIELDS <= part.data.keys()
        or not isinstance(part.content, str | StructuredContent)
    ):
        return part
    return _RenderedStatePart(
        key=part.data['key'],
        content=part.content,
        base_hash=part.data['base_hash'],
        change=part.data['change'],
        on_change=part.data['on_change'],
        placement=part.data.get('placement', 'before_prompt'),
        withdrawn=part.data['withdrawn'],
        description=part.data.get('description'),
        source=part.source,
        scope=part.scope,
        capability_id=part.capability_id,
        metadata=part.metadata,
        timestamp=part.timestamp,
        record_id=part.record_id,
        rendering=part.rendering,
        kind=part.kind,
    )


def _revive_unknown_state(messages: list[ModelMessage]) -> list[ModelMessage]:
    """`messages` with each statement of a `StatePart` kind this process hasn't imported as the statement it records.

    History written by a process that imported a `StatePart` subclass loads as `UnknownCapabilityPart`s where it isn't.
    Read back from their stored fields, they're projected and rendered as the original statements were: a replaced
    value of an `on_change='rewrite'` key is left out, and each is framed with its `key`.
    """
    if not any(
        isinstance(part, UnknownCapabilityPart)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    ):
        return messages
    return [
        replace(message, parts=[_revived(part) for part in message.parts])
        if isinstance(message, ModelRequest)
        else message
        for message in messages
    ]


@dataclass(frozen=True, eq=False)
class StatementRecord:
    """What deciding which statements `drop_rewritten_state` leaves out needs of one statement, without its content.

    Compared by identity, as the statements themselves are: two copies of one statement in a history count as two.
    """

    key: StateKey
    on_change: Literal['append', 'rewrite']
    withdrawn: bool
    record_id: str

    @classmethod
    def of(cls, part: StatePart) -> StatementRecord:
        return cls(key=state_key(part), on_change=part.on_change, withdrawn=part.withdrawn, record_id=part.record_id)


def statement_record(part: ModelRequestPart) -> StatementRecord | None:
    """The record of `part` if it's a statement, of a `StatePart` kind this process imported or not."""
    revived = _revived(part)
    return StatementRecord.of(revived) if isinstance(revived, StatePart) else None


def rewritten_record_ids(statements: Sequence[StatementRecord]) -> set[str]:
    """The `record_id`s of the statements in `statements`, in history order, that `drop_rewritten_state` leaves out.

    Those of an `on_change='rewrite'` key that a later statement replaces, and its withdrawals. A rewrite statement
    replaces everything its key was stated before it, whatever those statements' `on_change`.
    """
    last: dict[StateKey, StatementRecord] = {}
    earlier: dict[StateKey, list[StatementRecord]] = {}
    ended: set[StatementRecord] = set()
    for statement in statements:
        if statement.on_change == 'rewrite':
            ended.update(earlier.pop(statement.key, ()))
        earlier.setdefault(statement.key, []).append(statement)
        last[statement.key] = statement
    return {statement.record_id for statement in statements if _rewritten(statement, last[statement.key], ended)}


def _rewritten(statement: StatementRecord, latest: StatementRecord, ended: set[StatementRecord]) -> bool:
    """Whether `statement` is one of a rewrite key that isn't sent: one a later statement replaces, or a withdrawal."""
    if statement in ended:
        return True
    if statement.on_change != 'rewrite' and latest.on_change != 'rewrite':
        return False
    return statement is not latest or statement.withdrawn


def _latest(parts: Iterable[StatePart]) -> tuple[dict[StateKey, StatePart], set[int]]:
    """The latest statement of each key in `parts`, and the ids of those a later `on_change='rewrite'` one ended.

    A rewrite statement replaces everything its key was stated before it, whatever those statements' `on_change`.
    """
    last: dict[StateKey, StatePart] = {}
    earlier: dict[StateKey, list[int]] = {}
    ended: set[int] = set()
    for part in parts:
        key = state_key(part)
        if part.on_change == 'rewrite':
            ended.update(earlier.pop(key, ()))
        earlier.setdefault(key, []).append(id(part))
        last[key] = part
    return last, ended


def _projected(part: StatePart, last: dict[StateKey, StatePart], ended: set[int], fold: StateFold) -> StatePart | None:
    """What `part` is sent as after the statements `fold` holds, or `None` to leave it out."""
    if id(part) in ended:
        return None
    if part.on_change == 'rewrite' or last[state_key(part)].on_change == 'rewrite':
        if part is not last[state_key(part)] or part.withdrawn:
            return None
        fold.apply(part)
        return _RenderedStatePart.of(part, form='full')
    prior = fold.parts.get(state_key(part))
    previous = fold.apply(part)
    if part.withdrawn:
        return _RenderedStatePart.of(part, form='full') if previous is not None and previous.text is not None else None
    # The stored change is bound to both ends: the earlier statement it was computed against (`base_hash`) and the
    # value it leads to. A hook that replaced `content`, such as a redaction, leaves a change that no longer describes it.
    if (
        part.change is not None
        and previous is not None
        and previous.hash == part.base_hash
        and previous.authority == effective_authority(part)
    ):
        assert prior is not None  # the fold holds a statement's part with its text
        if _stored_change_holds(prior, part):
            return _RenderedStatePart.of(part, form=change_format(prior, part))
    return _RenderedStatePart.of(part, form='full')

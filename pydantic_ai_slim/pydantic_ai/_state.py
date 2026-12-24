"""The engine keyed text state is folded, recorded and rendered with.

Several parts of a conversation are a stream of statements about a key, each replacing the last: a loaded capability's
instructions, a capability's instructions lowered below `'operator'` authority, and the external state that
[#13759](https://github.com/pydantic/pydantic-ai/issues/13759) will add. They share three pieces:

- the fold, [`KeyedValues`][pydantic_ai._state.KeyedValues]: the last statement of each key over a window of history;
- the recorder, [`differs`][pydantic_ai._state.differs] and [`record_on`][pydantic_ai._state.record_on]: whether a key's
  current value needs a new statement, and appending the statements to the requests that record them;
- the change renderer, [`render_change`][pydantic_ai._state.render_change]: a replacement as a diff when that is
  shorter, and only when the earlier statement it was computed against is the one the model has. A JSON value's change
  is a JSON Patch, [`json_patch`][pydantic_ai._state.json_patch].

The prefix's append-mode blocks keep their own text-only fold (`InstructionValues` in `_instructions`): they're seeded
from their window's [`InstructionBaselinePart`][pydantic_ai.messages.InstructionBaselinePart] and carry no authority.

This module is a leaf: the message types depend on it, so it must not import them at runtime.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, Final, Generic, Literal, TypeVar, overload

import pydantic_core

if TYPE_CHECKING:
    from .messages import Authority, ModelRequest, ModelRequestPart

KeyT = TypeVar('KeyT')


def text_hash(text: str) -> str:
    """The digest a change records for the text it replaces, to check later that the base is the one the model has."""
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Statement:
    """What a key last said: its text (`None` for a withdrawal) and the authority it was stated with."""

    text: str | None
    authority: Authority

    @cached_property
    def hash(self) -> str | None:
        """The digest of `text`, computed when first asked for, or `None` for a withdrawal."""
        return text_hash(self.text) if self.text is not None else None


@dataclass
class KeyedValues(Generic[KeyT]):
    """The last statement of each key, in the order the keys were first stated, folded forward over a window."""

    statements: dict[KeyT, Statement] = field(default_factory=dict[KeyT, Statement])

    def apply(self, key: KeyT, text: str | None, authority: Authority) -> Statement | None:
        """Fold in a statement of `key`, returning the one it replaces. A key keeps its place when restated."""
        previous = self.statements.get(key)
        self.statements[key] = Statement(text, authority)
        return previous

    def forget(self, key: KeyT) -> Statement | None:
        """Drop `key`, returning its last statement: the next statement of it takes the last place."""
        return self.statements.pop(key, None)

    def text(self, key: KeyT) -> str | None:
        """The text `key` last said, `None` if it was withdrawn or never stated."""
        statement = self.statements.get(key)
        return statement.text if statement is not None else None

    def live(self) -> dict[KeyT, tuple[str, Authority]]:
        """The keys whose last statement isn't a withdrawal, with their text and authority."""
        return {
            key: (statement.text, statement.authority)
            for key, statement in self.statements.items()
            if statement.text is not None
        }


def differs(previous: Statement | None, text: str | None, authority: Authority) -> bool:
    """Whether a key now saying `text` at `authority` needs a new statement, given its `previous` one.

    A changed text does. So does a changed authority of a text that's still in effect: it's stated again, so the model
    reads it at the authority it has now. A withdrawal has no authority to change.
    """
    previous_text = previous.text if previous is not None else None
    return text != previous_text or (text is not None and previous is not None and authority != previous.authority)


def record_on(targets: Sequence[ModelRequest], changes: Sequence[ModelRequestPart]) -> None:
    """Append `changes` to the end of each of `targets`' parts."""
    if changes:
        for target in targets:
            target.parts = [*target.parts, *changes]


def render_change(*, full: str, previous: str | None, base_hash: str | None, diff: Callable[[str], str]) -> str:
    """A replacement's `full` rendering, or its shorter `diff`.

    The diff is from `previous`, and only when that's the text the change was computed against (per `base_hash`).
    """
    if previous is not None and base_hash is not None and text_hash(previous) == base_hash:
        rendered = diff(previous)
        if len(rendered) < len(full):
            return rendered
    return full


RESTATE_AFTER: Final = 8
"""How many changes in a row a state key sends before its next statement is the full value again.

A change is only as good as the model's reading of the changes before it. In the probe that settled the JSON Patch
format, every model read a handful of patches correctly, but after 14 patches that shifted array elements one weaker
model answered wrongly in most runs, where the same models read the full value every time. A full statement every
eighth change bounds how many patches a model has to apply in its head.
"""


def json_text(value: Any) -> str:
    """The compact JSON of `value`, with `<`, `>` and `&` escaped so the text can't close a frame it's in."""
    text = pydantic_core.to_json(value).decode()
    return text.replace('<', r'\u003c').replace('>', r'\u003e').replace('&', r'\u0026')


@overload
def json_patch(old: Any, new: Any) -> str: ...


@overload
def json_patch(old: Any, new: Any, *, limit: int) -> str | None: ...


def json_patch(old: Any, new: Any, *, limit: int | None = None) -> str | None:
    """A JSON Patch ([RFC 6902](https://datatracker.ietf.org/doc/html/rfc6902)) from `old` to `new`, as compact JSON text.

    Both are JSON-compatible values (`pydantic_core.to_jsonable_python` of the value). Generated deterministically, so the
    same two values always give the same bytes, with `replace`, `add` and `remove` operations only:

    - an object is walked in the new value's key order: the `remove`s of keys it no longer has, then the `replace`s of
      the keys it still has, then the `add`s of the new ones;
    - an array is compared index by index, then the tail is `add`ed, or `remove`d from the highest index down;
    - a changed container is recursed into, and any other changed value, or one whose type changed, is replaced whole.

    Pointers are escaped as [RFC 6901](https://datatracker.ietf.org/doc/html/rfc6901) says, and the text is escaped like
    [`json_text`][pydantic_ai._state.json_text].

    With a `limit`, it's `None` once the patch would be longer than `limit` characters: generation stops as soon as the
    operations so far add up to more than that, so a patch that repeats a long pointer over many changed elements costs
    no more than the full value it would be stated instead of.

    Each node of the two values is visited once, and a pointer is only built for an operation, so an unchanged subtree
    costs no more than comparing it. A value nested too deeply to walk on the remaining stack is replaced whole, at the
    root.
    """
    patch = _Patch(limit=limit)
    try:
        try:
            _diff(old, new, [], patch)
        except RecursionError:
            patch = _Patch(limit=limit)
            patch.add('replace', [], new)
    except _PatchTooLong:
        return None
    return json_text(patch.operations)


class _PatchTooLong(Exception):
    pass


@dataclass
class _Patch:
    """The operations of a JSON Patch being generated, and roughly how long their JSON is, up to an optional limit."""

    limit: int | None
    operations: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    length: int = 0

    def add(self, op: Literal['add', 'remove', 'replace'], path: Sequence[str | int], *value: Any) -> None:
        """Add an operation at the pointer `path`'s tokens make, with its `value` unless it's a `remove`."""
        operation: dict[str, Any] = {'op': op, 'path': _pointer(path)}
        if value:
            operation['value'] = value[0]
        if self.limit is not None:
            self.length += len(operation['path']) + len(json_text(operation.get('value'))) + 32
            if self.length > self.limit:
                raise _PatchTooLong
        self.operations.append(operation)


def _pointer(path: Sequence[str | int]) -> str:
    return ''.join(f'/{str(token).replace("~", "~0").replace("/", "~1")}' for token in path)


def _diff(old: Any, new: Any, path: list[str | int], patch: _Patch) -> None:
    """Add the operations that turn `old` into `new` at `path`, none when they're equal.

    Two containers of the same kind are recursed into rather than compared first, so equal subtrees add nothing and
    every node is compared once, not once per ancestor. Other values are equal only with the same type, so `1`, `1.0`
    and `True` all differ.

    `path` is the tokens of the pointer to `old`, pushed and popped as the walk goes, so it's only joined into a
    pointer for an operation.
    """
    if isinstance(old, dict) and isinstance(new, dict):
        _diff_object(old, new, path, patch)  # pyright: ignore[reportUnknownArgumentType]
    elif isinstance(old, list) and isinstance(new, list):
        _diff_array(old, new, path, patch)  # pyright: ignore[reportUnknownArgumentType]
    elif type(old) is not type(new) or old != new:  # pyright: ignore[reportUnknownArgumentType]
        patch.add('replace', path, new)


def _diff_object(old: dict[str, Any], new: dict[str, Any], path: list[str | int], patch: _Patch) -> None:
    for key in old:
        if key not in new:
            patch.add('remove', [*path, key])
    for key, value in new.items():
        if key in old:
            path.append(key)
            _diff(old[key], value, path, patch)
            path.pop()
    for key, value in new.items():
        if key not in old:
            patch.add('add', [*path, key], value)


def _diff_array(old: list[Any], new: list[Any], path: list[str | int], patch: _Patch) -> None:
    shared = min(len(old), len(new))
    for index in range(shared):
        path.append(index)
        _diff(old[index], new[index], path, patch)
        path.pop()
    for index in range(shared, len(new)):
        patch.add('add', [*path, index], new[index])
    for index in range(len(old) - 1, shared - 1, -1):
        patch.add('remove', [*path, index])

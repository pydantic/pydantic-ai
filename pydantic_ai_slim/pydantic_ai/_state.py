"""The engine keyed text state is folded, recorded and rendered with.

Several parts of a conversation are a stream of statements about a key, each replacing the last: a loaded capability's
instructions, a capability's instructions lowered below `'operator'` authority, and the external state that
[#13759](https://github.com/pydantic/pydantic-ai/issues/13759) will add. They share three pieces:

- the fold, [`KeyedValues`][pydantic_ai._state.KeyedValues]: the last statement of each key over a window of history;
- the recorder, [`differs`][pydantic_ai._state.differs] and [`record_on`][pydantic_ai._state.record_on]: whether a key's
  current value needs a new statement, and appending the statements to the requests that record them;
- the change renderer, [`render_change`][pydantic_ai._state.render_change]: a replacement as a diff when that is
  shorter, and only when the earlier statement it was computed against is the one the model has.

This module is a leaf: the message types depend on it, so it must not import them at runtime.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Generic, TypeVar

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

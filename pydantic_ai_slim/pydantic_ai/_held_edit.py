"""One hook call of a capability below `'operator'`, whose edits to the messages it can reach are held to its ceiling.

A hook gets the run's live message objects: `ctx.messages`, the run's history, and the messages of the request it
runs for, or the history `process_history` processes. What it adds to them or changes in them in place is stored with
the run and sent from then on, so each hook call is one `HeldEdit`: it records what those messages said when the hook
began, and when the hook hands on to its handler, returns or raises, it holds what the hook added since to the
capability's ceiling, as `ctx.enqueue` holds it, with `hold_added_messages`.

The snapshot covers every message of those lists, not only the ones the hook read: lowered code can reach the run's
history objects outside them too, through a node hook's `node` (`CallToolsNode.model_response`, a `ModelRequestNode`'s
request once it's in the history), the `after_model_request` response, the responses a `wrap_model_request` handler
returns, a `SkipModelRequest`'s response, or a reference it kept from an earlier hook. Comparing only what the hook read
would miss an edit made through any of those.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from ._enqueue import MessagesSnapshot, hold_added_messages, snapshot_messages
from ._history_mirroring import HistoryMirroringMessages
from .messages import ModelMessage

if TYPE_CHECKING:
    from .messages import Authority
    from .tools import RunContext

__all__ = ('HeldEdit', 'commit_edit', 'held_edit', 'open_edit')


class HeldEdit:
    """What one hook call of a capability below `'operator'` can edit, to hold what it added there to its ceiling.

    That's the hook's own messages, a model request hook's request messages or `process_history`'s argument, and the
    run's history, `ctx.messages`, or the one the hook's request messages mirror their appends to. Each is compared
    with what it said when the hook began, or when its handler last returned: what the handler added isn't the hook's.
    """

    def __init__(
        self,
        held: tuple[str, Authority],
        history: list[ModelMessage] | None,
        messages: Sequence[ModelMessage] | None = None,
    ) -> None:
        # The capability that runs the hook, and its ceiling.
        self.held = held
        self._history = history
        # Set once `wrap_run`'s handler returns: its `ctx.messages` is then the history the run started from, which the
        # run has replaced, so nothing appended there is stored or held.
        self._closed = False
        self._snapshot: MessagesSnapshot | None = None
        self._history_snapshot: MessagesSnapshot | None = None
        self._take(messages)

    @classmethod
    def of(
        cls, cap_ctx: RunContext[Any], held: tuple[str, Authority], messages: Sequence[ModelMessage] | None = None
    ) -> HeldEdit:
        """The edit of a hook run with `cap_ctx` whose own messages are `messages`, besides the run's history.

        The history is the one `messages`, a `before_model_request` hook's, mirror their appends to, or else
        `cap_ctx.messages`.
        """
        history = messages.mirrored if isinstance(messages, HistoryMirroringMessages) else None
        return cls(held, cap_ctx.messages if history is None else history, messages)

    @classmethod
    def of_messages(cls, held: tuple[str, Authority], messages: Sequence[ModelMessage]) -> HeldEdit:
        """The edit of a hook whose only messages are `messages`, such as the history `process_history` processes."""
        return cls(held, None, messages)

    def _take(self, messages: Sequence[ModelMessage] | None) -> None:
        """Record what `messages` and the history say now.

        The history's snapshot is shared when it holds the very same messages in the same order: a snapshot only
        records what its messages say, so it's then the history's too.
        """
        self._snapshot = None if messages is None else snapshot_messages(messages)
        if self._history is None:
            return
        if self._snapshot is not None and messages is not None and _holds_the_same(self._history, messages):
            self._history_snapshot = self._snapshot
        else:
            self._history_snapshot = snapshot_messages(self._history)

    def commit(self, messages: Sequence[ModelMessage] = ()) -> None:
        """Hold what the hook added to `messages`, its own, and to the history since it began or its handler returned.

        A message of the history that's in `messages` too is held as one of `messages`.
        """
        if self._snapshot is not None:
            hold_added_messages(messages, self._snapshot, *self.held)
        if self._history is None or self._history_snapshot is None or self._closed:
            return
        in_messages = {id(message) for message in messages}
        hold_added_messages(
            [message for message in self._history if id(message) not in in_messages],
            self._history_snapshot,
            *self.held,
        )

    def reopen(self, messages: Sequence[ModelMessage] | None = None) -> None:
        """Take `messages` and the history as they stand now, so what a handler added isn't taken for the hook's."""
        self._take(messages)

    def close(self) -> None:
        """Stop holding what the hook adds to the history: the run no longer stores or sends it."""
        self._closed = True

    @contextmanager
    def handing_on(self) -> Generator[None]:
        """Around a run or node wrap hook's handler: hold what the hook added before calling it, not what it added."""
        self.commit()
        try:
            yield
        finally:
            self.reopen()

    @contextmanager
    def handing_on_the_run(self) -> Generator[None]:
        """Around `wrap_run`'s handler: hold what the hook added before calling it, and nothing after it returns.

        By then the hook's `ctx.messages` is the history the run started from, which the run has replaced, as at
        `after_run`: a message added to it isn't stored or sent.
        """
        self.commit()
        try:
            yield
        finally:
            self.close()


@contextmanager
def held_edit(cap_ctx: RunContext[Any], held: tuple[str, Authority] | None) -> Generator[HeldEdit | None]:
    """Around a run or node hook of a capability `held` below `'operator'`: hold what it adds to the run's history.

    Held when the hook returns, and when it raises an `Exception`, as the run can recover from it, and one driven by
    `iter` keeps the history the hook appended to. Yields the edit, for a wrap hook's handler, or `None` at
    `'operator'`, where nothing is held.
    """
    if held is None:
        yield None
        return
    edit = HeldEdit.of(cap_ctx, held)
    try:
        yield edit
    except Exception:
        edit.commit()
        raise
    edit.commit()


def commit_edit(edit: HeldEdit | None) -> None:
    """Hold what an error hook added to the run's history, when it's held: `edit` is `None` at `'operator'`."""
    if edit is not None:
        edit.commit()


def open_edit(cap_ctx: RunContext[Any], held: tuple[str, Authority] | None) -> HeldEdit | None:
    """The edit of an error hook run with `cap_ctx`, for a capability `held` below `'operator'`, or `None`."""
    return None if held is None else HeldEdit.of(cap_ctx, held)


def _holds_the_same(history: Sequence[ModelMessage], messages: Sequence[ModelMessage]) -> bool:
    """Whether `history` holds the very messages `messages` does, in the same order."""
    return len(history) == len(messages) and all(a is b for a, b in zip(history, messages))

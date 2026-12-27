"""Every message a run appends to its history, kept whatever a capability drops from that history later."""

from __future__ import annotations as _annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from .messages import ModelMessage

if TYPE_CHECKING:
    from ._run_context import RunContext


@dataclasses.dataclass
class AppendedMessages:
    """The history a run was given, followed by every message the run appended to it, in order.

    A capability can rewrite the run's message history, say to drop old messages before a request, so
    the history can lose messages this run was given or added. This keeps them, so the run's
    conversation can still hold all of them: see `AgentRunResult.conversation`.
    """

    messages: list[ModelMessage] | None = None
    """The history as it stood when the record started, then every message appended since. `None` until then."""

    new_message_index: int = 0
    """Where the messages the run added start in `messages`."""

    full: bool = False
    """Whether `messages` is the full history kept once the run ended, rather than the record kept while it runs."""

    def start(self, history: list[ModelMessage]) -> list[ModelMessage]:
        """Record `history` as the history the run was given, unless the record already started.

        Call it before running anything that can rewrite the history ahead of the run's first append, such as the
        hooks of resumed tool calls.
        """
        if self.messages is None:
            self.messages = list(history)
            self.new_message_index = len(history)
        return self.messages

    def append(self, history: list[ModelMessage], *messages: ModelMessage, given: bool = False) -> None:
        """Append `messages` to `history`, the run's message history, and record them.

        `given` counts them as part of the history the run was given, like the request a run resuming without
        a new prompt sends again.
        """
        recorded = self.start(history)
        history.extend(messages)
        recorded.extend(messages)
        if given:
            self.new_message_index = len(recorded)

    def replace(self, message: ModelMessage, replacement: ModelMessage | None) -> None:
        """Record that the run replaced `message` in its history with `replacement`, or removed it when that's `None`."""
        recorded = self.messages or []
        index = next((index for index, kept in enumerate(recorded) if kept is message), None)
        if index is None:
            # Not one the run appended or was given, like a copy a capability put in its place.
            return
        if replacement is not None:
            recorded[index] = replacement
        else:
            del recorded[index]
            if index < self.new_message_index:
                self.new_message_index -= 1


def append_to_history(ctx: RunContext[Any], *messages: ModelMessage) -> None:
    """Append `messages` to the history of the run `ctx` belongs to, recording them as messages the run added."""
    ctx._appended_messages.append(ctx.messages, *messages)  # pyright: ignore[reportPrivateUsage]

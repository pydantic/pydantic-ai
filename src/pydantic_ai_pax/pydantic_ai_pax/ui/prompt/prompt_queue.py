"""Input queued for a session's next turn: one entry per prompt or `/command`, each editable until it is read."""

import asyncio
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, TypeGuard
from uuid import uuid4

from pydantic_ai_pax.cli.shell_passthrough import shell_command
from pydantic_ai_pax.commands import expand_bare_command, is_command_input

NOT_QUEUED = 'That message is no longer queued: it was sent or removed.'

InputKind = Literal['prompt', 'command', 'shell']
"""What a line entered at the prompt is: a prompt, the only kind that can steer the running turn, a `/command`, or a `!` shell line."""


def input_kind(text: str) -> InputKind:
    """Whether `text` is a `/command`, a `!` shell line, or a prompt."""
    if is_command_input(text):
        return 'command'
    return 'shell' if shell_command(text) is not None else 'prompt'


def can_steer(text: str) -> bool:
    """Whether `text` may join a running turn: `/commands` and `!` shell lines never steer."""
    return input_kind(text) == 'prompt'


def is_plain_followup(item: object) -> TypeGuard['QueuedPrompt']:
    """Whether `item` is a non-empty plain prompt eligible for post-interrupt batching."""
    return (
        isinstance(item, QueuedPrompt)
        and bool(stripped := item.text.strip())
        and input_kind(expand_bare_command(stripped)) == 'prompt'
    )


def plain_followup_prefix(items: Sequence[object]) -> tuple['QueuedPrompt', ...]:
    """Leading consecutive plain prompts in `items`, stopping at commands, shell lines, or control signals."""
    prefix: list[QueuedPrompt] = []
    for item in items:
        if not is_plain_followup(item):
            break
        prefix.append(item)
    return tuple(prefix)


@dataclass(eq=False)
class QueuedPrompt:
    """A queued prompt compared by identity, so an edit finds it even after the queue shifts.

    Its `id` names it to a browser, stable while it waits, also when it moves between the editor and the inbox.
    The terminal's editor serves whichever session it shows, so IDs are unique everywhere rather than counted.
    """

    text: str
    recorded: str = ''
    """The raw draft `accept` saved to history for this prompt, before command expansion."""
    id: str = field(default_factory=lambda: uuid4().hex)
    queued_at: float = field(default_factory=time.time)
    order: int = field(default_factory=time.perf_counter_ns)
    """When it was entered, which places a rewritten command that no longer runs ahead among the prompts."""


def find_queued(entries: list[QueuedPrompt], input_id: str) -> QueuedPrompt:
    """The entry named `input_id`; `LookupError` once it ran or was removed."""
    found = next((entry for entry in entries if entry.id == input_id), None)
    if found is None:
        raise LookupError(NOT_QUEUED)
    return found


def queue_index(entries: Sequence[object], *, text: str, runs_ahead: Callable[[str], bool]) -> int:
    """Where `text` joins the queue: the end, or, if it runs ahead, before the prompts queued since the last command or shell line."""
    index = len(entries)
    if runs_ahead(text):
        for item in reversed(entries):
            if not _is_prompt(item):
                break
            index -= 1
    return index


def _is_prompt(item: object) -> TypeGuard[QueuedPrompt]:
    return isinstance(item, QueuedPrompt) and input_kind(item.text) == 'prompt'


def requeue_index(
    entries: Sequence[object], index: int, entry: QueuedPrompt, *, runs_ahead: Callable[[str], bool]
) -> int:
    """Where `entry`, taken from `index` and rewritten so it now runs ahead or no longer does, goes back.

    It stays between the same commands: ahead of the prompts before it, or after those that follow it but were
    entered first.
    """
    if runs_ahead(entry.text):
        return queue_index(list(entries)[:index], text=entry.text, runs_ahead=runs_ahead)
    while index < len(entries) and _is_prompt(item := entries[index]) and item.order < entry.order:
        index += 1
    return index


class PromptWakeup(Exception):
    """An automated continuation is ready; the editor draft is not a submission."""


class PromptInbox:
    """Input entered while no editor reads the session's keys, as in `pax --web`, read in order."""

    def __init__(self) -> None:
        self._entries: deque[QueuedPrompt] = deque()
        self._ready = asyncio.Event()
        self._wake_pending = False

    @property
    def entries(self) -> list[QueuedPrompt]:
        """What waits, oldest first."""
        return list(self._entries)

    def put(self, entry: QueuedPrompt, *, runs_ahead: Callable[[str], bool] = lambda _: False) -> None:
        self._entries.insert(queue_index(self._entries, text=entry.text, runs_ahead=runs_ahead), entry)
        self._ready.set()

    def rewrite(self, entry: QueuedPrompt, text: str, *, runs_ahead: Callable[[str], bool]) -> None:
        """Replace `entry`'s text, moving it as `requeue_index` says if that changes whether it runs ahead."""
        was, entry.text = entry.text, text
        if runs_ahead(was) != runs_ahead(text):
            index = self._entries.index(entry)
            del self._entries[index]
            self._entries.insert(requeue_index(self._entries, index, entry, runs_ahead=runs_ahead), entry)

    def remove(self, entry: QueuedPrompt) -> None:
        self._entries.remove(entry)

    def wake(self) -> None:
        """Wake an idle reader once for an automated turn, without queueing a prompt."""
        self._wake_pending = True
        self._ready.set()

    def take_wake(self) -> bool:
        """Consume a pending wake flag, as when an editor takes over reading for the session."""
        pending = self._wake_pending
        self._wake_pending = False
        return pending

    def take(self) -> list[QueuedPrompt]:
        """Remove and return everything waiting, as when an editor starts reading for the session."""
        taken = list(self._entries)
        self._entries.clear()
        return taken

    async def get(self) -> str:
        """The oldest entry's text, once there is one; raises `PromptWakeup` when woken with no queued input."""
        while not self._entries:
            if self._wake_pending:
                self._wake_pending = False
                self._ready.clear()
                raise PromptWakeup
            self._ready.clear()
            await self._ready.wait()
        return self._entries.popleft().text

    def plain_followups(self) -> tuple[QueuedPrompt, ...]:
        """Leading consecutive plain prompts waiting in the inbox, without removing them."""
        return plain_followup_prefix(self._entries)

    def peek_plain_followup(self) -> QueuedPrompt | None:
        """The next queued entry if it is a plain prompt, without removing it."""
        return self._entries[0] if self._entries and is_plain_followup(self._entries[0]) else None

    def pop_followup(self, entry: QueuedPrompt, *, expected_text: str | None = None) -> bool:
        """Consume `entry` if it is still the next plain follow-up and matches `expected_text`."""
        if self.peek_plain_followup() is not entry or (expected_text is not None and entry.text != expected_text):
            return False
        self._entries.popleft()
        if not self._entries and not self._wake_pending:
            self._ready.clear()
        return True

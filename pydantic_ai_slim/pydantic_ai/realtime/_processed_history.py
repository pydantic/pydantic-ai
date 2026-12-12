"""What a realtime session's history processors last made of its history.

A session keeps no history list of its own to write a processor's output back to: `SessionCore` builds its history from
its records whenever it's read, and its bookkeeping (barge-in cuts, retained audio and images, tool returns) is tied to
those records. So the processors' output is kept next to the core instead, with the core's messages it was made from.
A reader gets that output, followed by the messages the core recorded since, which the processors haven't seen yet.

The processors run again over their own last output plus what the core recorded since, as a standard run feeds its
processed history into the next request. A recorded message the core swaps for an updated copy afterwards (see the
core's module docstring) is swapped in the output too, if a processor passed it through; if one rebuilt it, the latest
run is run again with the updated copy.
"""

from __future__ import annotations as _annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from ..messages import ModelMessage, SpeechPart


@dataclass(frozen=True)
class _Processed:
    """The processors' output, and the core's messages it was made from."""

    messages: list[ModelMessage]
    covers: list[ModelMessage]
    _covered: frozenset[int] = field(init=False, repr=False)
    """The ids of `covers`, which holds the messages, so the ids stay theirs."""

    def __post_init__(self) -> None:
        object.__setattr__(self, '_covered', frozenset(id(message) for message in self.covers))

    def covers_message(self, message: ModelMessage) -> bool:
        return id(message) in self._covered

    def unseen(self, raw: Sequence[ModelMessage]) -> list[ModelMessage]:
        """The messages of `raw` the processors haven't seen, in order."""
        return [message for message in raw if id(message) not in self._covered]

    def interleaved(self, raw: Sequence[ModelMessage]) -> bool:
        """Whether `raw` has a message the processors haven't seen ahead of one they have.

        Only a tool's result goes in ahead of a message already recorded: it sits right after the response that called
        it, which may be well before the end of history by the time the result is recorded.
        """
        last_seen = max((index for index, message in enumerate(raw) if id(message) in self._covered), default=-1)
        return any(id(message) not in self._covered for message in raw[:last_seen])

    def swapped(self, old: ModelMessage, new: ModelMessage | None) -> _Processed:
        """This output with `old` swapped for `new` (or taken out, for `None`), where it holds it.

        Audio the swap evicted also goes from the processors' own copies of `old`, which share its audio's data: a
        copy they made stands for the message, but doesn't hold on to audio the session's budget let go of.
        """
        evicted = _evicted_audio(old, new)

        def swap(messages: list[ModelMessage]) -> list[ModelMessage]:
            swapped = [new if message is old else message for message in messages]
            return [message for message in swapped if message is not None]

        messages = swap(self.messages)
        if evicted:
            messages = [_without_audio(message, evicted) for message in messages]
        return _Processed(messages, swap(self.covers))


def _evicted_audio(old: ModelMessage, new: ModelMessage | None) -> set[int]:
    """The ids of the audio data the core dropped from `old` in `new`, as the retained-audio budget does."""
    if new is None:
        return set()
    return {
        id(old_part.audio.data)
        for old_part, new_part in zip(old.parts, new.parts)
        if isinstance(old_part, SpeechPart)
        and isinstance(new_part, SpeechPart)
        and old_part.audio is not None
        and new_part.audio is None
    }


def _without_audio(message: ModelMessage, evicted: set[int]) -> ModelMessage:
    """`message`, or a copy without the speech audio whose data is `evicted`."""
    if not any(
        isinstance(part, SpeechPart) and part.audio is not None and id(part.audio.data) in evicted
        for part in message.parts
    ):
        return message
    parts = list(message.parts)
    for index, part in enumerate(parts):
        if isinstance(part, SpeechPart) and part.audio is not None and id(part.audio.data) in evicted:
            parts[index] = replace(part, audio=None)
    return replace(message, parts=parts)


@dataclass(frozen=True)
class ProcessingRun:
    """One run of the history processors: what it starts from, the core's history it covers, and its input."""

    start: _Processed
    raw: list[ModelMessage]
    messages: list[ModelMessage]


class ProcessedHistory:
    """What the history processors last made of a session's history; see the module docstring."""

    def __init__(self, seed: Sequence[ModelMessage]) -> None:
        # The seed was processed before the session connected, so it's where the processors' output starts.
        self._initial: _Processed = _Processed(list(seed), list(seed))
        self._latest: _Processed = self._initial
        """What readers get, followed by what the processors haven't seen."""
        self._base: _Processed = self._initial
        """What the latest run started from, which it runs from again when a message it rebuilt is swapped."""
        self._rerun_latest = False
        self._rerun_all = False
        """Whether the next run goes over the whole session again, as one taken out still has an earlier run's copy."""
        self._run_swaps: list[tuple[ModelMessage, ModelMessage | None]] | None = None
        """The swaps made while a run is under way, which its output gets too; `None` while none is."""

    def view(self, raw: Sequence[ModelMessage]) -> list[ModelMessage]:
        """`raw`, a history the core built, as the processors last left it: their output, then what they haven't seen.

        A message recorded ahead of ones the processors saw (a tool's result, after the response that called it) goes
        right after the message it follows, where the processors passed that one through, so a result still follows
        its call. Where they rebuilt it, the message comes after their output, until they run again and put it in place
        (see `start_run`).
        """
        latest = self._latest
        last_seen = max((index for index, message in enumerate(raw) if latest.covers_message(message)), default=-1)
        positions = {id(message): index for index, message in enumerate(latest.messages)}
        following: dict[int, list[ModelMessage]] = {}
        after: list[ModelMessage] = []
        anchor: int | None = None
        for index, message in enumerate(raw):
            if latest.covers_message(message):
                anchor = positions.get(id(message))
            elif index < last_seen and anchor is not None:
                following.setdefault(anchor, []).append(message)
            else:
                after.append(message)
        if not following:
            return [*latest.messages, *after]
        return [
            *(
                placed
                for index, message in enumerate(latest.messages)
                for placed in (message, *following.get(index, ()))
            ),
            *after,
        ]

    def start_run(self, raw: list[ModelMessage]) -> ProcessingRun | None:
        """Start a run over the core's history `raw`, or return `None` if there's nothing new to process."""
        start = self._base if self._rerun_latest else self._latest
        if self._rerun_all or start.interleaved(raw):
            # A message went in ahead of what the processors saw, which only they can put in their output, or one went
            # out that an earlier run rebuilt: they run over the whole session again, from the processed seed.
            start = self._initial
        unseen = start.unseen(raw)
        if not unseen and start is self._latest:
            return None
        self._run_swaps = []
        return ProcessingRun(start, raw, [*start.messages, *unseen])

    def finish_run(self, run: ProcessingRun, messages: Sequence[ModelMessage]) -> bool:
        """Take a run's output, returning whether a swap made during the run calls for another one."""
        swaps, self._run_swaps = self._run_swaps or [], None
        self._base = run.start
        self._latest = _Processed(list(messages), run.raw)
        self._rerun_latest = self._rerun_all = False
        rerun = False
        for old, new in swaps:
            rerun = self._swap(old, new) or rerun
        return rerun

    def abandon_run(self) -> None:
        """A run failed: what the processors last made stays."""
        self._run_swaps = None

    def swapped(self, old: ModelMessage, new: ModelMessage | None) -> bool:
        """The core swapped `old` for `new` (or took it out, for `None`): return whether the processors run again."""
        if self._run_swaps is not None:
            self._run_swaps.append((old, new))
        return self._swap(old, new)

    def _swap(self, old: ModelMessage, new: ModelMessage | None) -> bool:
        in_base = self._base.covers_message(old)
        # The latest run had `old` itself if the run before passed it through, or hadn't seen it.
        latest_run_had_it = not in_base or any(message is old for message in self._base.messages)
        if in_base:
            self._base = self._base.swapped(old, new)
        latest = self._latest
        if not latest.covers_message(old):
            # Not processed yet: readers get the core's updated copy, among what the processors haven't seen.
            return False
        passed_through = any(message is old for message in latest.messages)
        self._latest = latest.swapped(old, new)
        if passed_through:
            # Swapped in the output too.
            return False
        if not latest_run_had_it:
            if new is not None:
                # An earlier run rebuilt it, so its version stands, as running every run since again isn't worth a late
                # change to one message (a cut, or retained audio evicted, which `_Processed.swapped` drops from it).
                return False
            # An earlier run rebuilt one that's gone (an evicted image, a refused input), and only running over the
            # whole session again takes its copy out, along with what it holds.
            self._rerun_all = True
            return True
        # The latest run rebuilt (or dropped) it, so only the processors can say what to make of the updated copy.
        self._rerun_latest = True
        return True

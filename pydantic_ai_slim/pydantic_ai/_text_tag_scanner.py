"""An incremental scanner that finds tags in streamed text, however the stream is chunked.

The scanner is a state machine driven by [`TagSpec`][pydantic_ai._text_tag_scanner.TagSpec]s. It is fed text
deltas and returns segments: plain text, and the start, body and end of each tag it recognized. It never needs to
see the whole text: when a delta ends in something that can still become one of the tags (say `<thin`), the scanner
holds that text back until the next delta settles it, and releases it as plain text as soon as it can no longer
become a tag. Text is never taken back once released, and the segments are the same for every chunking of the
same text.

Held text is bounded by a holdback cap (`TagSpec.holdback_cap`): a tag that isn't complete within the cap is released as
plain text, so a stray `<` can't hold back the rest of the response.
"""

from __future__ import annotations as _annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from itertools import groupby
from typing import Literal

DEFAULT_HOLDBACK_CAP = 400
"""The default number of characters the scanner holds back while waiting for a tag to complete."""

BodyKind = Literal['json', 'text']
"""How a tag's body is delivered: `'text'` streams it as it arrives, `'json'` holds it until the tag closes."""

_MatchState = Literal['match', 'partial', 'none']
_Matcher = Callable[[str], tuple[_MatchState, int]]
"""Matches a candidate that starts at a tag boundary: the match state, and the match's length if it matched."""


def _literal_matcher(literal: str) -> _Matcher:
    def match(candidate: str) -> tuple[_MatchState, int]:
        if candidate.startswith(literal):
            return 'match', len(literal)
        return ('partial' if literal.startswith(candidate) else 'none'), 0

    return match


def _named_close_matcher(name: str) -> _Matcher:
    full = re.compile(rf'</\s*{re.escape(name)}\s*>')

    def match(candidate: str) -> tuple[_MatchState, int]:
        if m := full.match(candidate):
            return 'match', m.end()
        if len(candidate) == 1:
            return 'partial', 0
        if candidate[1] != '/':
            return 'none', 0
        rest = candidate[2:].lstrip()
        if len(rest) <= len(name):
            return ('partial' if name.startswith(rest) else 'none'), 0
        return ('partial' if rest.startswith(name) and not rest[len(name) :].strip() else 'none'), 0

    return match


@dataclass(frozen=True)
class TagSpec:
    """A kind of tag the scanner looks for."""

    name: str
    """The tag's name, or its opening tag for a literal one."""
    body: BodyKind
    open_trigger: str = field(repr=False)
    """The first character of the opening tag."""
    close_trigger: str = field(repr=False)
    """The first character of the closing tag."""
    match_open: _Matcher = field(repr=False, compare=False)
    match_close: _Matcher = field(repr=False, compare=False)
    holdback_cap: int = DEFAULT_HOLDBACK_CAP
    """The most characters held back while the tag's opening tag (and, for a `'json'` body, the whole tag) completes."""
    start_only: bool = False
    """Whether the tag is only recognized at the start of the text, after any whitespace, or after a previous
    `start_only` tag has ended. Anywhere else its opening tag is plain text."""

    @classmethod
    def literal(
        cls,
        open_tag: str,
        close_tag: str,
        *,
        body: BodyKind = 'text',
        holdback_cap: int = DEFAULT_HOLDBACK_CAP,
        start_only: bool = False,
    ) -> TagSpec:
        """A tag whose opening and closing tags are exact strings, like the `thinking_tags` of a model profile.

        An empty `open_tag` starts the tag immediately from the beginning of the text and runs until the first
        `close_tag`, without re-opening afterward. `close_tag` must not be empty.
        """
        if not close_tag:
            raise ValueError('`close_tag` must not be empty')
        return cls(
            name=open_tag,
            body=body,
            open_trigger=open_tag[0] if open_tag else '',
            close_trigger=close_tag[0],
            match_open=_literal_matcher(open_tag),
            match_close=_literal_matcher(close_tag),
            holdback_cap=max(holdback_cap, len(open_tag), len(close_tag)),
            start_only=start_only,
        )

    @classmethod
    def named(
        cls,
        name: str,
        *,
        body: BodyKind = 'text',
        holdback_cap: int = DEFAULT_HOLDBACK_CAP,
        start_only: bool = False,
    ) -> TagSpec:
        """An XML-style tag, `<name ...>body</name>`, with the name literal or namespaced (`app:name`).

        Whitespace is allowed after the `<` and `</`, and the opening tag may carry attributes, which stay in the
        raw text of the opening tag.
        """
        full = re.compile(rf'<\s*{re.escape(name)}(?:\s[^<>]*)?>')

        def match_open(candidate: str) -> tuple[_MatchState, int]:
            if m := full.match(candidate):
                return 'match', m.end()
            rest = candidate[1:].lstrip()
            if len(rest) <= len(name):
                return ('partial' if name.startswith(rest) else 'none'), 0
            tail = rest[len(name) :]
            return (
                'partial' if rest.startswith(name) and tail[0].isspace() and not {'<', '>'} & set(tail) else 'none'
            ), 0

        return cls(
            name=name,
            body=body,
            open_trigger='<',
            close_trigger='<',
            match_open=match_open,
            match_close=_named_close_matcher(name),
            holdback_cap=holdback_cap,
            start_only=start_only,
        )


@dataclass(frozen=True)
class Text:
    """Text outside any tag."""

    text: str


@dataclass(frozen=True)
class TagStart:
    """The opening tag of a tag."""

    spec: TagSpec
    raw: str


@dataclass(frozen=True)
class TagBody:
    """Part of a tag's body. A `'json'` tag has one, with its whole body."""

    spec: TagSpec
    text: str


@dataclass(frozen=True)
class TagEnd:
    """The end of a tag: its closing tag, or, if `closed` is false, the end of the text before it was closed."""

    spec: TagSpec
    raw: str
    closed: bool


Segment = Text | TagStart | TagBody | TagEnd


def _coalesce(segments: list[Segment]) -> list[Segment]:
    """Merge adjacent text segments, and adjacent body segments of the same tag, joining each run once."""
    out: list[Segment] = []
    # Text merges with text, and a tag's body with the same tag's body.
    for key, group in groupby(
        segments,
        lambda segment: (
            (Text, None)
            if isinstance(segment, Text)
            else (TagBody, segment.spec)
            if isinstance(segment, TagBody)
            else None
        ),
    ):
        run = list(group)
        if key is None or len(run) == 1:
            out.extend(run)
            continue
        text = ''.join(segment.text for segment in run if isinstance(segment, Text | TagBody))
        first = run[0]
        if isinstance(first, TagBody):
            out.append(TagBody(first.spec, text))
        else:
            out.append(Text(text))
    return out


class TextTagScanner:
    """Finds the tags of the given specs in text fed to it in pieces.

    Args:
        specs: The tags to look for.
        skip_code: Whether to leave alone anything inside Markdown code fences and inline code.
    """

    def __init__(self, specs: Iterable[TagSpec], *, skip_code: bool = False) -> None:
        self._specs = tuple(specs)
        self._skip_code = skip_code
        open_triggers = ''.join({spec.open_trigger for spec in self._specs if spec.open_trigger})
        self._open_re = re.compile(f'[{re.escape(open_triggers)}]') if open_triggers else None
        self._buf = ''
        self._active: TagSpec | None = None
        self._open_raw = ''
        self._text_seen = False
        self._empty_open_spec = next((spec for spec in self._specs if not spec.open_trigger), None)
        self._empty_open_used = False
        self._reset_code_state()

    @property
    def awaiting_empty_open(self) -> bool:
        """Whether an empty-open tag will start as soon as text arrives."""
        return self._empty_open_spec is not None and not self._empty_open_used

    @property
    def streaming_spec(self) -> TagSpec | None:
        """The `'text'` tag whose body is being streamed, if one is open."""
        return self._active if self._active is not None and self._active.body == 'text' else None

    @property
    def holding(self) -> bool:
        """Whether text is held back."""
        return bool(self._buf)

    def feed(self, text: str) -> list[Segment]:
        """Feed the next piece of text, returning the segments that are settled by it."""
        self._buf += text
        return self._drain(final=False)

    def flush(self, *, end_tag: bool = True) -> list[Segment]:
        """Release everything held back, because no more text is coming (for now).

        Args:
            end_tag: Whether to also end a `'text'` tag that is still open, as when the part ends. When false,
                it stays open for the next piece of text, as when only another part starts.
        """
        out = self._drain(final=True)
        if self._active is not None and self._active.body == 'json':
            self._emit_text(out, self._open_raw)
            self._active = None
            out = _coalesce(out)
        if end_tag:
            if (spec := self.streaming_spec) is not None:
                out.append(TagEnd(spec, '', closed=False))
                self._active = None
            self._text_seen = False
            self._empty_open_used = False
            self._reset_code_state()
        return out

    # Code fences and inline code

    def _reset_code_state(self) -> None:
        self._fence = 0
        self._inline = 0
        self._ticks = 0
        self._ticks_at_line_start = False
        self._line_start = True

    def _end_tick_run(self) -> None:
        ticks, self._ticks = self._ticks, 0
        if not ticks:
            return
        if self._fence:
            if self._ticks_at_line_start and ticks >= self._fence:
                self._fence = 0
        elif self._inline:
            if ticks == self._inline:
                self._inline = 0
        elif self._ticks_at_line_start and ticks >= 3:
            self._fence = ticks
        else:
            self._inline = ticks

    def _track_code(self, text: str) -> None:
        if '`' not in text and '\n' not in text:
            self._end_tick_run()
            if text.strip(' \t'):
                self._line_start = False
            return
        for char in text:
            self._track_code_char(char)

    def _track_code_char(self, char: str) -> None:
        if char == '`':
            if not self._ticks:
                self._ticks_at_line_start = self._line_start
            self._ticks += 1
            return
        self._end_tick_run()
        if char == '\n':
            if self._line_start:
                # A blank line ends inline code.
                self._inline = 0
            self._line_start = True
        elif char not in ' \t':
            self._line_start = False

    # Scanning

    def _emit_text(self, out: list[Segment], text: str) -> None:
        if self._skip_code:
            self._track_code(text)
        if text:
            self._text_seen = self._text_seen or bool(text.strip())
            out.append(Text(text))

    def _emit_body(self, out: list[Segment], spec: TagSpec, text: str) -> None:
        if text:
            out.append(TagBody(spec, text))

    def _drain(self, *, final: bool) -> list[Segment]:
        out: list[Segment] = []
        buf, self._buf = self._buf, ''
        pos = 0
        if self._empty_open_spec is not None and not self._empty_open_used and pos < len(buf):
            self._empty_open_used = True
            self._open_tag(self._empty_open_spec, '', out)
        while pos < len(buf):
            if self._active is None:
                pos, held = self._scan_text(buf, pos, final, out)
            elif self._active.body == 'text':
                pos, held = self._scan_text_body(self._active, buf, pos, final, out)
            else:
                pos, held = self._scan_json_body(self._active, buf, pos, final, out)
            if held:
                self._buf = buf[pos:]
                break
        return _coalesce(out)

    def _scan_text(self, buf: str, pos: int, final: bool, out: list[Segment]) -> tuple[int, bool]:
        """Scan text outside any tag, up to where a tag starts (or the text is held back)."""
        if self._open_re is None:
            self._emit_text(out, buf[pos:])
            return len(buf), False
        while pos < len(buf):
            m = self._open_re.search(buf, pos)
            if m is None:
                self._emit_text(out, buf[pos:])
                return len(buf), False
            start = m.start()
            self._emit_text(out, buf[pos:start])
            pos = start
            if self._skip_code:
                self._end_tick_run()
                if self._fence or self._inline:
                    self._emit_text(out, buf[pos])
                    pos += 1
                    continue

            spec, length, could_become_tag = self._match_open(buf, start, final)
            if spec is not None:
                self._open_tag(spec, buf[start : start + length], out)
                return start + length, False
            if could_become_tag and not final:
                return start, True
            self._emit_text(out, buf[start])
            pos = start + 1
        return pos, False

    def _open_tag(self, spec: TagSpec, raw: str, out: list[Segment]) -> None:
        self._active = spec
        # A tag that isn't `start_only` uses up the start of the text.
        self._text_seen = self._text_seen or not spec.start_only
        if spec.body == 'text':
            out.append(TagStart(spec, raw))
        else:
            self._open_raw = raw

    def _match_open(self, buf: str, start: int, final: bool) -> tuple[TagSpec | None, int, bool]:
        """Match an opening tag at `start`: the spec and length of the tag, or else whether it may still become one.

        The earlier a spec is listed, the higher its priority: a later spec that matches waits until an earlier one
        that may still match has settled (unless `final`), so the tag found doesn't depend on how the text is chunked.
        """
        could_become_tag = False
        for spec in self._specs:
            if buf[start] != spec.open_trigger or (spec.start_only and self._text_seen):
                continue
            state, length = spec.match_open(buf[start : start + spec.holdback_cap])
            if state == 'match':
                if could_become_tag and not final:
                    return None, 0, True
                return spec, length, False
            could_become_tag = could_become_tag or (state == 'partial' and len(buf) - start <= spec.holdback_cap)
        return None, 0, could_become_tag

    def _scan_text_body(self, spec: TagSpec, buf: str, pos: int, final: bool, out: list[Segment]) -> tuple[int, bool]:
        """Scan the body of a `'text'` tag, streaming it up to where its closing tag starts."""
        while pos < len(buf):
            start = buf.find(spec.close_trigger, pos)
            if start < 0:
                self._emit_body(out, spec, buf[pos:])
                return len(buf), False
            self._emit_body(out, spec, buf[pos:start])
            state, length = spec.match_close(buf[start : start + spec.holdback_cap])
            if state == 'match':
                out.append(TagEnd(spec, buf[start : start + length], closed=True))
                self._active = None
                self._text_seen = self._text_seen and not spec.start_only
                return start + length, False
            if state == 'partial' and len(buf) - start <= spec.holdback_cap and not final:
                return start, True
            self._emit_body(out, spec, buf[start])
            pos = start + 1
        return pos, False

    def _scan_json_body(self, spec: TagSpec, buf: str, pos: int, final: bool, out: list[Segment]) -> tuple[int, bool]:
        """Hold the body of a `'json'` tag until its closing tag, or release the opening tag as text.

        Released text isn't taken back, but the body is scanned again as plain text, since none of it was released.
        """
        open_len = len(self._open_raw)
        search_from = pos
        while (start := buf.find(spec.close_trigger, search_from)) >= 0 and open_len + (
            start - pos
        ) <= spec.holdback_cap:
            state, length = spec.match_close(buf[start : start + spec.holdback_cap])
            if state == 'match' and open_len + (start - pos) + length <= spec.holdback_cap:
                out.append(TagStart(spec, self._open_raw))
                self._emit_body(out, spec, buf[pos:start])
                out.append(TagEnd(spec, buf[start : start + length], closed=True))
                self._active = None
                return start + length, False
            search_from = start + 1
        if final or open_len + (len(buf) - pos) > spec.holdback_cap:
            self._emit_text(out, self._open_raw)
            self._active = None
            return pos, False
        return pos, True

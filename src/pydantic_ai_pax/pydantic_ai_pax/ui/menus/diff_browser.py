"""Full-screen `/diffs` review browser with review checkpoints and line-anchored notes.

Follows `SessionBrowser`'s pure-frame, injectable-key architecture over Termflow's terminal
and split-pane layout primitives, rendering diffs with Pax's `theme.diff_renderer()`.
"""

from __future__ import annotations

import asyncio
import re
import stat
import sys
import textwrap
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from itertools import groupby
from pathlib import Path, PurePath, PureWindowsPath
from typing import Literal, TextIO

from termflow.ansi.utils import is_ansi_code, split_ansi, visible_length, wrap_ansi
from termflow.diff import DiffLine, DiffRenderer, language_from_header
from termflow.tui.keys import Key
from termflow.tui.layout import collapsed, split_frame, truncate
from termflow.tui.terminal import terminal_session, terminal_size

from pydantic_ai_pax.runtime.diff_review import (
    DiffEntry,
    DiffScope,
    DiffSnapshot,
    NoteAnchor,
    ReviewBundle,
    ReviewedFile,
    ReviewError,
    ReviewNote,
    anchor_for_entry,
    diff_context_lines,
    editor_args,
    initial_scope,
    load_review_bundle,
    save_checkpoint,
    sort_notes,
    write_checkpoint_ref,
)
from pydantic_ai_pax.ui.menus.menu_worker import menu_key, require_terminal, run_worker
from pydantic_ai_pax.ui.menus.text_editor import external_editor, launch_editor
from pydantic_ai_pax.ui.prompt.question_input import Paste, QuestionKey, TranscriptKey, question_input
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.tool_output import terminal_text

_RESET = '\x1b[0m'
_DIM = '\x1b[2m'
_BOLD = '\x1b[1m'
_REVERSE_ON = '\x1b[7m'
_REVERSE_OFF = '\x1b[27m'
_BRACKETED_PASTE_ON = '\x1b[?2004h'
_BRACKETED_PASTE_OFF = '\x1b[?2004l'
_SCOPES: tuple[DiffScope, ...] = ('all', 'uncommitted', 'since_review')
_SCOPE_LABELS: dict[DiffScope, str] = {
    'all': 'All',
    'uncommitted': 'Uncommitted',
    'since_review': 'Since review',
}
_STATUS_ROLES = {'A': theme.SUCCESS, 'M': theme.WARNING, 'D': theme.ERROR}
_MAX_NOTE_LEN = 2_000
_MAX_QUERY_LEN = 200
_MAX_CACHE_ENTRIES = 512


@dataclass(frozen=True, kw_only=True)
class CloseReview:
    """Browser closed cleanly, returning every recorded review note."""

    notes: tuple[ReviewNote, ...]


@dataclass(frozen=True, kw_only=True)
class OpenInEditor:
    """Suspend the alternate screen to open `path` in `command` at `line`."""

    command: tuple[str, ...]
    path: Path
    line: int | None = None


BrowserAction = CloseReview | OpenInEditor


@dataclass(frozen=True, kw_only=True)
class _DiffRow:
    """One logical row in the diff pane."""

    kind: Literal['file', 'entry', 'note', 'info', 'spacer']
    path: str
    file: ReviewedFile | None = None
    entry_index: int | None = None
    entry: DiffEntry | None = None
    anchor: NoteAnchor | None = None
    text: str = ''
    note_line_index: int = 0


_INVISIBLE = re.compile(
    r'[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e\u2060-\u206f\u3164'
    r'\ufe00-\ufe0f\ufeff\uffa0\U0001bca0-\U0001bca3\U000e0000-\U000e0fff]'
)
"""Unicode's default-ignorable code points: they take no terminal cell, so an edit adding one would look unchanged."""


def _safe(text: str) -> str:
    """Make untrusted repository text safe for terminal painting: tabs as `→`, invisible characters as `u{...}` escapes."""
    visible = _INVISIBLE.sub(lambda match: f'\\u{{{ord(match.group(0)):x}}}', text.replace('\t', '→   '))
    return terminal_text(visible, keep='')


def _safe_with_spans(text: str, *, trailing_cr: bool = False) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Like `_safe`, also returning `(start, end)` spans of substituted escape sequences and CR markers."""
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    last_idx = len(text) - 1
    for idx, ch in enumerate(text):
        if trailing_cr and idx == last_idx and ch == '\u240d':
            parts.append(ch)
            spans.append((pos, pos + 1))
            pos += 1
        elif ch == '\t':
            parts.append('→   ')
            pos += 4
        elif _INVISIBLE.fullmatch(ch):
            escaped = f'\\u{{{ord(ch):x}}}'
            parts.append(escaped)
            spans.append((pos, pos + len(escaped)))
            pos += len(escaped)
        elif not ch.isprintable():
            escaped = f'\\x{ord(ch):02x}'
            parts.append(escaped)
            spans.append((pos, pos + len(escaped)))
            pos += len(escaped)
        else:
            parts.append(ch)
            pos += 1
    return ''.join(parts), tuple(spans)


def _mark_segment(segment: str, start_col: int, marked: set[int]) -> str:
    parts: list[str] = []
    for is_marked, run in groupby(enumerate(segment, start_col), key=lambda pair: pair[0] in marked):
        text = ''.join(ch for _, ch in run)
        parts.append(f'{_REVERSE_ON}{text}{_REVERSE_OFF}' if is_marked else text)
    return ''.join(parts)


def _style_escaped_spans(rendered: str, spans: Sequence[tuple[int, int]], *, offset: int) -> str:
    """Highlight substituted escape spans in `rendered` with reverse video so they cannot match literal text."""
    if not spans:
        return rendered
    marked = {offset + col for start, end in spans for col in range(start, end)}
    out: list[str] = []
    col = 0
    for segment in split_ansi(rendered):
        if is_ansi_code(segment):
            out.append(segment)
        else:
            out.append(_mark_segment(segment, col, marked))
            col += len(segment)
    return ''.join(out)


def _heading(text: str, *, focused: bool) -> str:
    safe = _safe(text)
    return f'{_BOLD}{safe}{_RESET}' if focused else safe


def _colored(text: str, *, role: str, bold: bool = False) -> str:
    return f'{theme.sgr(role, bold=bold)}{_safe(text)}{_RESET}'


def _fit_hints(hints: Sequence[str], width: int) -> str:
    """Join as many leading hints with ` - ` as fit alongside the final close hint."""
    joined = ' - '.join(hints)
    if len(joined) <= width:
        return joined
    tail = hints[-1]
    prefix = list(hints[:-1])
    while prefix and len(' - '.join([*prefix, tail])) > width:
        prefix.pop()
    result = ' - '.join([*prefix, tail])
    return result if len(result) <= width else tail[:width]


def _compact_path(path: str, max_width: int) -> str:
    """Keep the trailing filename visible when a long relative path exceeds `max_width`."""
    safe = _safe(path)
    return safe if len(safe) <= max_width else '…' + safe[-(max_width - 1) :]


def _dropped_notes_notice(dropped: int) -> str:
    return f'Dropped {dropped} note{"s" if dropped != 1 else ""} for files no longer in the diff.'


def _with_dropped_notice(base: str, dropped: int) -> str:
    return f'{base} {_dropped_notes_notice(dropped)}' if dropped else base


def _matches_words(text: str, query: str) -> bool:
    words = query.lower().split()
    lowered = text.lower()
    return all(word in lowered for word in words)


def _match_in_file(
    file: ReviewedFile,
    *,
    anchor: NoteAnchor,
    context: tuple[str, ...],
    line: str,
    baseline: str,
) -> tuple[bool, set[NoteAnchor]]:
    """Check whether `anchor` still matches `context` in `file`, collecting shifted candidates."""
    matches: set[NoteAnchor] = set()
    for idx in range(len(file.lines)):
        entry_anchor = anchor_for_entry(file.path, file.lines, idx, baseline=baseline)
        if entry_anchor.side != anchor.side or entry_anchor.baseline != anchor.baseline:
            continue
        if file.lines[idx].raw == line and diff_context_lines(file.lines, idx) == context:
            matches.add(entry_anchor)
    # Several matching lines are ambiguous, even when one sits at the old line number.
    return (True, set()) if matches == {anchor} else (False, matches)


def _hides_content(file: ReviewedFile) -> bool:
    """Whether `file` is shown without all of its changed content: cut short, binary, filtered, or too large."""
    return file.truncated or file.hides_content


def checkout_file(root: Path, path: str) -> Path | None:
    """`path` under `root`, or `None` when it is rooted, drive-qualified, or passes through a symlink.

    Nothing follows a link before it is refused, so neither a UNC path nor a link to a share reaches the network.
    """
    if PurePath(path).anchor or PureWindowsPath(path).anchor:
        return None
    parts = PurePath(path).parts
    if '..' in parts or any(_redirects(root.joinpath(*parts[:i])) for i in range(1, len(parts) + 1)):
        return None
    return root / path


def _redirects(path: Path) -> bool:
    """Whether `path` is a symlink or, on Windows, any reparse point such as a junction; never follows it."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, 'st_reparse_tag', 0))


class DiffBrowser:
    """Pure diff-review browser state plus a thin injectable terminal loop."""

    def __init__(
        self,
        *,
        bundle: ReviewBundle,
        refresh: Callable[[], ReviewBundle],
        mark_reviewed: Callable[[], ReviewBundle],
        scope: DiffScope | None = None,
        output: TextIO | None = None,
        key_source: Callable[[], QuestionKey] = menu_key,
        size: Callable[[], tuple[int, int]] = terminal_size,
        editor_cmd: Callable[[], list[str] | None] = external_editor,
        run_editor: Callable[[Sequence[str]], int] = launch_editor,
    ) -> None:
        self.bundle = bundle
        self.refresh_bundle = refresh
        self.mark_reviewed_bundle = mark_reviewed
        self.scope: DiffScope = initial_scope(bundle, requested=scope)
        self.output = output or sys.stdout
        self.key_source = key_source
        self.size = size
        self.editor_cmd = editor_cmd
        self.run_editor = run_editor

        self.focus: Literal['files', 'diff'] = 'diff'
        self.mode: Literal['browse', 'note', 'search'] = 'browse'
        self.search_target: Literal['files', 'diff'] = 'diff'
        self.file_query: str = ''
        self.diff_query: str = ''
        self.input_buffer: str = ''
        self.input_cursor: int = 0
        self.editing_anchor: NoteAnchor | None = None
        self.editing_context: tuple[str, ...] = ()
        self.editing_line = ''
        self._confirming_mark = False
        self.notes: dict[NoteAnchor, ReviewNote] = {}
        self._next_outdated_id = 0
        self.notice = self._omitted_notice()

        self.selected_path: str | None = None
        self.diff_cursor = 0
        self.diff_scroll = 0
        self.file_scroll = 0
        self._last_body_height = 16
        self._last_diff_width = 72
        self._rows: list[_DiffRow] = []
        self._render_cache: OrderedDict[tuple[str, str | None, DiffScope, str, int], str] = OrderedDict()
        self._wrap_cache: OrderedDict[tuple[str, str | None, DiffScope, str, int, int], tuple[str, ...]] = OrderedDict()
        self._renderer_key: tuple[str, str | None] | None = None
        self._renderer: DiffRenderer | None = None

        self._rebuild_rows(keep_position=False)

    @property
    def snapshot(self) -> DiffSnapshot:
        """The currently active view (`all`, `uncommitted`, or `since_review`)."""
        return self.bundle.view(self.scope)

    @property
    def visible_files(self) -> list[ReviewedFile]:
        """Files in the active view matching the current file filter."""
        files = self.snapshot.files
        if not self.file_query.strip():
            return list(files)
        return [file for file in files if _matches_words(file.path, self.file_query)]

    def ordered_notes(self) -> tuple[ReviewNote, ...]:
        """All recorded notes in deterministic path/line order."""
        return sort_notes(self.notes.values())

    def _omitted_notice(self) -> str:
        omitted = self.snapshot.omitted
        if not omitted:
            return ''
        shown = len(self.snapshot.files)
        return f'Showing first {shown} files ({omitted} more omitted).'

    def _get_renderer(self) -> tuple[tuple[str, str | None], DiffRenderer]:
        key = (theme.name(), theme.light_background())
        if self._renderer is None or self._renderer_key != key:
            self._renderer_key = key
            self._renderer = theme.diff_renderer()
            self._render_cache.clear()
            self._wrap_cache.clear()
        return key, self._renderer

    def _note_wrap_width(self, diff_width: int) -> int:
        return max(12, diff_width - 20)

    def _entry_content_width(self, diff_width: int, gutter_width: int) -> int:
        dual = diff_width >= 56
        prefix_width = 1 + (gutter_width * 2 + 1 if dual else gutter_width) + 1
        return max(1, diff_width - prefix_width)

    def _rebuild_rows(self, *, keep_position: bool, diff_width: int | None = None) -> None:
        prev_row = self._current_row() if keep_position else None
        prev_path = self.selected_path if keep_position else None
        wrap_width = self._note_wrap_width(diff_width or self._last_diff_width)
        files = self.visible_files
        rows: list[_DiffRow] = []
        for index, file in enumerate(files):
            if index > 0:
                rows.append(_DiffRow(kind='spacer', path=file.path))
            file_anchor = NoteAnchor(path=file.path, side='file')
            rows.append(_DiffRow(kind='file', path=file.path, file=file, anchor=file_anchor))
            self._append_note_rows(rows, file_anchor, wrap_width)
            for outdated_anchor in self._outdated_anchors(file.path):
                self._append_note_rows(rows, outdated_anchor, wrap_width)
            if file.note is not None:
                rows.append(_DiffRow(kind='info', path=file.path, file=file, text=file.note))
            if file.note is None or file.lines:
                self._append_entry_rows(rows, file, wrap_width)
            if file.truncated:
                rows.append(_DiffRow(kind='info', path=file.path, file=file, text='[Diff truncated]'))
        self._rows = rows
        self._restore_position(prev_row=prev_row, prev_path=prev_path, files=files)

    def _append_entry_rows(self, rows: list[_DiffRow], file: ReviewedFile, wrap_width: int) -> None:
        baseline = self.snapshot.baseline or self.scope
        seen_anchors: set[NoteAnchor] = {NoteAnchor(path=file.path, side='file')}
        for entry_index, entry in enumerate(file.lines):
            anchor = anchor_for_entry(file.path, file.lines, entry_index, baseline=baseline)
            rows.append(
                _DiffRow(
                    kind='entry',
                    path=file.path,
                    file=file,
                    entry_index=entry_index,
                    entry=entry,
                    anchor=anchor,
                )
            )
            if anchor not in seen_anchors:
                self._append_note_rows(rows, anchor, wrap_width)
                seen_anchors.add(anchor)

    def _outdated_anchors(self, path: str) -> list[NoteAnchor]:
        return [note.anchor for note in self.ordered_notes() if note.anchor.path == path and note.anchor.outdated]

    def _append_note_rows(self, rows: list[_DiffRow], anchor: NoteAnchor, wrap_width: int) -> None:
        note = self.notes.get(anchor)
        if note is None:
            return
        wrapped = textwrap.wrap(_safe(note.text), width=wrap_width) or ['']
        for line_index, text in enumerate(wrapped):
            rows.append(_DiffRow(kind='note', path=anchor.path, anchor=anchor, text=text, note_line_index=line_index))

    def _restore_position(
        self, *, prev_row: _DiffRow | None, prev_path: str | None, files: Sequence[ReviewedFile]
    ) -> None:
        if not self._rows:
            self.diff_cursor = 0
            self.diff_scroll = 0
            self.selected_path = files[0].path if files else None
            return
        target = self._find_anchor_row(prev_row)
        if target is None and prev_path is not None:
            target = self._file_row_index(prev_path)
        self.diff_cursor = target if target is not None else 0
        self._sync_selected_path()
        self._ensure_diff_visible()

    def _find_anchor_row(self, prev_row: _DiffRow | None) -> int | None:
        if prev_row is None or prev_row.anchor is None:
            return None
        exact = next(
            (idx for idx, row in enumerate(self._rows) if row.anchor == prev_row.anchor and row.kind == prev_row.kind),
            None,
        )
        if exact is not None:
            return exact
        return next((idx for idx, row in enumerate(self._rows) if row.anchor == prev_row.anchor), None)

    def _current_row(self) -> _DiffRow | None:
        if 0 <= self.diff_cursor < len(self._rows):
            return self._rows[self.diff_cursor]
        return None

    def _file_row_index(self, path: str) -> int | None:
        return next((idx for idx, row in enumerate(self._rows) if row.kind == 'file' and row.path == path), None)

    def _sync_selected_path(self) -> None:
        row = self._current_row()
        assert row is not None
        self.selected_path = row.path

    def _ensure_diff_visible(self) -> None:
        budget = max(1, self._last_body_height - 1)
        if not self._rows:
            self.diff_scroll = 0
            return
        margin = min(2, budget // 4)
        if self.diff_cursor < self.diff_scroll + margin:
            self.diff_scroll = max(0, self.diff_cursor - margin)
        elif self.diff_cursor >= self.diff_scroll + budget - margin:
            self.diff_scroll = max(0, self.diff_cursor - budget + margin + 1)
        max_scroll = max(0, len(self._rows) - budget)
        self.diff_scroll = min(self.diff_scroll, max_scroll)

    def reload(self, *, mark_reviewed: bool = False) -> int:
        """Reload repository diffs (or mark reviewed and reload), reconciling notes and returning dropped count."""
        self.bundle = self.mark_reviewed_bundle() if mark_reviewed else self.refresh_bundle()
        dropped = self._reconcile_notes()
        self._render_cache.clear()
        self._wrap_cache.clear()
        self._rebuild_rows(keep_position=True)
        if dropped:
            self.notice = _dropped_notes_notice(dropped)
        return dropped

    def _reconcile_notes(self) -> int:
        if not self.notes:
            return 0
        present_paths = {path for scope in _SCOPES for path in self.bundle.view(scope).changed_paths}
        updated: dict[NoteAnchor, ReviewNote] = {}
        dropped = 0
        for anchor, note in self.notes.items():
            if anchor.path not in present_paths:
                dropped += 1
                continue
            if anchor.side == 'file' or anchor.outdated:
                updated[anchor] = note
                continue
            matched = self._match_note_anchor(anchor, note)
            if matched is not None and matched not in updated:
                updated[matched] = replace(note, anchor=matched)
            else:
                self._next_outdated_id += 1
                outdated = NoteAnchor(
                    path=anchor.path,
                    side=anchor.side,
                    line=anchor.line,
                    baseline=anchor.baseline,
                    outdated=True,
                    outdated_id=self._next_outdated_id,
                )
                updated[outdated] = replace(note, anchor=outdated)
        self.notes = updated
        return dropped

    def _match_note_anchor(self, anchor: NoteAnchor, note: ReviewNote) -> NoteAnchor | None:
        candidates: set[NoteAnchor] = set()
        for scope in _SCOPES:
            snap = self.bundle.view(scope)
            baseline = snap.baseline or scope
            if anchor.side in ('old', 'hunk') and anchor.baseline != baseline:
                continue
            file = next((item for item in snap.files if item.path == anchor.path), None)
            if file is None:
                continue
            exact, shifted = _match_in_file(
                file, anchor=anchor, context=note.context, line=note.line, baseline=baseline
            )
            if exact:
                return anchor
            candidates.update(shifted)
        return next(iter(candidates)) if len(candidates) == 1 else None

    def frame(self, *, width: int, height: int) -> list[str]:
        """Render one bounded responsive frame for `(width, height)` without terminal IO."""
        width, height = max(1, width - 1), max(4, height)
        budget = max(1, height - 4)
        self._last_body_height = budget
        list_width = min(34, max(18, width // 3))
        diff_width = width if collapsed(width) else max(1, width - list_width - 3)
        if diff_width != self._last_diff_width:
            self._last_diff_width = diff_width
            if self.notes:
                self._rebuild_rows(keep_position=True, diff_width=diff_width)
        self._ensure_diff_visible()
        header = self._header_line(width)
        left = self._files_pane(budget=budget, width=width if collapsed(width) else list_width)
        right = self._diff_pane(budget=budget, width=diff_width)
        if len(left) < budget:
            left.extend([''] * (budget - len(left)))
        if len(right) < budget:
            right.extend([''] * (budget - len(right)))
        body = split_frame(
            left,
            right,
            width=width,
            list_width=list_width,
            focus='left' if self.focus == 'files' else 'right',
        )[:budget]
        notice = self._status_bar(width)
        footer = self.footer(width=width)
        return [truncate(line, width) for line in [header, '', *body, notice, footer]][:height]

    def _header_line(self, width: int) -> str:
        tabs = [self._tab_label(scope) for scope in _SCOPES]
        detail = self._scope_detail()
        note_badge = ''
        if count := len(self.notes):
            note_badge = ' · ' + _colored(f'{count} note{"s" if count != 1 else ""}', role=theme.WARNING, bold=True)
        suffix = f'  {_colored(detail, role=theme.MUTED)}' if detail else ''
        prefix = f'{_BOLD}Pax > Diffs{_RESET}   '
        line = prefix + '  '.join(tabs) + suffix + note_badge
        return truncate(line, width)

    def _tab_label(self, scope: DiffScope) -> str:
        snap = self.bundle.view(scope)
        count = '-' if scope == 'since_review' and not snap.has_checkpoint else str(len(snap.files))
        label = f'{_SCOPE_LABELS[scope]} ({count})'
        if scope == self.scope:
            return _colored(f'[{label}]', role=theme.ACCENT, bold=True)
        return _colored(label, role=theme.MUTED)

    def _scope_detail(self) -> str:
        if self.scope == 'all' and self.snapshot.base:
            return f'vs {self.snapshot.base}'
        if self.scope == 'uncommitted':
            return 'vs HEAD'
        if self.scope == 'since_review' and self.snapshot.has_checkpoint:
            return 'since checkpoint'
        return ''

    def _files_pane(self, *, budget: int, width: int) -> list[str]:
        files = self.visible_files
        query_tag = f' /{_safe(self.file_query)}' if self.file_query else ''
        title = ('SELECT FILE' if self.focus == 'files' else 'FILES') + f' ({len(files)}){query_tag}'
        lines = [_heading(title, focused=self.focus == 'files')]
        rows_budget = max(1, budget - 1)
        if not files:
            empty = 'No files match filter.' if self.file_query else 'No changed files.'
            lines.append(_colored(empty, role=theme.MUTED))
            return lines
        selected_idx = next((idx for idx, file in enumerate(files) if file.path == self.selected_path), 0)
        if selected_idx < self.file_scroll:
            self.file_scroll = selected_idx
        elif selected_idx >= self.file_scroll + rows_budget:
            self.file_scroll = selected_idx - rows_budget + 1
        note_counts = self._notes_per_file()
        for file in files[self.file_scroll : self.file_scroll + rows_budget]:
            lines.append(self._file_list_row(file, width=width, note_count=note_counts.get(file.path, 0)))
        return lines

    def _notes_per_file(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for anchor in self.notes:
            counts[anchor.path] = counts.get(anchor.path, 0) + 1
        return counts

    def _file_list_row(self, file: ReviewedFile, *, width: int, note_count: int) -> str:
        selected = file.path == self.selected_path
        marker = '> ' if selected else '  '
        status = _colored(file.status, role=_STATUS_ROLES[file.status], bold=True)
        badges: list[str] = []
        if self.scope == 'all' and file.uncommitted:
            badges.append(_colored('●', role=theme.INFO))
        if note_count:
            badges.append(_colored(f'*{note_count}', role=theme.WARNING, bold=True))
        counts = _colored(f'+{file.added} -{file.removed}', role=theme.MUTED)
        right_parts = [*badges, counts] if width >= 24 else badges
        right = ' '.join(right_parts)
        right_len = visible_length(right)
        path_budget = max(4, width - 4 - (right_len + 1 if right_len else 0))
        path_text = _compact_path(file.path, path_budget)
        if selected and self.focus == 'files':
            path_styled = _colored(path_text, role=theme.ACCENT, bold=True)
            marker_styled = _colored(marker, role=theme.ACCENT, bold=True)
        elif selected:
            path_styled = _colored(path_text, role=theme.ACCENT)
            marker_styled = _colored(marker, role=theme.ACCENT)
        else:
            path_styled = path_text
            marker_styled = marker
        left = f'{marker_styled}{status} {path_styled}'
        if not right:
            return left
        gap = ' ' * max(1, width - visible_length(left) - right_len)
        return f'{left}{gap}{right}'

    def _diff_pane(self, *, budget: int, width: int) -> list[str]:
        current_file = next((f for f in self.visible_files if f.path == self.selected_path), None)
        heading_parts = ['DIFF']
        if current_file is not None:
            heading_parts.append(f'{current_file.path} (+{current_file.added} -{current_file.removed})')
        if self.diff_query.strip():
            matches = self._diff_match_indices()
            heading_parts.append(f'/{self.diff_query} ({len(matches)})')
        lines = [
            _heading(
                ': '.join(heading_parts[:2]) + (' · ' + heading_parts[2] if len(heading_parts) > 2 else ''),
                focused=self.focus == 'diff',
            )
        ]
        rows_budget = max(1, budget - 1)
        if not self._rows:
            lines.extend(self._empty_diff_lines())
            return lines
        gutter_width = self._gutter_width()
        theme_key, renderer = self._get_renderer()
        match_set: set[int] = set(self._diff_match_indices()) if self.diff_query.strip() else set()
        rendered = self._fit_scroll_for_wrapped_rows(
            rows_budget=rows_budget,
            width=width,
            gutter_width=gutter_width,
            match_set=match_set,
            theme_key=theme_key,
            renderer=renderer,
        )
        body_lines: list[str] = []
        row_idx = self.diff_scroll
        while row_idx < len(self._rows) and len(body_lines) < rows_budget:
            row_lines = rendered.get(row_idx)
            if row_lines is None:
                row_lines = self._render_diff_row(
                    self._rows[row_idx],
                    is_cursor=row_idx == self.diff_cursor,
                    is_match=row_idx in match_set,
                    width=width,
                    gutter_width=gutter_width,
                    theme_key=theme_key,
                    renderer=renderer,
                )
            body_lines.extend(row_lines)
            row_idx += 1
        lines.extend(body_lines[:rows_budget])
        return lines

    def _fit_scroll_for_wrapped_rows(
        self,
        *,
        rows_budget: int,
        width: int,
        gutter_width: int,
        match_set: set[int],
        theme_key: tuple[str, str | None],
        renderer: DiffRenderer,
    ) -> dict[int, list[str]]:
        """Advance `diff_scroll` when wrapped lines above `diff_cursor` would push the cursor row off-screen."""
        self.diff_scroll = min(self.diff_scroll, self.diff_cursor)
        cursor_lines = self._render_diff_row(
            self._rows[self.diff_cursor],
            is_cursor=True,
            is_match=self.diff_cursor in match_set,
            width=width,
            gutter_width=gutter_width,
            theme_key=theme_key,
            renderer=renderer,
        )
        rendered: dict[int, list[str]] = {self.diff_cursor: cursor_lines}
        used = len(cursor_lines)
        for idx in range(self.diff_cursor - 1, self.diff_scroll - 1, -1):
            row_lines = self._render_diff_row(
                self._rows[idx],
                is_cursor=False,
                is_match=idx in match_set,
                width=width,
                gutter_width=gutter_width,
                theme_key=theme_key,
                renderer=renderer,
            )
            if used + len(row_lines) > rows_budget:
                self.diff_scroll = idx + 1
                break
            rendered[idx] = row_lines
            used += len(row_lines)
        return rendered

    def _empty_diff_lines(self) -> list[str]:
        if self.file_query:
            return [_colored(f'No files match "{self.file_query}". Press Esc to clear the filter.', role=theme.MUTED)]
        if self.snapshot.note:
            return [_colored(self.snapshot.note, role=theme.MUTED)]
        if self.scope == 'since_review':
            return [_colored('No changes since last review. Press Ctrl+V to switch views.', role=theme.MUTED)]
        if self.scope == 'uncommitted':
            return [_colored('Working tree is clean. Press Ctrl+V to view branch changes.', role=theme.MUTED)]
        return [_colored('No changes to review.', role=theme.MUTED)]

    def _gutter_width(self) -> int:
        highest = 0
        for file in self.visible_files:
            for entry in file.lines:
                if entry.old_line and entry.old_line > highest:
                    highest = entry.old_line
                if entry.new_line and entry.new_line > highest:
                    highest = entry.new_line
        return max(3, len(str(highest)))

    def _render_diff_row(
        self,
        row: _DiffRow,
        *,
        is_cursor: bool,
        is_match: bool,
        width: int,
        gutter_width: int,
        theme_key: tuple[str, str | None],
        renderer: DiffRenderer,
    ) -> list[str]:
        active = is_cursor and self.focus == 'diff'
        cursor_mark = (
            _colored('❯', role=theme.ACCENT, bold=True)
            if active
            else (_colored('›', role=theme.MUTED) if is_cursor else ' ')
        )
        if row.kind == 'spacer':
            return ['']
        if row.kind == 'file' and row.file is not None:
            return [self._render_file_banner(row.file, cursor_mark=cursor_mark, active=active, width=width)]
        if row.kind == 'info':
            return [f'{cursor_mark}  {_colored(row.text, role=theme.MUTED)}']
        if row.kind == 'note':
            return [self._render_note_row(row, cursor_mark=cursor_mark)]
        assert row.entry is not None and row.entry_index is not None
        return self._render_entry_row(
            row.path,
            row.entry_index,
            row.entry,
            cursor_mark=cursor_mark,
            active=active,
            is_match=is_match,
            width=width,
            gutter_width=gutter_width,
            theme_key=theme_key,
            renderer=renderer,
        )

    def _render_file_banner(self, file: ReviewedFile, *, cursor_mark: str, active: bool, width: int) -> str:
        uncommitted = ' · ●' if self.scope == 'all' and file.uncommitted else ''
        label = f' {_safe(file.path)} ({file.status} +{file.added} -{file.removed}{uncommitted}) '
        rule_len = max(2, width - visible_length(label) - 4)
        banner = f'━━{label}{"━" * rule_len}'
        role = theme.ACCENT if active else theme.INFO
        return f'{cursor_mark} {_colored(banner, role=role, bold=True)}'

    def _render_note_row(self, row: _DiffRow, *, cursor_mark: str) -> str:
        bar = _colored('┃', role=theme.WARNING, bold=True)
        if row.note_line_index == 0:
            assert row.anchor is not None
            tag = 'File note:' if row.anchor.side == 'file' else 'Outdated note:' if row.anchor.outdated else 'Note:'
            return f'{cursor_mark}  {bar} {_colored(tag, role=theme.WARNING, bold=True)} {_safe(row.text)}'
        return f'{cursor_mark}  {bar}       {_safe(row.text)}'

    def _render_entry_row(
        self,
        path: str,
        entry_index: int,
        entry: DiffEntry,
        *,
        cursor_mark: str,
        active: bool,
        is_match: bool,
        width: int,
        gutter_width: int,
        theme_key: tuple[str, str | None],
        renderer: DiffRenderer,
    ) -> list[str]:
        dual = width >= 56
        gutter = self._format_gutter(entry, gutter_width=gutter_width, dual=dual, active=active, is_match=is_match)
        content_width = self._entry_content_width(width, gutter_width)
        chunks = self._wrapped_entry_lines(theme_key, renderer, path, entry_index, entry, content_width)
        out = [f'{cursor_mark}{gutter} {chunks[0]}']
        if len(chunks) > 1:
            cont_gutter = self._format_gutter(
                entry, gutter_width=gutter_width, dual=dual, active=active, is_match=is_match, continuation=True
            )
            out.extend(f' {cont_gutter} {chunk}' for chunk in chunks[1:])
        return out

    def _format_gutter(
        self,
        entry: DiffEntry,
        *,
        gutter_width: int,
        dual: bool,
        active: bool,
        is_match: bool,
        continuation: bool = False,
    ) -> str:
        if continuation or entry.kind in ('hunk', 'meta'):
            text = ' ' * (gutter_width * 2 + 1 if dual else gutter_width)
        elif dual:
            old_str = f'{entry.old_line:>{gutter_width}}' if entry.old_line is not None else ' ' * gutter_width
            new_str = f'{entry.new_line:>{gutter_width}}' if entry.new_line is not None else ' ' * gutter_width
            text = f'{old_str} {new_str}'
        else:
            line = entry.new_line if entry.new_line is not None else entry.old_line
            text = f'{line:>{gutter_width}}' if line is not None else ' ' * gutter_width
        role = theme.ACCENT if active else (theme.WARNING if is_match else theme.MUTED)
        return f'{theme.sgr(role, bold=active or is_match)}{text}{_RESET}'

    def _wrapped_entry_lines(
        self,
        theme_key: tuple[str, str | None],
        renderer: DiffRenderer,
        path: str,
        entry_index: int,
        entry: DiffEntry,
        content_width: int,
    ) -> tuple[str, ...]:
        wrap_key = (theme_key[0], theme_key[1], self.scope, path, entry_index, content_width)
        if (cached := self._wrap_cache.get(wrap_key)) is not None:
            self._wrap_cache.move_to_end(wrap_key)
            return cached
        rendered = self._cached_entry(theme_key, renderer, path, entry_index, entry)
        chunks = (
            (rendered,)
            if visible_length(rendered) <= content_width
            else tuple(wrap_ansi(rendered, content_width, break_words=True))
        )
        self._wrap_cache[wrap_key] = chunks
        if len(self._wrap_cache) > _MAX_CACHE_ENTRIES:
            self._wrap_cache.popitem(last=False)
        return chunks

    def _cached_entry(
        self,
        theme_key: tuple[str, str | None],
        renderer: DiffRenderer,
        path: str,
        entry_index: int,
        entry: DiffEntry,
    ) -> str:
        cache_key = (theme_key[0], theme_key[1], self.scope, path, entry_index)
        if (cached := self._render_cache.get(cache_key)) is not None:
            self._render_cache.move_to_end(cache_key)
            return cached
        safe_text, spans = _safe_with_spans(entry.text, trailing_cr=entry.trailing_cr)
        if entry.kind == 'hunk':
            rendered = _style_escaped_spans(f'{_DIM}{theme.sgr(theme.INFO)}{safe_text}{_RESET}', spans, offset=0)
        elif entry.kind == 'meta':
            rendered = _style_escaped_spans(f'{_DIM}{safe_text}{_RESET}', spans, offset=0)
        else:
            lang = language_from_header(f'+++ b/{path}') or 'text'
            prefix = '+' if entry.kind == 'add' else '-' if entry.kind == 'remove' else ' '
            diff_line = DiffLine(kind=entry.kind, content=safe_text, raw=f'{prefix}{safe_text}')
            rendered = renderer.render_line(diff_line, language=lang) or ''
            rendered = _style_escaped_spans(rendered, spans, offset=2)
        self._render_cache[cache_key] = rendered
        if len(self._render_cache) > _MAX_CACHE_ENTRIES:
            self._render_cache.popitem(last=False)
        return rendered

    def _status_bar(self, width: int) -> str:
        if self.mode == 'note' and self.editing_anchor is not None:
            prompt = f'Note on {self.editing_anchor.label}: '
            return self._render_input_line(prompt, width=width, role=theme.WARNING)
        if self.mode == 'search':
            label = 'Filter files: ' if self.search_target == 'files' else 'Search diff: '
            return self._render_input_line(label, width=width, role=theme.INFO)
        if self.notice:
            return _colored(self.notice, role=theme.INFO)
        return ''

    def _render_input_line(self, prefix: str, *, width: int, role: str) -> str:
        safe_prefix = _safe(prefix)
        max_prefix = max(0, width - min(12, max(2, width // 3)))
        if len(safe_prefix) > max_prefix:
            safe_prefix = safe_prefix[:max_prefix]
        text = _safe(self.input_buffer)
        cursor = min(len(_safe(self.input_buffer[: self.input_cursor])), len(text))
        avail = max(1, width - len(safe_prefix) - 1)
        start = max(0, cursor - avail + 1)
        window = text[start : start + avail]
        rel = cursor - start
        before, after = window[:rel], window[rel:]
        return f'{_colored(safe_prefix, role=role, bold=True)}{before}▌{after}'

    def footer(self, *, width: int = 120) -> str:
        """Mode-specific key hints following Pax's capitalization and separator rules."""
        if self.mode == 'note':
            hints = ['Enter save (empty deletes)', 'Esc cancel']
        elif self.mode == 'search':
            if self.search_target == 'files':
                hints = ['Enter apply', 'Up/Down select', 'Esc clear']
            else:
                hints = ['Enter apply', 'Ctrl+S/Ctrl+R next/prev', 'Esc clear']
        elif self.focus == 'files':
            hints = [
                'Enter open diff',
                'Tab pane',
                'Up/Down move',
                'Ctrl+V view',
                'Ctrl+A mark reviewed',
                'Ctrl+N file note',
                '/ search',
                'Ctrl+E edit',
                'Ctrl+G refresh',
                'Esc close',
            ]
        else:
            hints = [
                'Tab pane',
                'Up/Down move',
                'Ctrl+V view',
                'Ctrl+A mark reviewed',
                'Ctrl+N note',
                '/ search',
                'Ctrl+E edit',
                'Ctrl+G refresh',
                'Esc close',
            ]
        return _colored(_fit_hints(hints, width), role=theme.MUTED)

    def handle_key(self, key: QuestionKey) -> BrowserAction | None:
        """Process one decoded key or paste; return a `BrowserAction` when leaving the loop, else `None`."""
        if isinstance(key, TranscriptKey):
            if key.key not in ('pageup', 'pagedown'):
                return None
            key = key.key
        if isinstance(key, Paste):
            if self.mode == 'note':
                self._insert_paste(key.text, max_len=_MAX_NOTE_LEN)
            elif self.mode == 'search':
                if self._insert_paste(key.text, max_len=_MAX_QUERY_LEN):
                    self._apply_live_search()
            else:
                self._confirming_mark = False
            return None
        if self.mode == 'note':
            self._handle_note_key(key)
            return None
        if self.mode == 'search':
            self._handle_search_key(key)
            return None
        return self._handle_browse_key(key)

    def _insert_paste(self, text: str, *, max_len: int) -> bool:
        """Insert pasted text into the active input buffer without firing newlines or shortcuts."""
        normalized = text.replace('\r\n', ' ')
        cleaned = ''.join(' ' if ch in '\r\n\t' else ch for ch in normalized if ch in '\r\n\t' or ch.isprintable())
        room = max_len - len(self.input_buffer)
        if not cleaned or room <= 0:
            return False
        chunk = cleaned[:room]
        buf, cur = self.input_buffer, self.input_cursor
        self.input_buffer = buf[:cur] + chunk + buf[cur:]
        self.input_cursor = cur + len(chunk)
        return True

    def _handle_browse_key(self, key: str) -> BrowserAction | None:
        confirming, self._confirming_mark = self._confirming_mark, False
        if self._handle_nav_key(key):
            return None
        match key:
            case 'ctrl-c' | 'q':
                return CloseReview(notes=self.ordered_notes())
            case Key.ESCAPE:
                return self._escape_browse()
            case 'ctrl-v' | 'v':
                self._cycle_scope()
            case 'ctrl-a':
                self._mark_reviewed(confirmed=confirming)
            case 'ctrl-n' | 'n':
                self._start_note()
            case '/' | 'ctrl-f':
                self._start_search()
            case 'ctrl-s':
                self._jump_search_match(1)
            case 'ctrl-r':
                self._jump_search_match(-1)
            case 'ctrl-g' | 'r':
                self._refresh_action()
            case 'ctrl-e':
                # Ctrl only: a pasted `e` must not start an editor that reads the rest of the paste as commands.
                return self._request_editor()
            case _:
                pass
        return None

    def _handle_nav_key(self, key: str) -> bool:
        match key:
            case Key.TAB:
                self.focus = 'diff' if self.focus == 'files' else 'files'
                self.notice = ''
            case Key.LEFT:
                self.focus = 'files'
                self.notice = ''
            case Key.RIGHT | Key.ENTER:
                self._enter_or_right(key)
            case Key.UP | 'k':
                self._move(-1)
            case Key.DOWN | 'j':
                self._move(1)
            case Key.PAGE_UP | 'pageup':
                self._move(-max(1, self._last_body_height - 2))
            case Key.PAGE_DOWN | 'pagedown':
                self._move(max(1, self._last_body_height - 2))
            case 'ctrl-u':
                self._move(-max(1, (self._last_body_height - 1) // 2))
            case 'ctrl-d':
                self._move(max(1, (self._last_body_height - 1) // 2))
            case Key.HOME:
                self._jump_edge(start=True)
            case Key.END:
                self._jump_edge(start=False)
            case '[':
                self._jump_file(-1)
            case ']':
                self._jump_file(1)
            case _:
                return False
        return True

    def _escape_browse(self) -> BrowserAction | None:
        if self.file_query or self.diff_query:
            self.file_query = ''
            self.diff_query = ''
            self._rebuild_rows(keep_position=True)
            self.notice = 'Cleared search.'
            return None
        return CloseReview(notes=self.ordered_notes())

    def _enter_or_right(self, key: str) -> None:
        if self.focus == 'files':
            self.focus = 'diff'
            self.notice = ''
            if self.selected_path is not None and (idx := self._file_row_index(self.selected_path)) is not None:
                self.diff_cursor = idx
                self.diff_scroll = idx
                self._ensure_diff_visible()
        elif key == Key.ENTER and (row := self._current_row()) is not None and row.kind == 'note':
            self._start_note()

    def _move(self, delta: int) -> None:
        self.notice = ''
        if self.focus == 'files':
            self._move_file(delta)
        else:
            self._move_diff(delta)

    def _move_file(self, delta: int) -> None:
        files = self.visible_files
        if not files:
            return
        idx = next((i for i, file in enumerate(files) if file.path == self.selected_path), 0)
        target = files[max(0, min(len(files) - 1, idx + delta))]
        self.selected_path = target.path
        row_idx = self._file_row_index(target.path)
        assert row_idx is not None
        self.diff_cursor = row_idx
        self.diff_scroll = row_idx
        self._ensure_diff_visible()

    def _move_diff(self, delta: int) -> None:
        if not self._rows:
            return
        target = max(0, min(len(self._rows) - 1, self.diff_cursor + delta))
        step = 1 if delta >= 0 else -1
        while 0 <= target < len(self._rows) and self._rows[target].kind == 'spacer':
            target += step
        assert 0 <= target < len(self._rows)
        self.diff_cursor = target
        self._sync_selected_path()
        self._ensure_diff_visible()

    def _jump_edge(self, *, start: bool) -> None:
        self.notice = ''
        if self.focus == 'files':
            files = self.visible_files
            if files:
                self._move_file(-len(files) if start else len(files))
        elif self._rows:
            self.diff_cursor = 0 if start else len(self._rows) - 1
            self._sync_selected_path()
            self._ensure_diff_visible()

    def _jump_file(self, direction: int) -> None:
        headers = [idx for idx, row in enumerate(self._rows) if row.kind == 'file']
        if not headers:
            return
        if direction > 0:
            target = next((idx for idx in headers if idx > self.diff_cursor), headers[-1])
        else:
            target = next((idx for idx in reversed(headers) if idx < self.diff_cursor), headers[0])
        self.diff_cursor = target
        self.diff_scroll = target
        self._sync_selected_path()
        self._ensure_diff_visible()

    def _cycle_scope(self) -> None:
        next_index = (_SCOPES.index(self.scope) + 1) % len(_SCOPES)
        self.scope = _SCOPES[next_index]
        self._render_cache.clear()
        self._wrap_cache.clear()
        self._rebuild_rows(keep_position=True)
        self.notice = self._omitted_notice() or f'Viewing {_SCOPE_LABELS[self.scope]}.'

    def _mark_reviewed(self, *, confirmed: bool) -> None:
        # The checkpoint covers the whole tree: warn unless this view is what it newly covers, shown in full.
        covers = self.bundle.since_review if self.bundle.since_review.has_checkpoint else self.bundle.all
        shown = self.visible_files
        if not confirmed and (
            self.snapshot is not covers
            or covers.omitted
            or len(shown) < len(covers.files)
            or any(map(_hides_content, shown))
        ):
            self._confirming_mark = True
            self.notice = 'Some changes are hidden or cut short here. Press Ctrl+A again to mark everything reviewed.'
            return
        try:
            dropped = self.reload(mark_reviewed=True)
        except ReviewError as exc:
            self.notice = _safe(str(exc))
            return
        new_count = len(self.bundle.since_review.files)
        base = (
            f'Marked reviewed ({new_count} new change{"s" if new_count != 1 else ""} since load).'
            if new_count
            else 'Marked reviewed.'
        )
        self.notice = _with_dropped_notice(base, dropped)

    def _refresh_action(self) -> None:
        try:
            dropped = self.reload(mark_reviewed=False)
        except ReviewError as exc:
            self.notice = _safe(str(exc))
            return
        self.notice = _with_dropped_notice(self._omitted_notice() or 'Refreshed.', dropped)

    def _start_note(self) -> None:
        anchor, context, line = self._active_note_target()
        if anchor is None:
            self.notice = 'Nothing selected to annotate.'
            return
        existing = self.notes.get(anchor)
        self.editing_anchor = anchor
        if existing is not None and not context:
            context, line = existing.context, existing.line
        self.editing_context, self.editing_line = context, line
        self.input_buffer = existing.text if existing is not None else ''
        self.input_cursor = len(self.input_buffer)
        self.mode = 'note'
        self.notice = ''

    def _active_note_target(self) -> tuple[NoteAnchor | None, tuple[str, ...], str]:
        if self.focus == 'files':
            if self.selected_path is None:
                return None, (), ''
            return NoteAnchor(path=self.selected_path, side='file'), (), ''
        row = self._current_row()
        if row is None:
            return None, (), ''
        if row.kind == 'note' and row.anchor is not None:
            if (existing := self.notes.get(row.anchor)) is None:
                return row.anchor, (), ''
            return row.anchor, existing.context, existing.line
        if row.kind == 'entry' and row.file is not None and row.entry_index is not None and row.anchor is not None:
            idx = row.entry_index
            return row.anchor, diff_context_lines(row.file.lines, idx), row.file.lines[idx].raw
        return NoteAnchor(path=row.path, side='file'), (), ''

    def _save_note(self) -> None:
        anchor = self.editing_anchor
        self.editing_anchor = None
        self.mode = 'browse'
        assert anchor is not None
        text = self.input_buffer.strip()
        if not text:
            if anchor in self.notes:
                del self.notes[anchor]
                self.notice = f'Removed note on {anchor.label}.'
                self._rebuild_rows(keep_position=True)
            else:
                self.notice = ''
            return
        self.notes[anchor] = ReviewNote(anchor=anchor, text=text, context=self.editing_context, line=self.editing_line)
        self.notice = f'Saved note on {anchor.label}.'
        self._rebuild_rows(keep_position=True)

    def _handle_note_key(self, key: str) -> None:
        if key in (Key.ESCAPE, 'ctrl-c'):
            self.editing_anchor = None
            self.mode = 'browse'
            return
        if key == Key.ENTER:
            self._save_note()
            return
        self._edit_input_key(key, max_len=_MAX_NOTE_LEN)

    def _start_search(self) -> None:
        self.search_target = self.focus
        self.input_buffer = self.file_query if self.search_target == 'files' else self.diff_query
        self.input_cursor = len(self.input_buffer)
        self.mode = 'search'
        self.notice = ''

    def _handle_search_key(self, key: str) -> None:
        if key in (Key.ESCAPE, 'ctrl-c'):
            if self.search_target == 'files':
                self.file_query = ''
                self._rebuild_rows(keep_position=True)
            else:
                self.diff_query = ''
            self.mode = 'browse'
            self.notice = ''
            return
        if key == Key.ENTER:
            self.mode = 'browse'
            return
        if key == 'ctrl-s':
            self._jump_search_match(1)
            return
        if key == 'ctrl-r':
            self._jump_search_match(-1)
            return
        if key in (Key.UP, Key.DOWN):
            delta = -1 if key == Key.UP else 1
            if self.search_target == 'files':
                self._move_file(delta)
            else:
                self._jump_search_match(delta)
            return
        if self._edit_input_key(key, max_len=_MAX_QUERY_LEN):
            self._apply_live_search()

    def _apply_live_search(self) -> None:
        if self.search_target == 'files':
            self.file_query = self.input_buffer
            self._rebuild_rows(keep_position=True)
            return
        self.diff_query = self.input_buffer
        if not self.diff_query.strip():
            self.notice = ''
            return
        matches = self._diff_match_indices()
        if not matches:
            self.notice = f'No matches for "{self.diff_query}".'
            return
        target = next((idx for idx in matches if idx >= self.diff_cursor), matches[0])
        self.diff_cursor = target
        self._sync_selected_path()
        self._ensure_diff_visible()
        self.notice = ''

    def _diff_match_indices(self) -> list[int]:
        query = self.diff_query.strip()
        matches: list[int] = []
        for idx, row in enumerate(self._rows):
            if row.kind == 'entry' and row.entry is not None and _matches_words(row.entry.raw, query):
                matches.append(idx)
            elif row.kind == 'file' and _matches_words(row.path, query):
                matches.append(idx)
            elif row.kind == 'note':
                assert row.anchor is not None
                if _matches_words(self.notes[row.anchor].text, query):
                    matches.append(idx)
        return matches

    def _jump_search_match(self, direction: int) -> None:
        if not self.diff_query.strip():
            self.notice = 'No active diff search. Press / to search.'
            return
        matches = self._diff_match_indices()
        if not matches:
            self.notice = f'No matches for "{self.diff_query}".'
            return
        if direction > 0:
            target = next((idx for idx in matches if idx > self.diff_cursor), matches[0])
        else:
            target = next((idx for idx in reversed(matches) if idx < self.diff_cursor), matches[-1])
        self.diff_cursor = target
        self.focus = 'diff'
        self._sync_selected_path()
        self._ensure_diff_visible()
        pos = matches.index(target) + 1
        self.notice = f'Match {pos}/{len(matches)} for "{self.diff_query}".'

    def _edit_input_key(self, key: str, *, max_len: int) -> bool:
        buf, cur = self.input_buffer, self.input_cursor
        match key:
            case Key.BACKSPACE:
                if cur > 0:
                    self.input_buffer = buf[: cur - 1] + buf[cur:]
                    self.input_cursor = cur - 1
                    return True
            case Key.DELETE:
                if cur < len(buf):
                    self.input_buffer = buf[:cur] + buf[cur + 1 :]
                    return True
            case Key.LEFT:
                self.input_cursor = max(0, cur - 1)
            case Key.RIGHT:
                self.input_cursor = min(len(buf), cur + 1)
            case Key.HOME | 'ctrl-a':
                self.input_cursor = 0
            case Key.END | 'ctrl-e':
                self.input_cursor = len(buf)
            case 'ctrl-u':
                if cur > 0:
                    self.input_buffer = buf[cur:]
                    self.input_cursor = 0
                    return True
            case 'ctrl-w':
                return self._delete_prev_word()
            case _ if len(key) == 1 and key.isprintable() and len(buf) < max_len:
                self.input_buffer = buf[:cur] + key + buf[cur:]
                self.input_cursor = cur + 1
                return True
            case _:
                pass
        return False

    def _delete_prev_word(self) -> bool:
        cur = self.input_cursor
        if cur == 0:
            return False
        start = cur
        while start > 0 and self.input_buffer[start - 1].isspace():
            start -= 1
        while start > 0 and not self.input_buffer[start - 1].isspace():
            start -= 1
        self.input_buffer = self.input_buffer[:start] + self.input_buffer[cur:]
        self.input_cursor = start
        return True

    def _request_editor(self) -> OpenInEditor | None:
        command = self.editor_cmd()
        if command is None:
            self.notice = 'Set $VISUAL or $EDITOR to open files in an editor (not on Windows).'
            return None
        path = self._selected_file_path()
        if path is None:
            self.notice = 'No file selected.'
            return None
        full = checkout_file(self.bundle.repo_root, path)
        if full is None:
            self.notice = f'{_safe(path)} is outside the checkout or a symlink.'
            return None
        if not full.exists():
            self.notice = f'{_safe(path)} does not exist on disk.'
            return None
        if full.is_dir() or full.suffix == '.code-workspace':
            # An editor may open these as a workspace, which can run the repository's tasks.
            self.notice = f'{_safe(path)} would open as a workspace, not a file.'
            return None
        return OpenInEditor(command=tuple(command), path=full, line=self._editor_line())

    def _selected_file_path(self) -> str | None:
        if self.focus == 'diff' and (row := self._current_row()) is not None:
            return row.path
        return self.selected_path

    def _editor_line(self) -> int | None:
        if self.focus != 'diff':
            return None
        row = self._current_row()
        assert row is not None
        if row.entry is not None:
            return row.entry.new_line or row.entry.old_line
        if row.anchor is not None and not row.anchor.outdated and row.anchor.line > 0:
            return row.anchor.line
        return None

    def launch_editor(self, request: OpenInEditor) -> None:
        """Run the requested external editor outside the alternate screen and refresh diffs on exit."""
        args = editor_args(request.command, request.path, line=request.line)
        if args is None:
            self.notice = (
                f"{_safe(request.command[0])} would read the ':' in {_safe(request.path.name)} as a line number."
            )
            return
        try:
            self.run_editor(args)
        except OSError as exc:
            self.notice = f'Could not start editor: {_safe(str(exc))}'
            return
        self._refresh_action()

    def loop(self) -> BrowserAction:
        """Scriptable event loop; repaints only on input or terminal resize."""
        dirty = True
        previous_size: tuple[int, int] | None = None
        while True:
            size = self.size()
            if dirty or size != previous_size:
                frame = self.frame(width=size[0], height=size[1])
                self.output.write('\x1b[H' + '\r\n'.join(f'{line}\x1b[K' for line in frame) + '\x1b[J')
                self.output.flush()
                previous_size = size
                dirty = False
            try:
                key = self.key_source()
                if key:
                    dirty = True
                    action = self.handle_key(key)
                    if action is not None:
                        return action
            except Exception as exc:  # noqa: BLE001 -- errors stay inside the alternate screen.
                self.notice = _safe(str(exc))
                dirty = True

    def run_once(self) -> BrowserAction:
        """Own the alternate screen with bracketed paste enabled until closed or opening an editor."""
        with terminal_session(self.output):
            self.output.write(_BRACKETED_PASTE_ON)
            self.output.flush()
            try:
                return self.loop()
            finally:
                self.output.write(_BRACKETED_PASTE_OFF)
                self.output.flush()

    def run(self) -> tuple[ReviewNote, ...]:
        """Own the alternate screen until closed, releasing it around `$VISUAL`/`$EDITOR`."""
        while True:
            action = self.run_once()
            if isinstance(action, CloseReview):
                return action.notes
            self.launch_editor(action)


async def open_diff_browser(
    workspace: Path,
    *,
    conversation_id: str,
    persistent: Callable[[], bool],
    memory_checkpoints: dict[str, str],
    scope: DiffScope | None = None,
    run: Callable[[DiffBrowser], tuple[ReviewNote, ...]] | None = None,
) -> tuple[ReviewNote, ...]:
    """Load Git diffs and open the `/diffs` browser until closed; returns all recorded notes.

    `persistent` is evaluated on load, refresh, and `Ctrl+A` so `/diffs` opened mid-turn notices
    if the conversation is saved before the user records a checkpoint.

    Raises:
        ValueError: no terminal is available (under `without_terminal`), or `workspace` cannot be diffed.
    """
    require_terminal(instead='the Changes panel')

    try:
        initial = await load_review_bundle(
            workspace,
            conversation_id=conversation_id,
            persistent=persistent(),
            memory_checkpoint=memory_checkpoints.get(conversation_id),
        )
    except ReviewError as exc:
        raise ValueError(terminal_text(str(exc))) from None

    loop = asyncio.get_running_loop()
    latest = [initial]

    async def load_latest() -> ReviewBundle:
        bundle = await load_review_bundle(
            workspace,
            conversation_id=conversation_id,
            persistent=persistent(),
            memory_checkpoint=memory_checkpoints.get(conversation_id),
        )
        latest[0] = bundle
        return bundle

    async def mark_and_reload() -> ReviewBundle:
        persisting = persistent()
        oid = await save_checkpoint(
            workspace,
            conversation_id=conversation_id,
            persistent=persisting,
            tree_oid=latest[0].snapshot_oid,
        )
        if not persisting and persistent():
            # Saved during the await: `load_latest` now reads the ref, not memory.
            await write_checkpoint_ref(workspace, conversation_id=conversation_id, tree_oid=oid)
            persisting = True
        if persisting:
            memory_checkpoints.pop(conversation_id, None)
        else:
            memory_checkpoints[conversation_id] = oid
        return await load_latest()

    def refresh_sync() -> ReviewBundle:
        return asyncio.run_coroutine_threadsafe(load_latest(), loop).result()

    def mark_sync() -> ReviewBundle:
        return asyncio.run_coroutine_threadsafe(mark_and_reload(), loop).result()

    def build_browser() -> DiffBrowser:
        return DiffBrowser(
            bundle=initial,
            refresh=refresh_sync,
            mark_reviewed=mark_sync,
            scope=scope,
        )

    if run is not None:
        return await run_worker(lambda: run(build_browser()))
    browser: DiffBrowser | None = None
    while True:
        with question_input() as key_source:

            def run_step() -> BrowserAction:
                nonlocal browser
                if browser is None:
                    browser = build_browser()
                browser.key_source = key_source
                return browser.run_once()

            action = await run_worker(run_step)
        if isinstance(action, CloseReview):
            return action.notes
        assert browser is not None
        await run_worker(partial(browser.launch_editor, action))

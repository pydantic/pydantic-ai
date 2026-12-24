"""Compact transcript: a bounded per-turn process summary between the prompt and the final reply, expanded by Ctrl+O."""

from __future__ import annotations

import io
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import PurePosixPath
from typing import Literal, Protocol

from rich.console import Console
from rich.text import Text

from pydantic_ai import CapabilityEvent, FunctionToolCallEvent, FunctionToolResultEvent, ToolCallPart
from pydantic_ai_harness.file_system import FileChangeRequestedEvent, FileEditedEvent, FileWrittenEvent
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandOutputEvent, CommandStartedEvent
from pydantic_ai_harness.shell._persistent import command_output
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import MarkdownBlock
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.duration import format_duration
from pydantic_ai_pax.ui.rendering.explored_group import GATHERING_NOUNS, GATHERING_TOOLS
from pydantic_ai_pax.ui.rendering.grep_output import grep_argument
from pydantic_ai_pax.ui.rendering.native_tool_calls import NativeMCPToolCallEvent, NativeToolResultEvent
from pydantic_ai_pax.ui.rendering.tool_output import (
    BACKGROUND_HANDOFF_TEXT,
    EXPAND_HINT,
    ColorSystemName,
    FileChangeTracker,
    color_system,
    draw_result_row,
    inspection_argument,
    print_diff,
    print_expanded_shell,
    print_shell_header,
    render_to_ansi,
    terminal_text,
    tool_arguments_text,
    tool_failure_reason,
    tool_header,
)

ActionKind = Literal['explore', 'shell', 'file_change', 'mcp', 'tool']

HEAD_ROWS = 3
"""Leading process rows kept visible when middle actions fold."""
TAIL_ROWS = 3
"""Trailing process rows kept visible when middle actions fold."""
MAX_VISIBLE_ROWS = HEAD_ROWS + TAIL_ROWS + 1
"""Most rows a collapsed process block shows before folding middle actions."""
_MAX_PREVIEWS = 4
"""Most action previews shown inline before switching to `+N · latest...`."""
_MIN_HINT_WIDTH = len(EXPAND_HINT) + 23
"""Narrowest terminal width at which the collapsed block appends `ctrl+o to expand`."""
_MAX_EXPANDED_CHARS = 512_000
"""Per-block cap on retained expanded text, shell output, and diffs so closures stay memory-bounded."""
_MAX_ENTRIES = 1_000
"""Per-block cap on retained process entries so pathological turns stay memory-bounded."""
_MAX_PREVIEW_CHARS = 256
"""Per-entry cap on preview, failure, and summary strings retained outside the expanded payload budget."""
_MAX_PATH_CHARS = 512
"""Per-entry cap on file paths retained separately from the expanded payload budget for file identity."""

_MARKDOWN_PREFIX = re.compile(r'^(?:#+\s*|[-*+]\s+|>\s+)+')
_PROVIDER_SUFFIX = re.compile(r'(?<!\s)\s+\([^()]+\)$')

_FOLD_SIMPLE_NOUNS: dict[ActionKind, tuple[str, str]] = {
    'shell': ('command', 'commands'),
    'mcp': ('MCP tool', 'MCP tools'),
    'tool': ('tool', 'tools'),
}
_SIMPLE_GROUP_LABELS: dict[ActionKind, tuple[str, str, str]] = {
    'shell': ('Ran', 'command', 'commands'),
    'mcp': ('Called', 'MCP tool', 'MCP tools'),
    'tool': ('Called', 'tool', 'tools'),
}


class RenderMarkdown(Protocol):
    """Render Markdown source to ANSI at `width` in the active theme."""

    def __call__(self, *, source: str, width: int, thinking: bool, colors: ColorSystemName | None) -> str: ...


_RenderCacheKey = tuple[int, theme.RenderKey, ColorSystemName | None]


@dataclass
class _ThinkingEntry:
    text: str = ''
    started_at: float | None = None
    duration: float | None = None
    done: bool = False
    preview: str = ''
    preview_buf: str = ''
    preview_done: bool = False
    rendered_cache: tuple[_RenderCacheKey, str] | None = None


@dataclass
class _NoteEntry:
    text: str
    rendered_cache: tuple[_RenderCacheKey, str] | None = None


@dataclass
class _ToolEntry:
    tool_call_id: str | None
    tool_name: str
    kind: ActionKind
    preview: str
    argument: str
    file_path: str = ''
    file_op: Literal['edit', 'write'] | None = None
    done: bool = False
    backgrounded: bool = False
    failed: bool = False
    failure_reason: str = ''
    native_summary: str = ''
    shell_exit_code: int | None = None
    shell_finished: bool = False
    shell_pid: int | None = None
    shell_line_count: int = 0
    shell_truncated: bool = False
    shell_output_path: str | None = None
    shell_output: str = ''
    diff: str = ''
    diff_truncated: bool = False
    rendered_cache: tuple[_RenderCacheKey, str] | None = None


_Entry = _ThinkingEntry | _NoteEntry | _ToolEntry


@dataclass
class _CollapsedThinking:
    entry: _ThinkingEntry


@dataclass
class _CollapsedTools:
    kind: ActionKind
    calls: list[_ToolEntry] = field(default_factory=list[_ToolEntry])


_CollapsedRow = _CollapsedThinking | _CollapsedTools


@dataclass
class _ProcessState:
    entries: list[_Entry] = field(default_factory=list[_Entry])
    trailing_blank: bool = False
    retained_chars: int = 0
    overhead_chars: int = 0
    dropped_entries: int = 0
    dropped_failed: int = 0
    omitted_at: int = 0
    block: MarkdownBlock | None = None

    @property
    def charged_chars(self) -> int:
        return self.retained_chars + self.overhead_chars


def _first_line(text: str) -> str:
    for raw in text.splitlines():
        cleaned = raw.strip()
        if cleaned:
            return cleaned
    return ''


def _thinking_preview(text: str) -> str:
    line = _MARKDOWN_PREFIX.sub('', _first_line(text)).strip()
    if line.startswith('**') and line.endswith('**') and len(line) > 4:
        line = line[2:-2].strip()
    return terminal_text(line, keep='')


def _update_thinking_preview(entry: _ThinkingEntry, chunk: str) -> bool:
    """Incrementally update `entry.preview` from `chunk`, stopping once line 1 is complete."""
    if entry.preview_done or not chunk:
        return False
    before = entry.preview
    for part in chunk.splitlines(keepends=True):
        line = part.rstrip('\r\n')
        if not entry.preview_buf:
            line = line.lstrip()
            if not line:
                continue
        remaining = _MAX_PREVIEW_CHARS - len(entry.preview_buf)
        entry.preview_buf += line[:remaining]
        if part.endswith(('\n', '\r')) or len(entry.preview_buf) >= _MAX_PREVIEW_CHARS:
            entry.preview_done = True
            break
    if entry.preview_buf:
        entry.preview = _thinking_preview(entry.preview_buf)
    return entry.preview != before


def _basename(path: str) -> str:
    normalized = path.replace('\\', '/').rstrip('/')
    return PurePosixPath(normalized).name or path


def _parent_and_name(path: str) -> str:
    parts = PurePosixPath(path.replace('\\', '/').rstrip('/')).parts
    return str(PurePosixPath(*parts[-2:])) if len(parts) >= 2 else _basename(path)


def _strip_provider_suffix(name: str) -> str:
    return _PROVIDER_SUFFIX.sub('', name).strip()


def _explore_preview(part: ToolCallPart, argument: str) -> str:
    args = part.args_as_dict()
    if part.tool_name in ('read_file', 'file_info') and isinstance(path := args.get('path'), str) and path:
        return _basename(path)
    if part.tool_name in ('list_files', 'list_directory'):
        path = args.get('path')
        glob = args.get('glob')
        base = _basename(path) if isinstance(path, str) and path else '.'
        return f'{base} {glob}' if isinstance(glob, str) and glob else base
    if isinstance(pattern := args.get('pattern'), str) and pattern:
        return f'{pattern!r}'
    return argument


def _classify_explore(part: ToolCallPart, *, arg_chars: int) -> tuple[ActionKind, str, str]:
    argument = grep_argument(part) or inspection_argument(part)
    if argument is not None:
        return 'explore', _explore_preview(part, argument), argument
    argument = tool_arguments_text(part.args_as_dict(), max_chars=arg_chars).plain
    if not argument:
        return 'explore', '', ''
    preview = _explore_preview(part, argument)
    if len(preview) > arg_chars:
        preview = preview[: arg_chars - 1] + '…'
    return 'explore', preview, argument


def _classify_tool(part: ToolCallPart, *, arg_chars: int, is_mcp: bool = False) -> tuple[ActionKind, str, str]:
    """Return `(kind, preview, argument)` for `part`."""
    name = part.tool_name
    if is_mcp:
        argument = tool_arguments_text(part.args_as_dict(), max_chars=arg_chars).plain
        return 'mcp', _strip_provider_suffix(name), argument
    if name in GATHERING_TOOLS:
        return _classify_explore(part, arg_chars=arg_chars)
    argument = tool_arguments_text(part.args_as_dict(), max_chars=arg_chars).plain
    return 'tool', _strip_provider_suffix(name), argument


def _collapse(entries: Sequence[_Entry]) -> list[_CollapsedRow]:
    """Group consecutive same-kind tool calls while keeping thoughts as standalone 1-line rows."""
    rows: list[_CollapsedRow] = []
    for entry in entries:
        if isinstance(entry, _NoteEntry):
            continue
        if isinstance(entry, _ThinkingEntry):
            rows.append(_CollapsedThinking(entry))
            continue
        if rows and isinstance(rows[-1], _CollapsedTools) and rows[-1].kind == entry.kind:
            rows[-1].calls.append(entry)
        else:
            rows.append(_CollapsedTools(kind=entry.kind, calls=[entry]))
    return rows


def _plural(count: int, one: str, many: str) -> str:
    return f'{count} {one if count == 1 else many}'


def _unique_file_paths(calls: Sequence[_ToolEntry]) -> list[str]:
    return list(dict.fromkeys(key for call in calls if (key := call.file_path or call.argument or call.preview)))


def _group_verb_and_count(group: _CollapsedTools) -> tuple[str, str]:
    calls = group.calls
    if simple := _SIMPLE_GROUP_LABELS.get(group.kind):
        verb, one, many = simple
        return verb, _plural(len(calls), one, many)
    if group.kind == 'explore':
        counts = Counter(GATHERING_NOUNS[call.tool_name] for call in calls)
        summary = ', '.join(_plural(count, one, many) for (one, many), count in counts.items())
        return 'Explored', summary
    ops = {call.file_op for call in calls}
    verb = 'Edited' if ops == {'edit'} else 'Wrote' if ops == {'write'} else 'Modified'
    return verb, _plural(len(_unique_file_paths(calls)) or len(calls), 'file', 'files')


def _group_preview(group: _CollapsedTools) -> str:
    if group.kind == 'file_change':
        paths = _unique_file_paths(group.calls)
        basenames = Counter(_basename(path) for path in paths)
        raw = [_parent_and_name(path) if basenames[_basename(path)] > 1 else _basename(path) for path in paths]
    else:
        raw = [call.preview for call in group.calls if call.preview]
    if not raw:
        return ''
    if len(raw) > _MAX_PREVIEWS:
        summary = f'+{len(raw) - _MAX_PREVIEWS} · {", ".join(raw[-_MAX_PREVIEWS:])}'
    else:
        summary = ', '.join(raw)
    return terminal_text(summary, keep='')


def _render_collapsed_thinking(entry: _ThinkingEntry) -> Text:
    muted = theme.color(theme.MUTED)
    if not entry.done:
        label = 'Thinking…'
    elif entry.duration is not None:
        elapsed = '<1s' if entry.duration < 1 else format_duration(entry.duration)
        label = f'Thought for {elapsed}'
    else:
        label = 'Thought'
    text = Text.assemble(('○ ', muted), (label, theme.color(theme.THINKING)))
    if entry.preview:
        text.append(f' ({entry.preview})', style=muted)
    return text


def _render_collapsed_row(row: _CollapsedRow) -> Text:
    if isinstance(row, _CollapsedThinking):
        return _render_collapsed_thinking(row.entry)
    muted = theme.color(theme.MUTED)
    calls = row.calls
    backgrounded = sum(call.backgrounded for call in calls)
    if any(call.failed for call in calls):
        glyph, dot_style = '● ', theme.color(theme.ERROR)
    elif backgrounded:
        glyph, dot_style = '◐ ', theme.color(theme.INFO)
    elif all(call.done for call in calls):
        glyph, dot_style = '● ', theme.color(theme.SUCCESS)
    else:
        glyph, dot_style = '● ', muted
    verb, count = _group_verb_and_count(row)
    text = Text.assemble((glyph, dot_style), (verb, theme.color(theme.ACCENT)), f' {count}')
    if failed := sum(call.failed for call in calls):
        text.append(f' · {failed} failed', style=theme.color(theme.ERROR))
    if preview := _group_preview(row):
        text.append(f' ({preview})', style=muted)
    if backgrounded:
        bg_label = 'in background' if backgrounded == len(calls) else f'{backgrounded} in background'
        text.append(f' · {bg_label}', style=theme.color(theme.INFO))
    return text


def _fold_noun(call: _ToolEntry) -> tuple[str, str]:
    if call.kind == 'explore':
        one, many = GATHERING_NOUNS[call.tool_name]
        return ('read', 'reads') if one == 'file' else (one, many)
    if call.kind == 'file_change':
        return ('edit', 'edits') if call.file_op == 'edit' else ('write', 'writes')
    return _FOLD_SIMPLE_NOUNS[call.kind]


def _omitted_row(dropped: int, failed: int) -> Text:
    muted = theme.color(theme.MUTED)
    label = _plural(dropped, 'earlier action', 'earlier actions')
    text = Text(f'… {label} omitted', style=muted)
    if failed:
        text.append(f' ({failed} failed)', style=theme.color(theme.ERROR))
    text.append(' …', style=muted)
    return text


def _render_fold_row(middle: Sequence[_CollapsedRow], *, dropped: int = 0, dropped_failed: int = 0) -> Text:
    counts: Counter[tuple[str, str]] = Counter()
    failed = dropped_failed
    for row in middle:
        if isinstance(row, _CollapsedThinking):
            counts[('thought', 'thoughts')] += 1
        else:
            for call in row.calls:
                counts[_fold_noun(call)] += 1
                failed += int(call.failed)
    if dropped:
        counts[('omitted', 'omitted')] = dropped
    total = sum(counts.values())
    breakdown = ', '.join(_plural(count, one, many) for (one, many), count in counts.items())
    muted = theme.color(theme.MUTED)
    text = Text(f'… {total} more {"action" if total == 1 else "actions"} ({breakdown}', style=muted)
    if failed:
        text.append(f', {failed} failed', style=theme.color(theme.ERROR))
    text.append(') …', style=muted)
    return text


def _append_expand_hint(row: Text, *, width: int) -> Text:
    suffix = f' · {EXPAND_HINT}'
    if row.cell_len + len(suffix) <= width:
        row.append(suffix, style=theme.color(theme.MUTED))
        return row
    if width >= _MIN_HINT_WIDTH:
        row.truncate(width - len(suffix), overflow='ellipsis')
        row.append(suffix, style=theme.color(theme.MUTED))
    return row


def _collapsed_lines(state: _ProcessState) -> list[Text]:
    if not state.entries:
        return []
    rows = _collapse(state.entries)
    if len(rows) > MAX_VISIBLE_ROWS:
        head = [_render_collapsed_row(row) for row in rows[:HEAD_ROWS]]
        fold = _render_fold_row(
            rows[HEAD_ROWS:-TAIL_ROWS], dropped=state.dropped_entries, dropped_failed=state.dropped_failed
        )
        tail = [_render_collapsed_row(row) for row in rows[-TAIL_ROWS:]]
        return [*head, fold, *tail]
    if rows:
        lines = [_render_collapsed_row(row) for row in rows]
    else:
        notes = [entry for entry in state.entries if isinstance(entry, _NoteEntry)]
        muted = theme.color(theme.MUTED)
        preview = terminal_text(_first_line(notes[-1].text), keep='')
        label = _plural(len(notes), 'intermediate note', 'intermediate notes')
        lines = [Text(f'○ {label} ({preview})', style=muted)]
    if state.dropped_entries:
        lines.insert(min(state.omitted_at, len(lines) - 1), _omitted_row(state.dropped_entries, state.dropped_failed))
    return lines


def _render_collapsed(
    *,
    source: str,
    width: int,
    state: _ProcessState,
    colors: ColorSystemName | None,
    interactive: bool,
) -> str:
    del source
    lines = _collapsed_lines(state)
    if not lines:
        return ''
    if interactive:
        lines[-1] = _append_expand_hint(lines[-1], width=width)

    def draw(console: Console) -> None:
        for line in lines:
            console.print(line, overflow='ellipsis', no_wrap=True)
        if state.trailing_blank:
            console.print()

    return render_to_ansi(draw, width=width, colors=colors, height=24)


def _render_expanded_shell(console: Console, entry: _ToolEntry, *, shell_lines: int) -> None:
    print_shell_header(console, entry.argument)
    if entry.backgrounded:
        draw_result_row(console, text=BACKGROUND_HANDOFF_TEXT, role=theme.MUTED)
        return
    if entry.shell_finished:
        failed = entry.shell_exit_code not in (None, 0)
        parts = [f'exit {entry.shell_exit_code}' if entry.shell_exit_code is not None else 'running in background']
        if entry.shell_line_count:
            parts.append(_plural(entry.shell_line_count, 'line', 'lines'))
        log = entry.shell_output_path if entry.shell_truncated or entry.shell_exit_code is None else None
        draw_result_row(console, text=' · '.join(parts), role=theme.ERROR if failed else theme.MUTED, log=log)
    if entry.shell_output:
        print_expanded_shell(console, entry.shell_output, limit=max(0, shell_lines))
    if entry.failure_reason:
        draw_result_row(console, text=entry.failure_reason, role=theme.ERROR)


def _render_expanded_tool(console: Console, entry: _ToolEntry, *, shell_lines: int) -> None:
    if entry.kind == 'shell':
        _render_expanded_shell(console, entry, shell_lines=shell_lines)
        return
    console.print(tool_header(name=entry.tool_name, argument=entry.argument or entry.file_path))
    if entry.backgrounded:
        draw_result_row(console, text=BACKGROUND_HANDOFF_TEXT, role=theme.MUTED)
        return
    if entry.kind == 'file_change' and (entry.diff or entry.diff_truncated):
        print_diff(console, entry.diff, truncated=entry.diff_truncated)
    if entry.failure_reason:
        draw_result_row(console, text=entry.failure_reason, role=theme.ERROR)
    elif entry.native_summary:
        draw_result_row(console, text=entry.native_summary, role=theme.MUTED)


def _render_expanded_entry(
    entry: _Entry,
    *,
    width: int,
    colors: ColorSystemName | None,
    render_markdown: RenderMarkdown,
    shell_lines: int,
) -> str:
    key: _RenderCacheKey = (width, theme.render_key(), colors)
    cacheable = isinstance(entry, _NoteEntry) or entry.done or (isinstance(entry, _ToolEntry) and entry.backgrounded)
    if cacheable and entry.rendered_cache is not None and entry.rendered_cache[0] == key:
        return entry.rendered_cache[1]
    if isinstance(entry, _ThinkingEntry):
        rendered = render_markdown(source=entry.text, width=width, thinking=True, colors=colors)
    elif isinstance(entry, _NoteEntry):
        rendered = render_markdown(source=entry.text, width=width, thinking=False, colors=colors)
    else:
        rendered = render_to_ansi(
            partial(_render_expanded_tool, entry=entry, shell_lines=shell_lines), width=width, colors=colors, height=24
        )
    if cacheable:
        entry.rendered_cache = (key, rendered)
    return rendered


def _render_expanded(
    *,
    source: str,
    width: int,
    state: _ProcessState,
    colors: ColorSystemName | None,
    render_markdown: RenderMarkdown,
    shell_lines: int,
) -> str:
    del source
    output = io.StringIO()
    for index, entry in enumerate(state.entries):
        if index:
            output.write('\n')
        if state.dropped_entries and index == state.omitted_at:
            row = _omitted_row(state.dropped_entries, state.dropped_failed)
            output.write(
                render_to_ansi(
                    lambda console: console.print(row, overflow='ellipsis', no_wrap=True),
                    width=width,
                    colors=colors,
                    height=24,
                )
            )
            output.write('\n')
        output.write(
            _render_expanded_entry(
                entry,
                width=width,
                colors=colors,
                render_markdown=render_markdown,
                shell_lines=shell_lines,
            )
        )
    if state.trailing_blank:
        output.write('\n')
    return output.getvalue()


def _release_renders(state: _ProcessState) -> None:
    for entry in state.entries:
        entry.rendered_cache = None


@dataclass
class _TrackedCall:
    """An in-flight or completed call paired with the state that renders it."""

    entry: _ToolEntry
    state: _ProcessState


class CompactTranscript:
    """Fold one turn's thinking, intermediate text, tools, and diffs into a bounded block Ctrl+O expands.

    In the live prompt (`PromptSurface`), the turn's process is a single `MarkdownBlock` that grows
    and folds in place, and re-renders for width, theme, and `Ctrl+O` toggles. Outside the live
    prompt (pipes, redirected output, `pax -p`), the summary prints once when `close()` finishes.
    """

    def __init__(
        self,
        console: Console,
        *,
        tool_arg_chars: int = 40,
        shell_lines: int = 20,
        measure_thinking: bool = True,
        clock: Callable[[], float] = time.monotonic,
        render_markdown: RenderMarkdown,
        max_expanded_chars: int = _MAX_EXPANDED_CHARS,
        max_entries: int = _MAX_ENTRIES,
        consume_background_handoff: Callable[[str], bool] | None = None,
    ) -> None:
        """Track compact process entries for `console`, timing thinking only when `measure_thinking` is true."""
        self.console = console
        self.tool_arg_chars = tool_arg_chars
        self.shell_lines = shell_lines
        self.measure_thinking = measure_thinking
        self.clock = clock
        self._render_markdown = render_markdown
        self._max_expanded_chars = max_expanded_chars
        self._max_entries = max_entries
        self._consume_background_handoff = consume_background_handoff
        self._state = _ProcessState()
        self._block: MarkdownBlock | None = None
        self._surface: PromptSurface | None = None
        self._thinking: _ThinkingEntry | None = None
        self._thinking_attached = False
        self._by_id: dict[str, _TrackedCall] = {}
        self._file_changes = FileChangeTracker()
        self._wrapped_run_codes: set[str] = set()
        self._failed_children: set[str] = set()

    @property
    def max_expanded_chars(self) -> int:
        """Per-block cap on retained expanded payloads."""
        return self._max_expanded_chars

    @property
    def has_entries(self) -> bool:
        """Whether the open turn has any attached process entries."""
        return bool(self._state.entries)

    def follow_console(self) -> None:
        """Detach from an earlier surface or materialize accumulated entries on a newly attached surface."""
        if self._surface is not None and self.console.file is not self._surface:
            active_thinking = self._thinking is not None
            self.break_block(trailing_blank=False)
            if active_thinking:
                self.start_thinking('')
        elif self._block is None and self.has_entries:
            self._touch()

    def start_thinking(self, content: str) -> None:
        """Begin a thinking step; defer appending until non-whitespace text arrives."""
        self.end_thinking()
        started = self.clock() if self.measure_thinking else None
        text = self._bound_text(self._state, content)
        entry = _ThinkingEntry(text=text, started_at=started)
        _update_thinking_preview(entry, content)
        self._thinking = entry
        self._thinking_attached = False
        if entry.preview_buf:
            self._add_entry(entry)
            self._thinking_attached = True
            self._touch()

    def feed_thinking(self, delta: str) -> None:
        """Append streamed thinking text to the open thinking step."""
        assert self._thinking is not None
        added = self._bound_text(self._state, delta)
        self._thinking.text += added
        preview_changed = _update_thinking_preview(self._thinking, delta)
        newly_attached = False
        if not self._thinking_attached:
            if not self._thinking.preview_buf:
                return
            self._add_entry(self._thinking)
            self._thinking_attached = True
            newly_attached = True
        expanded = self._block is not None and self._block.details
        if newly_attached or expanded or preview_changed:
            self._touch()

    def end_thinking(self) -> None:
        """Close the open thinking step and record its elapsed duration if timed."""
        entry = self._thinking
        if entry is None:
            return
        self._thinking = None
        attached = self._thinking_attached
        self._thinking_attached = False
        entry.done = True
        entry.rendered_cache = None
        if entry.started_at is not None:
            entry.duration = max(0.0, self.clock() - entry.started_at)
        if attached and self._block is not None:
            self._block.invalidate(extra_chars=self._state.charged_chars)

    def add_note(self, text: str) -> None:
        """Fold non-empty intermediate assistant text into the turn's process timeline."""
        if not text.strip():
            return
        self._add_entry(_NoteEntry(text=self._bound_text(self._state, text)))
        self._touch()

    def note_sandbox_parent(self, child_tool_call_id: str) -> None:
        """Hide the enclosing sandbox wrapper call so only its nested calls appear."""
        if parent := child_tool_call_id.rpartition('__')[0]:
            self._wrapped_run_codes.add(parent)
            if (tracked := self._by_id.get(parent)) is not None and not tracked.entry.done:
                self._by_id.pop(parent, None)
                entry = tracked.entry
                tracked.state.entries.remove(entry)
                tracked.state.overhead_chars = max(
                    0, tracked.state.overhead_chars - len(entry.preview) - len(entry.file_path)
                )
                self._touch_block(tracked.state)

    def add_tool_call(self, event: FunctionToolCallEvent) -> None:
        """Record a tool call unless a nested sandbox call already marked it as a wrapper."""
        part = event.part
        if part.tool_call_id in self._wrapped_run_codes:
            return
        self._record_call(part, is_mcp=isinstance(event, NativeMCPToolCallEvent))

    def add_tool_result(self, event: FunctionToolResultEvent) -> None:
        """Update a tool call's status, failure reason, or captured masked output."""
        call_id = event.part.tool_call_id
        tracked = self._by_id.get(call_id)
        if call_id in self._wrapped_run_codes and (tracked is None or tracked.entry.done):
            self._wrapped_run_codes.discard(call_id)
            self._finish_wrapped_run_code(event)
            return
        change = self._file_changes.discard(call_id)
        reason = tool_failure_reason(event, change=change)
        if tracked is None:
            if not reason:
                if self._consume_background_handoff is not None:
                    self._consume_background_handoff(call_id)
                return
            entry = _ToolEntry(
                tool_call_id=call_id,
                tool_name=event.part.tool_name,
                kind='tool',
                preview=_strip_provider_suffix(event.part.tool_name)[:_MAX_PREVIEW_CHARS],
                argument='',
            )
            self._add_entry(entry)
            tracked = _TrackedCall(entry=entry, state=self._state)
        self._apply_tool_result(tracked, event, reason=reason)

    def _finish_wrapped_run_code(self, event: FunctionToolResultEvent) -> None:
        call_id = event.part.tool_call_id
        had_failed_child = call_id in self._failed_children
        self._failed_children.discard(call_id)
        reason = tool_failure_reason(event)
        if reason and not had_failed_child:
            bounded_reason = reason[:_MAX_PREVIEW_CHARS]
            entry = _ToolEntry(
                tool_call_id=call_id,
                tool_name=event.part.tool_name,
                kind='tool',
                preview=_strip_provider_suffix(event.part.tool_name)[:_MAX_PREVIEW_CHARS],
                argument='',
                done=True,
                failed=True,
                failure_reason=bounded_reason,
            )
            self._state.overhead_chars += len(bounded_reason)
            self._add_entry(entry)
            self._touch()

    def _apply_tool_result(self, tracked: _TrackedCall, event: FunctionToolResultEvent, *, reason: str) -> None:
        entry = tracked.entry
        entry.rendered_cache = None
        if self._consume_background_handoff is not None and self._consume_background_handoff(event.part.tool_call_id):
            entry.backgrounded = True
            self._touch_block(tracked.state)
            if tracked.state is not self._state:
                self._by_id.pop(event.part.tool_call_id, None)
            return
        entry.done = True
        if entry.shell_pid is not None and isinstance(event.part.content, str):
            entry.shell_output = self._bound_text(
                tracked.state, command_output(event.part.content, pid=entry.shell_pid)
            )
        if reason:
            entry.failed = True
            entry.failure_reason = reason[:_MAX_PREVIEW_CHARS]
            tracked.state.overhead_chars += len(entry.failure_reason)
            if parent := event.part.tool_call_id.rpartition('__')[0]:
                self._failed_children.add(parent)
        elif isinstance(event, NativeToolResultEvent):
            entry.native_summary = event.part.model_response_str().strip().split('\n', 1)[0][:_MAX_PREVIEW_CHARS]
            tracked.state.overhead_chars += len(entry.native_summary)
        self._touch_block(tracked.state)
        if tracked.state is not self._state:
            self._by_id.pop(event.part.tool_call_id, None)

    def starts_action(self, event: CapabilityEvent) -> bool:
        """Whether `event` starts a visible process action that should fold provisional assistant text."""
        return isinstance(event, (CommandStartedEvent, FileEditedEvent, FileWrittenEvent))

    def handle_capability(self, event: CapabilityEvent) -> bool:
        """Capture shell status and file diffs for `Ctrl+O` without printing them inline."""
        match event:
            case CommandStartedEvent():
                self._shell_started(event)
            case CommandOutputEvent():
                pass
            case CommandFinishedEvent():
                self._shell_finished(event)
            case FileChangeRequestedEvent():
                self._file_changes.record(event)
                if event.operation in ('edit', 'write'):
                    tracked = self._ensure_file_entry(event.tool_call_id, op=event.operation, path=event.path)
                    self._touch_block(tracked.state)
            case FileEditedEvent():
                self._file_edited(event)
            case FileWrittenEvent():
                self._file_written(event)
            case _:
                return False
        return True

    def set_trailing_blank(self, trailing_blank: bool) -> None:
        """Control whether the open process block leaves a blank line below it."""
        if self._block is None or self._state.trailing_blank == trailing_blank:
            return
        self._state.trailing_blank = trailing_blank
        self._touch()

    def break_block(self, *, trailing_blank: bool = True) -> None:
        """Close the current visual block while keeping in-flight call correlation intact."""
        self.end_thinking()
        self._flush_visual(trailing_blank=trailing_blank)
        self._by_id = {
            call_id: tracked
            for call_id, tracked in self._by_id.items()
            if not tracked.entry.done and not tracked.entry.backgrounded
        }
        self._state = _ProcessState()
        self._block = None
        self._surface = None

    def close(self, *, trailing_blank: bool = True) -> None:
        """Finalize the open turn's process block and clear all per-turn state."""
        self.end_thinking()
        self._flush_visual(trailing_blank=trailing_blank)
        self._reset()

    def _flush_visual(self, *, trailing_blank: bool) -> None:
        if not self.has_entries:
            return
        self._state.trailing_blank = trailing_blank
        if self._block is not None:
            self._block.invalidate(extra_chars=self._state.charged_chars)
        elif self.console.is_terminal and isinstance(self.console.file, PromptSurface):
            self._touch()
        else:
            rendered = _render_collapsed(
                source='',
                width=self.console.width,
                state=self._state,
                colors=color_system(self.console),
                interactive=False,
            )
            self.console.file.write(rendered)
            self.console.file.flush()

    def _add_entry(self, entry: _Entry) -> None:
        if len(self._state.entries) >= self._max_entries:
            evict_index = HEAD_ROWS if self._max_entries > HEAD_ROWS else 0
            evicted = self._state.entries.pop(evict_index)
            self._state.omitted_at = evict_index
            self._state.dropped_entries += 1
            if isinstance(evicted, _ToolEntry):
                self._state.dropped_failed += int(evicted.failed)
                retained = (evicted.preview, evicted.file_path, evicted.failure_reason, evicted.native_summary)
                self._state.overhead_chars = max(0, self._state.overhead_chars - sum(map(len, retained)))
                if evicted.tool_call_id is not None:
                    self._by_id.pop(evicted.tool_call_id, None)
        self._state.entries.append(entry)
        if isinstance(entry, _ToolEntry):
            self._state.overhead_chars += len(entry.preview) + len(entry.file_path)

    def _track(self, entry: _ToolEntry) -> _TrackedCall:
        self._add_entry(entry)
        self._touch()
        tracked = _TrackedCall(entry=entry, state=self._state)
        if entry.tool_call_id is not None:
            self._by_id[entry.tool_call_id] = tracked
        return tracked

    def _record_call(self, part: ToolCallPart, *, is_mcp: bool = False) -> _TrackedCall:
        kind, preview, argument = _classify_tool(part, arg_chars=self.tool_arg_chars, is_mcp=is_mcp)
        entry = _ToolEntry(
            tool_call_id=part.tool_call_id,
            tool_name=part.tool_name,
            kind=kind,
            preview=preview[:_MAX_PREVIEW_CHARS],
            argument=self._bound_text(self._state, argument),
        )
        return self._track(entry)

    def _shell_started(self, event: CommandStartedEvent) -> None:
        call_id = event.tool_call_id
        preview = _first_line(event.command)[:_MAX_PREVIEW_CHARS]
        if call_id is not None and call_id in self._by_id:
            tracked = self._by_id[call_id]
            entry = tracked.entry
            tracked.state.overhead_chars = max(0, tracked.state.overhead_chars - len(entry.preview))
            entry.kind = 'shell'
            entry.preview = preview
            entry.argument = self._bound_text(tracked.state, event.command)
            entry.shell_pid = event.pid
            entry.rendered_cache = None
            tracked.state.overhead_chars += len(preview)
            self._touch_block(tracked.state)
            return
        entry = _ToolEntry(
            tool_call_id=call_id,
            tool_name='shell',
            kind='shell',
            preview=preview,
            argument=self._bound_text(self._state, event.command),
            shell_pid=event.pid,
        )
        self._track(entry)

    def _shell_finished(self, event: CommandFinishedEvent) -> None:
        tracked = (
            self._by_id.get(event.tool_call_id) if event.tool_call_id is not None else self._latest_shell(pid=event.pid)
        )
        if tracked is None:
            return
        entry = tracked.entry
        entry.done = True
        entry.rendered_cache = None
        entry.shell_finished = True
        entry.shell_exit_code = event.exit_code
        entry.shell_pid = event.pid
        entry.shell_line_count = event.line_count or 0
        entry.shell_truncated = event.truncated
        entry.shell_output_path = event.output_path
        if event.exit_code not in (None, 0):
            entry.failed = True
            if event.tool_call_id and (parent := event.tool_call_id.rpartition('__')[0]):
                self._failed_children.add(parent)
        self._touch_block(tracked.state)

    def _file_edited(self, event: FileEditedEvent) -> None:
        tracked = self._ensure_file_entry(event.tool_call_id, op='edit', path=event.path)
        diff = self._bound_text(tracked.state, event.diff)
        tracked.entry.done = True
        tracked.entry.diff = diff
        tracked.entry.diff_truncated = event.truncated or len(diff) < len(event.diff)
        tracked.entry.rendered_cache = None
        self._touch_block(tracked.state)

    def _file_written(self, event: FileWrittenEvent) -> None:
        tracked = self._ensure_file_entry(event.tool_call_id, op='write', path=event.path)
        tracked.entry.done = True
        if (request := self._file_changes.take_write(event)) is not None:
            diff = self._bound_text(tracked.state, request.diff)
            tracked.entry.diff = diff
            tracked.entry.diff_truncated = request.truncated or len(diff) < len(request.diff)
        tracked.entry.rendered_cache = None
        self._touch_block(tracked.state)

    def _ensure_file_entry(self, call_id: str | None, *, op: Literal['edit', 'write'], path: str) -> _TrackedCall:
        preview = _basename(path)[:_MAX_PREVIEW_CHARS]
        file_path = path[:_MAX_PATH_CHARS]
        if call_id is not None and call_id in self._by_id:
            tracked = self._by_id[call_id]
            entry = tracked.entry
            if entry.kind != 'file_change' or entry.file_path != file_path or entry.file_op != op:
                tracked.state.overhead_chars = max(
                    0, tracked.state.overhead_chars - len(entry.preview) - len(entry.file_path)
                )
                entry.kind = 'file_change'
                entry.file_op = op
                entry.preview = preview
                entry.file_path = file_path
                entry.argument = self._bound_text(tracked.state, path)
                entry.rendered_cache = None
                tracked.state.overhead_chars += len(preview) + len(file_path)
            return tracked
        if call_id is None:
            for existing in reversed(self._state.entries):
                if (
                    isinstance(existing, _ToolEntry)
                    and existing.tool_call_id is None
                    and existing.kind == 'file_change'
                    and existing.file_path == file_path
                    and existing.file_op == op
                    and not existing.done
                ):
                    return _TrackedCall(entry=existing, state=self._state)
        entry = _ToolEntry(
            tool_call_id=call_id,
            tool_name='write_file' if op == 'write' else 'edit_file',
            kind='file_change',
            file_op=op,
            preview=preview,
            argument=self._bound_text(self._state, path),
            file_path=file_path,
        )
        return self._track(entry)

    def _latest_shell(self, *, pid: int) -> _TrackedCall | None:
        for entry in reversed(self._state.entries):
            if isinstance(entry, _ToolEntry) and entry.kind == 'shell' and entry.shell_pid == pid:
                return _TrackedCall(entry=entry, state=self._state)
        return None

    def _bound_text(self, state: _ProcessState, text: str) -> str:
        remaining = max(0, self._max_expanded_chars - state.retained_chars)
        kept = text[:remaining]
        state.retained_chars += len(kept)
        return kept

    def _touch(self) -> None:
        surface = self.console.file
        if not (self.console.is_terminal and isinstance(surface, PromptSurface)):
            return
        if surface is not self._surface:
            self._block = None
            self._surface = surface
        if self._block is None:
            colors = color_system(self.console)
            state = self._state
            self._block = surface.markdown(
                render=partial(_render_collapsed, state=state, colors=colors, interactive=True),
                width=self.console.width,
                expanded=partial(
                    _render_expanded,
                    state=state,
                    colors=colors,
                    render_markdown=self._render_markdown,
                    shell_lines=self.shell_lines,
                ),
            )
            state.block = self._block
            self._block.released = partial(_release_renders, state)
            # Mark non-empty once so `TranscriptBuffer.printed_details()` detects expandable blocks.
            self._block.extend('\n')
        self._block.invalidate(extra_chars=self._state.charged_chars)

    def _touch_block(self, state: _ProcessState) -> None:
        if state.block is not None:
            state.block.invalidate(extra_chars=state.charged_chars)
        elif state is self._state and self.has_entries:
            self._touch()

    def _reset(self) -> None:
        self._state = _ProcessState()
        self._block = None
        self._surface = None
        self._thinking = None
        self._thinking_attached = False
        self._by_id.clear()
        self._file_changes.clear()
        self._wrapped_run_codes.clear()
        self._failed_children.clear()

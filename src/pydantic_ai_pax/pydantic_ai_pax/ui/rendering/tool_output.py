"""Render typed capability events.

The one model-facing tool result read here is the `shell` output that Ctrl+O shows, split from its
handles by the harness, which writes them.
"""

import io
import json
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Literal

from pydantic import BaseModel
from rich.ansi import AnsiDecoder
from rich.console import Console, Group
from rich.text import Text

from pydantic_ai import AgentStreamEvent, FunctionToolCallEvent, FunctionToolResultEvent, ToolCallPart
from pydantic_ai.messages import TextContent, UserContent
from pydantic_ai_harness.background_tools import BackgroundToolResultPart
from pydantic_ai_harness.file_system import FileChangeRequestedEvent, FileEditedEvent, FileWrittenEvent
from pydantic_ai_harness.shell import CommandFinishedEvent, CommandOutputEvent, CommandStartedEvent
from pydantic_ai_harness.shell._persistent import command_output
from pydantic_ai_pax.config import ToolCallDisplay
from pydantic_ai_pax.ui.prompt.prompt_surface import PromptSurface
from pydantic_ai_pax.ui.prompt.prompt_transcript import JOINERS_AND_MARKS, MarkdownBlock
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.command_syntax import highlight_command
from pydantic_ai_pax.ui.rendering.duration import format_duration
from pydantic_ai_pax.ui.rendering.native_tool_calls import NativeToolResultEvent

BACKGROUND_HANDOFF_TEXT = 'moved to background · /tasks to inspect'
"""Transcript result row shown when Ctrl+B moves a running tool call to the background."""

BackgroundOutcome = Literal['ok', 'failed', 'cancelled', 'error']

_BACKGROUND_OUTCOME_LABELS: dict[BackgroundOutcome, tuple[str, str]] = {
    'ok': ('finished in background', theme.SUCCESS),
    'cancelled': ('cancelled in background', theme.WARNING),
    'failed': ('failed in background', theme.ERROR),
    'error': ('error in background', theme.ERROR),
}


@dataclass(frozen=True, kw_only=True)
class BackgroundCompletionInfo:
    """Display metadata for one finished backgrounded tool call."""

    tool_name: str
    preview: str = ''
    outcome: BackgroundOutcome = 'ok'
    elapsed: float | None = None


BackgroundCompletionLookup = Callable[[str], BackgroundCompletionInfo | None]
"""Consumes display metadata for a delivered `BackgroundToolResultPart` by `EnqueuedMessagesEvent.enqueue_id`."""


def _background_output_text(content: str | Sequence[UserContent]) -> str:
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, TextContent):
            parts.append(item.content)
    return '\n'.join(parts)


ColorSystemName = Literal['standard', '256', 'truecolor', 'windows']


def color_system(console: Console) -> ColorSystemName | None:
    """The colour system `console` renders with; `None` when it renders no colour."""
    name = console.color_system
    return name if name in ('standard', '256', 'truecolor', 'windows') else None


def render_to_ansi(
    draw: Callable[[Console], object], *, width: int, colors: ColorSystemName | None, height: int | None = None
) -> str:
    """What `draw` prints to an off-screen terminal console at `width`, in `colors`."""
    output = io.StringIO()
    draw(Console(file=output, force_terminal=True, color_system=colors, width=width, height=height))
    return output.getvalue()


def escaped_char(char: str) -> str:
    r"""`char` as the escape Python would write: `\xNN` up to U+00FF, `\uNNNN` up to U+FFFF, else `\UNNNNNNNN`.

    Always the full width, so U+202E reads as `\u202e` rather than the escape `\x20` followed by the text `2e`.
    """
    code = ord(char)
    return f'\\x{code:02x}' if code <= 0xFF else f'\\u{code:04x}' if code <= 0xFFFF else f'\\U{code:08x}'


_PREPENDED_MARKS = ''.join(map(chr, (*range(0x600, 0x606), 0x6DD, 0x70F, 0x890, 0x891, 0x8E2, 0x110BD, 0x110CD)))
"""The format characters Unicode calls prepended concatenation marks, such as the Arabic number sign."""

_KEPT_SEQUENCES = re.compile(
    '(\r\n|'
    + '|'.join(
        '\N{WAVING BLACK FLAG}' + ''.join(chr(0xE0000 + ord(letter)) for letter in region) + '\N{CANCEL TAG}'
        for region in ('gbeng', 'gbsct', 'gbwls')
    )
    + ')'
)
"""What `escape_unprintable` leaves whole: a CRLF line break, and the England, Scotland, and Wales flags."""


def escape_unprintable(text: str) -> str:
    """Show the control, format, and line or paragraph separator characters in `text` as escapes.

    LF and CRLF line breaks, tabs, `JOINERS_AND_MARKS`, the prepended concatenation marks, and the three
    subdivision flags stay. Unlike `terminal_text`, spaces such as the no-break space stay too.
    """
    kept = '\n\t' + JOINERS_AND_MARKS + _PREPENDED_MARKS
    return ''.join(
        part
        if index % 2
        else ''.join(
            escaped_char(char) if char not in kept and unicodedata.category(char) in ('Cc', 'Cf', 'Zl', 'Zp') else char
            for char in part
        )
        for index, part in enumerate(_KEPT_SEQUENCES.split(text))
    )


def terminal_text(text: str, *, keep: str = '\n\t') -> str:
    """Make untrusted control characters inert before terminal rendering, except those in `keep`."""
    return ''.join(char if char.isprintable() or char in keep else escaped_char(char) for char in text)


PROSE = '\n\t' + JOINERS_AND_MARKS
"""What `terminal_text` keeps in prose: answers and prompts show emoji sequences and joined or mixed-direction text."""

PREVIEW_CHARS = 200


def one_line(text: str) -> str:
    """`text` made terminal-safe on one line, cut to `PREVIEW_CHARS`."""
    line = ' '.join(terminal_text(text[: PREVIEW_CHARS * 4]).split())
    return line if len(line) <= PREVIEW_CHARS else f'{line[: PREVIEW_CHARS - 3]}...'


def terminal_plain_text(text: str) -> str:
    """Escape terminal controls without changing Unicode spacing or emoji in plain text.

    Windows line breaks are folded to plain ones first.
    """
    return re.sub(r'[\x00-\x1f\x7f-\x9f]+', lambda match: terminal_text(match[0]), text.replace('\r\n', '\n'))


def tool_header(*, name: str, argument: str | Text = '') -> Group:
    """Highlight the tool name, leaving its marker and a plain-string argument muted, on one row.

    A `Text` argument is appended as-is, so it must already be styled and terminal-safe. Line
    breaks in a string are escaped, so model-supplied text cannot add a forged transcript row. The
    `Group` keeps the row unwrapped: `Console.print` copies a bare `Text` without its `no_wrap`.
    """
    text = Text('● ', style=theme.color(theme.MUTED), overflow='ellipsis', no_wrap=True)
    text.append(terminal_text(name, keep=''), style=theme.color(theme.ACCENT))
    if isinstance(argument, Text):
        if argument:
            text.append(' ')
            text.append_text(argument)
    elif argument:
        text.append(f' {terminal_text(argument, keep="")}', style=theme.color(theme.MUTED))
    return Group(text)


def print_tool_header(console: Console, *, name: str, argument: str | Text = '') -> None:
    """Print `tool_header` and the blank line that separates it from what follows."""
    console.print(tool_header(name=name, argument=argument))
    console.print()


SHELL_COMMAND_ROWS = 10
"""Most terminal rows a shell command header may take before the rest is summarized."""


def print_shell_header(console: Console, command: str) -> None:
    """Wrap the whole command under a hanging indent, so long one-liners and scripts stay readable.

    The command is highlighted as Bash, with embedded code in its own language. Rows beyond
    `SHELL_COMMAND_ROWS` are replaced by a count; the model-facing command is unchanged. No blank
    line follows, so the command's result row can sit under it. In the live prompt the header is its
    own transcript item, so a new width or theme renders it again.
    """
    if not command.strip():
        console.print(tool_header(name='shell'))
        return
    surface = console.file
    if console.is_terminal and isinstance(surface, PromptSurface):
        render = partial(_shell_header_ansi, colors=color_system(console))
        block = surface.markdown(render=render, width=console.width)
        block.extend(command)
        block.write(render(source=command, width=console.width))
        return
    _print_shell_header(console, command)


def _shell_header_ansi(*, source: str, width: int, colors: ColorSystemName | None) -> str:
    """Style on a console of our own, for a width or theme the header was not printed at.

    `colors` must be the stream console's colour system; see `render_markdown`.
    """
    return render_to_ansi(lambda console: _print_shell_header(console, source), width=width, colors=colors)


def _print_shell_header(console: Console, command: str) -> None:
    muted = theme.color(theme.MUTED)
    # Spans, not a base style, so the command's unstyled names keep the terminal foreground.
    head = Text.assemble(('● ', muted), ('shell ', theme.color(theme.ACCENT)))
    indent = Text(' ' * head.cell_len)
    width = max(console.width - head.cell_len, 1)
    # Escape control characters before highlighting, so no style can carry them to the terminal.
    command = terminal_text(command.strip('\n'))
    # Each line takes a row or more, and each row `width` cells or fewer, so lex no further than the
    # shown rows reach. One row of slack keeps the last shown word whole.
    shown = len('\n'.join(command.split('\n')[:SHELL_COMMAND_ROWS]))
    end = min(shown, (SHELL_COMMAND_ROWS + 1) * width)
    rows = highlight_command(command, end=end).wrap(console, width, overflow='fold')
    total = len(Text(command).wrap(console, width, overflow='fold'))
    for index, row in enumerate(rows[:SHELL_COMMAND_ROWS]):
        row.rstrip()
        console.print((head if index == 0 else indent) + row, overflow='ellipsis', no_wrap=True)
    if total > SHELL_COMMAND_ROWS:
        console.print(indent + Text(f'… +{total - SHELL_COMMAND_ROWS} lines', style=muted), no_wrap=True)


def tool_arguments_text(arguments: Mapping[str, object], *, max_chars: int) -> Text:
    """Show arguments as one-line `name=value` pairs, clipping each value to `max_chars`.

    Values are compact JSON, so strings are quoted and newlines stay escaped. Zero hides arguments.
    """
    text = Text()
    if max_chars <= 0:
        return text
    for name, value in arguments.items():
        rendered = json.dumps(value, ensure_ascii=False, separators=(',', ':'), default=str)
        if len(rendered) > max_chars:
            rendered = rendered[: max_chars - 1] + '…'
        if text:
            text.append(' ')
        text.append(terminal_text(name, keep=''), style=theme.color(theme.ACCENT))
        text.append(f'={terminal_text(rendered, keep="")}', style=theme.color(theme.MUTED))
    return text


_SGR = re.compile(r'(\x1b\[[0-9;]*m)')


def strip_sgr(text: str) -> str:
    """Remove ANSI SGR colour and style sequences from `text`."""
    return _SGR.sub('', text)


def shell_text(text: str, decoder: AnsiDecoder) -> Text:
    """Decode SGR styles only; keep other terminal controls inert."""
    parts = _SGR.split(text)
    safe = ''.join(part if index % 2 else terminal_text(part) for index, part in enumerate(parts))
    return decoder.decode_line(safe)


def print_expanded_shell(console: Console, output: str, *, limit: int | None = None) -> None:
    """Print shell `output` indented under its row, then how many lines past `limit` were left out."""
    lines = output.removesuffix('\n').split('\n')
    decoder = AnsiDecoder()
    muted = theme.color(theme.MUTED)
    for line in lines[:limit]:
        # Printed whole: the transcript wraps it, so a wrapped URL still opens in full.
        console.print(
            Text('    ') + shell_text(line.removesuffix('\r'), decoder),
            style=muted,
            no_wrap=True,
            overflow='ignore',
            crop=False,
        )
    if limit is not None and len(lines) > limit:
        console.print(Text(f'    … +{len(lines) - limit} more lines', style=muted), no_wrap=True)


EXPAND_HINT = 'ctrl+o to expand'
"""Ends a live result row whose output Ctrl+O can show."""


def draw_result_row(
    console: Console, *, text: str, role: str, label: str = '', log: str | None = None, hint: bool = False
) -> None:
    """Print a result row at `console`'s width, naming the call `label` last when it is not under its header.

    `role` is resolved when the row is drawn, so a row drawn again after a theme change takes its colours.
    """
    muted = theme.color(theme.MUTED)
    row = Text('  ⎿ ', style=muted)
    row.append(terminal_text(text, keep=''), style=theme.color(role))
    if label:
        row.append(f' · {terminal_text(label, keep="")}', style=muted)
    if hint and row.cell_len + len(EXPAND_HINT) + 3 <= console.width:
        row.append(f' · {EXPAND_HINT}', style=muted)
    if log is None:
        console.print(row, overflow='ellipsis', no_wrap=True)
    else:
        row.truncate(console.width, overflow='ellipsis')
        # The path wraps rather than clips, so it stays usable.
        console.print(row + Text(f' · log {terminal_text(log, keep="")}', style=muted))


def tool_failure_reason(event: FunctionToolResultEvent, *, change: FileChangeRequestedEvent | None = None) -> str:
    """One-line reason a tool call failed, was retried, or had its file change refused; empty on success."""
    if event.part.outcome != 'success':
        if event.part.retry is not None and event.part.retry.cause == 'validation_error':
            # Its reason is a dump of validation errors, not a sentence.
            return 'invalid arguments'
        lines = event.part.model_response_str(wrap_if_error=False).strip().splitlines()
        return lines[0] if lines else event.part.outcome
    # A refused file change still succeeds, telling the model why nothing changed.
    if not (change and change.cancelled):
        return ''
    refusal = (change.cancel_reason or '').strip().split('\n', 1)[0]
    return f'refused: {refusal or "not approved"}'


def print_diff(console: Console, diff: str, *, truncated: bool) -> None:
    """Print a file diff with syntax highlighting on terminals, plus a truncation note if clipped."""
    safe_diff = terminal_text(diff).rstrip('\n')
    if safe_diff:
        if console.is_terminal:
            # Termflow drops file and hunk headers, so a diff of headers only renders no rows.
            if rendered := theme.diff_renderer(width=console.width).render(safe_diff):
                console.file.write(rendered + '\n')
                console.file.flush()
        else:
            console.print(safe_diff, markup=False, highlight=False)
    if truncated:
        console.print('Diff truncated.', style=theme.color(theme.MUTED))


def _row_ansi(
    *, source: str, width: int, draw: Callable[..., None], colors: ColorSystemName | None, expanded: bool
) -> str:
    """A live result row at `width`, with a hint when `source` has output, or `expanded` with that output under it.

    `colors` must be the stream console's colour system; see `render_markdown`.
    """

    def draw_row(console: Console) -> None:
        draw(console, hint=not expanded and bool(source))
        if expanded and source:
            print_expanded_shell(console, source)

    return render_to_ansi(draw_row, width=width, colors=colors)


class DisplayArgs(BaseModel):
    """Optional display fields for file and shell tools."""

    path: str | None = None
    command: str | None = None
    offset: int = 1
    limit: int | None = None
    glob: str | None = None
    recursive: bool = True


def inspection_argument(part: ToolCallPart) -> str | None:
    """What a `read_file` or `list_files` call reads or lists, with only the arguments the model set.

    `None` for another tool, or for arguments that do not validate.
    """
    if part.tool_name not in ('read_file', 'list_files'):
        return None
    try:
        args = DisplayArgs.model_validate_json(part.args_as_json_str())
    except ValueError:
        return None
    if part.tool_name == 'read_file':
        if args.path is None:
            return None
        details = ''
        if args.limit is not None:
            # The default read limit is 2000 lines, whatever the model asks for.
            details = f' lines {args.offset}-{args.offset + min(args.limit, 2000) - 1}'
        elif args.offset > 1:
            details = f' from line {args.offset}'
        return args.path + details
    first = None if args.limit is None else f'first {args.limit}'
    parts = (args.path or '.', args.glob, None if args.recursive else 'not recursive', first)
    return ' '.join(part for part in parts if part)


_HEADED_TOOLS = ('shell', 'write_file', 'edit_file')
"""Tools whose header `render_call` prints before their events arrive."""
_MAX_PREVIEW_LINE = 4_096
"""Most of an unfinished preview line kept; its row shows only a terminal's width of it."""


@dataclass
class ShellLineBuffer:
    """Incremental newline and carriage-return splitter shared by live shell previews and activity tails."""

    pending: str = ''
    carriage_return: bool = False
    cut: bool = False
    """Whether a line exceeded the line length cap and lost its end."""

    def _append_char(self, char: str, *, max_line: int, on_overwrite: Callable[[str], object] | None) -> None:
        if self.carriage_return:
            if on_overwrite is not None:
                on_overwrite(self.pending)
            self.pending = ''
            self.carriage_return = False
        if len(self.pending) < max_line:
            self.pending += char
        else:
            self.cut = True

    def feed(
        self,
        text: str,
        *,
        max_line: int,
        on_line: Callable[[str], bool | None],
        on_overwrite: Callable[[str], object] | None = None,
    ) -> None:
        """Split `text` on newlines and carriage returns, invoking `on_line(line)` until it returns `False`."""
        for char in text:
            if char == '\r':
                self.carriage_return = True
                continue
            if char != '\n':
                self._append_char(char, max_line=max_line, on_overwrite=on_overwrite)
                continue
            line = self.pending
            self.pending = ''
            self.carriage_return = False
            if on_line(line) is False:
                break


@dataclass
class ShellPreview(ShellLineBuffer):
    """Count displayed logical lines across output chunks."""

    completed_lines: int = 0
    decoder: AnsiDecoder = field(default_factory=AnsiDecoder)

    @property
    def shown(self) -> int:
        """Include a displayed unterminated line."""
        return self.completed_lines


class FileChangeTracker:
    """Correlate `FileChangeRequestedEvent` proposals with `FileWrittenEvent` and tool results."""

    def __init__(self) -> None:
        self._changes: dict[str | None, FileChangeRequestedEvent] = {}
        self._writes: dict[tuple[str | None, str, str], FileChangeRequestedEvent] = {}

    def record(self, event: FileChangeRequestedEvent) -> None:
        """Remember a proposed file edit or write until its result or write event arrives."""
        self._changes[event.tool_call_id] = event
        if event.operation == 'write':
            self._writes[event.tool_call_id, event.root_dir, event.path] = event

    def take_write(self, event: FileWrittenEvent) -> FileChangeRequestedEvent | None:
        """Return and remove the uncancelled write proposal for `event`, if one was recorded."""
        request = self._writes.pop((event.tool_call_id, event.root_dir, event.path), None)
        return request if request is not None and not request.cancelled else None

    def change(self, tool_call_id: str | None) -> FileChangeRequestedEvent | None:
        """Return the latest recorded change proposal for `tool_call_id`, if any."""
        return self._changes.get(tool_call_id)

    def discard(self, tool_call_id: str | None) -> FileChangeRequestedEvent | None:
        """Remove and return any pending proposals for `tool_call_id` after its tool result."""
        self._writes = {key: value for key, value in self._writes.items() if key[0] != tool_call_id}
        return self._changes.pop(tool_call_id, None)

    def clear(self) -> None:
        """Release all pending proposals when a turn finishes or aborts."""
        self._writes.clear()
        self._changes.clear()


class ToolOutput:
    """Present bounded shell chunks, Termflow-highlighted file diffs, and one result row per command or failure.

    A header's separating blank line is owed rather than printed, so a result row can sit right under
    it; `separate` pays it before anything else prints. A row that lands under another call's header
    names its own call.
    """

    def __init__(
        self,
        console: Console,
        *,
        shell_lines: int = 20,
        show_output: bool = False,
        tool_calls: ToolCallDisplay = 'detailed',
    ) -> None:
        """Use the conversation's output stream, not global stdout.

        A `grouped` tool-call style counts shell calls, so it shows no shell header, output, or result row.
        """
        self.console = console
        self.shell_lines = shell_lines
        self.show_output = show_output and tool_calls == 'detailed'
        self.tool_calls = tool_calls
        self._shells: dict[str | None, ShellPreview] = {}
        self._headers: set[tuple[str | None, str]] = set()
        self._file_changes = FileChangeTracker()
        self._labels: dict[str | None, str] = {}
        """What each shown call's header said, for a row that does not land under it."""
        self._owed: str | None = None
        """The call whose header still owes its blank line."""
        self._blank_owed = False
        self._outputs: dict[str | None, tuple[MarkdownBlock, int]] = {}
        """Live rows of finished commands, and their PIDs, waiting for the output their tool result brings."""

    def separate(self) -> None:
        """Print the blank line a header still owes, before other output follows it."""
        if self._blank_owed:
            self.console.print()
        self._blank_owed = False
        self._owed = None

    def header(self, tool_call_id: str | None, *, name: str, argument: str | Text = '') -> None:
        """Print a tool's header, owing the blank line that separates it from what follows."""
        self.separate()
        if name == 'shell' and isinstance(argument, str):
            print_shell_header(self.console, argument)
            label = argument.strip().split('\n', 1)[0]
        else:
            self.console.print(tool_header(name=name, argument=argument))
            label = f'{name} {argument.plain if isinstance(argument, Text) else argument}'.rstrip()
        self._labels[tool_call_id] = label
        self._owed = tool_call_id
        self._blank_owed = True

    def _row(
        self,
        tool_call_id: str | None,
        text: str,
        *,
        role: str,
        log: str | None = None,
        name: str = '',
        expandable: bool = False,
    ) -> MarkdownBlock | None:
        """Print one result row under the call's header, naming the call last when another header is in between.

        `name` stands in for a call whose header this renderer did not print. An `expandable` row in the live
        prompt is returned as a transcript block, for the output Ctrl+O shows under it.
        """
        under_header = self._blank_owed and tool_call_id is not None and self._owed == tool_call_id
        if not under_header:
            self.separate()
        label = '' if under_header else self._labels.get(tool_call_id, name)
        draw = partial(draw_result_row, text=text, role=role, label=label, log=log)
        self._blank_owed = False
        self._owed = None
        surface = self.console.file
        if not (expandable and self.console.is_terminal and isinstance(surface, PromptSurface)):
            draw(self.console, hint=False)
            return None
        colors = color_system(self.console)
        collapsed = partial(_row_ansi, draw=draw, colors=colors, expanded=False)
        expanded = partial(_row_ansi, draw=draw, colors=colors, expanded=True)
        block = surface.markdown(render=collapsed, width=self.console.width, expanded=expanded)
        # Written without its source, so a row whose output is dropped over the transcript budget shows no hint.
        block.write(collapsed(source='', width=self.console.width))
        return block

    def prints_diff(self, event: AgentStreamEvent) -> bool:
        """Whether `event` is a file's diff, or a call to a tool that prints one, in every tool-call style."""
        if isinstance(event, FunctionToolCallEvent):
            return event.part.tool_name in ('write_file', 'edit_file')
        return isinstance(event, FileWrittenEvent)

    def render_call(self, event: FunctionToolCallEvent) -> bool:
        """Show arguments once, before execution, including for failed calls."""
        name = event.part.tool_name
        if name in ('read_file', 'list_files'):
            inspected = inspection_argument(event.part)
            if inspected is None:
                return False
            self.header(event.part.tool_call_id, name=name, argument=inspected)
            return True
        if name not in _HEADED_TOOLS:
            return False
        try:
            args = DisplayArgs.model_validate_json(event.part.args_as_json_str())
        except ValueError:
            return False
        argument = args.command if name == 'shell' else args.path
        if argument is None:
            return False
        self.header(event.part.tool_call_id, name=name, argument=argument)
        self._headers.add((event.part.tool_call_id, name))
        return True

    def name_call(self, tool_call_id: str, label: str) -> None:
        """Name a call whose header was not printed, for a result row that lands under other output."""
        self._labels[tool_call_id] = label

    def render_background_handoff(self, tool_call_id: str, *, name: str) -> None:
        """Print the background-handoff result row for a call moved to the background with Ctrl+B."""
        self._outputs.pop(tool_call_id, None)
        self._shells.pop(tool_call_id, None)
        self._row(tool_call_id, BACKGROUND_HANDOFF_TEXT, role=theme.MUTED, name=name)
        self.console.print()

    def render_result(self, event: FunctionToolResultEvent) -> None:
        """Mark a call that failed, was refused, was interrupted, or has to be retried."""
        reason = tool_failure_reason(event, change=self._file_changes.change(event.part.tool_call_id))
        pending = self._outputs.pop(event.part.tool_call_id, None)
        if pending is not None and isinstance(event.part.content, str):
            block, pid = pending
            # The model's copy has secrets masked; its handles are left out, since the row already gives them.
            block.extend(command_output(event.part.content, pid=pid))
        if reason:
            self._row(event.part.tool_call_id, reason, role=theme.ERROR, name=event.part.tool_name)
            self.console.print()
        elif isinstance(event, NativeToolResultEvent):
            summary = event.part.model_response_str().strip().split('\n', 1)[0]
            self._row(event.part.tool_call_id, summary, role=theme.MUTED, name=event.part.tool_name)
            self.console.print()

    def render_background_completion(
        self, part: BackgroundToolResultPart, info: BackgroundCompletionInfo | None = None
    ) -> None:
        """Print a transcript row for a settled background tool call, with expandable Ctrl+O output."""
        tool_name = info.tool_name if info is not None else part.tool_name
        preview = info.preview if info is not None else ''
        outcome: BackgroundOutcome = (
            'failed'
            if part.outcome == 'denied'
            else (info.outcome if info is not None else ('failed' if part.outcome == 'failed' else 'ok'))
        )
        label, role = _BACKGROUND_OUTCOME_LABELS[outcome]
        parts = [label]
        if info is not None and info.elapsed is not None:
            parts.append(format_duration(info.elapsed))
        output = _background_output_text(part.content)
        call_key = f'bg:{part.tool_call_id}'
        self.header(call_key, name=tool_name, argument=preview)
        block = self._row(call_key, ' · '.join(parts), role=role, expandable=bool(output.strip()))
        if block is not None and output.strip():
            block.extend(output)
        self._labels.pop(call_key, None)
        self.console.print()

    def _shell_chunk(self, event: CommandOutputEvent) -> None:
        preview = self._shells.setdefault(event.tool_call_id, ShellPreview())
        if preview.completed_lines >= self.shell_lines:
            return

        def emit(line: str) -> bool:
            self._shell_line(event.tool_call_id, preview, line)
            return preview.completed_lines < self.shell_lines

        preview.feed(
            event.text,
            max_line=_MAX_PREVIEW_LINE,
            on_line=emit,
            on_overwrite=lambda previous: shell_text(previous, preview.decoder),
        )

    def _shell_line(self, tool_call_id: str | None, preview: ShellPreview, raw_line: str | None = None) -> None:
        if not (self._blank_owed and self._owed == tool_call_id):
            # Output under another call's header starts its own block.
            self.separate()
        line = shell_text(preview.pending if raw_line is None else raw_line, preview.decoder)
        preview.cut = preview.cut or line.cell_len > self.console.width
        self.console.print(
            line,
            style=theme.color(theme.MUTED),
            markup=False,
            highlight=False,
            overflow='ellipsis',
            no_wrap=True,
        )
        preview.pending = ''
        preview.completed_lines += 1

    def _shell_finished(self, event: CommandFinishedEvent) -> None:
        """One row: the exit status and line count, and the log when output was cut or keeps coming.

        Without `show_output` no output is shown.
        """
        preview = self._shells.pop(event.tool_call_id, ShellPreview())
        if preview.pending and preview.completed_lines < self.shell_lines:
            self._shell_line(event.tool_call_id, preview)
        failed = event.exit_code not in (None, 0)
        parts = [f'exit {event.exit_code}' if event.exit_code is not None else 'running in background']
        if event.line_count:
            lines = f'{event.line_count} line{"s" if event.line_count != 1 else ""}'
            if self.show_output and preview.shown < event.line_count:
                lines += f', {preview.shown} shown'
            parts.append(lines)
        clipped = self.show_output and (preview.cut or preview.shown < (event.line_count or 0))
        log = event.output_path if event.truncated or event.exit_code is None or clipped else None
        # A background command has no output yet, and a full preview needs no second copy.
        hidden = event.exit_code is not None and (not self.show_output or clipped or event.truncated)
        role = theme.ERROR if failed else theme.MUTED
        block = self._row(event.tool_call_id, ' · '.join(parts), role=role, log=log, expandable=hidden)
        if block is not None:
            self._outputs[event.tool_call_id] = (block, event.pid)
        self.console.print()

    def _diff(self, diff: str, *, truncated: bool) -> None:
        self.separate()
        # Neither form ends in a newline, so the blank line printed below is a row of its own.
        print_diff(self.console, diff, truncated=truncated)
        self.console.print()

    def abort(self) -> None:
        """Release pending events when a run ends without tool results."""
        self._file_changes.clear()
        self._headers.clear()
        self._shells.clear()
        self._labels.clear()
        self._outputs.clear()

    def discard_call(self, tool_call_id: str) -> None:
        """Release proposed diffs and the header state after a tool result, including refusals and retries."""
        self._file_changes.discard(tool_call_id)
        self._labels.pop(tool_call_id, None)
        self._headers -= {(tool_call_id, name) for name in _HEADED_TOOLS}

    def render(self, event: AgentStreamEvent) -> bool:
        """Return whether this event belongs to the specialized tool display."""
        match event:
            case CommandStartedEvent():
                self._shell_started(event)
            case CommandOutputEvent():
                if self.show_output:
                    self._shell_chunk(event)
            case CommandFinishedEvent():
                if self.tool_calls == 'detailed':
                    self._shell_finished(event)
                else:
                    self._shells.pop(event.tool_call_id, None)
            case FileChangeRequestedEvent():
                self._file_changes.record(event)
            case FileEditedEvent():
                self._file_edited(event)
            case FileWrittenEvent():
                self._file_written(event)
            case _:
                return False
        return True

    def _shell_started(self, event: CommandStartedEvent) -> None:
        if self.show_output:
            self._shells[event.tool_call_id] = ShellPreview()
        key = (event.tool_call_id, 'shell')
        if key not in self._headers and self.tool_calls == 'detailed':
            self.header(event.tool_call_id, name='shell', argument=event.command)
        self._headers.discard(key)

    def _file_edited(self, event: FileEditedEvent) -> None:
        key = (event.tool_call_id, 'edit_file')
        if key not in self._headers:
            self.header(event.tool_call_id, name='edit_file', argument=event.path)
        self._headers.discard(key)
        self._diff(event.diff, truncated=event.truncated)

    def _file_written(self, event: FileWrittenEvent) -> None:
        key = (event.tool_call_id, 'write_file')
        if key not in self._headers:
            self.header(event.tool_call_id, name='write_file', argument=event.path)
        self._headers.discard(key)
        if (request := self._file_changes.take_write(event)) is not None:
            self._diff(request.diff, truncated=request.truncated)
        else:
            self.separate()
